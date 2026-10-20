"""Execution controls only. No scientific computations or outcome interpretation."""
from pathlib import Path
import json,csv,os,sys,subprocess,concurrent.futures
from provenance import sha,verify
STAGE=Path(__file__).resolve().parents[2]
CONFIG=STAGE/'02_Continuation_Control/roots.json'
LOCK=STAGE/'11_Implementation_Lock/M15AR4_IMPLEMENTATION_LOCK.json'
MANIFEST=STAGE/'continuation_manifest_certified.csv'
VERSION='M15AR4_IMPLEMENTATION_v5'
SIX=['F001','F002','F003','F006','F007','F010']
KEYS=['fit_id','family','phase','model','seed']

def need(condition,message):
 if not condition:raise RuntimeError(message)

def read_json(p):return json.loads(Path(p).read_text(encoding='utf8'))
def rows(p):
 with Path(p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def validate_roots(c,expected):
 need(c==expected,'ROOT_OR_VERSION_CONFIGURATION_MISMATCH')
 need(c['EXISTING_ACCESS']=='READ_ONLY','EXISTING_ROOT_WRITABLE')
 need(c['IMPLEMENTATION_VERSION']==VERSION,'PATCH_VERSION_MISMATCH')
 roots={k:Path(c[k]).resolve() for k in ['SOURCE_ROOT','AUTHORITY_ROOT','EXISTING_COMPLETED_ARTIFACT_ROOT','NEW_CONTINUATION_OUTPUT_ROOT','PREPARATION_QA_ROOT']}
 for k,p in roots.items():need(Path(c[k]).is_absolute() and str(p)==c[k],'NONCANONICAL_ROOT')
 for k in ['SOURCE_ROOT','AUTHORITY_ROOT','EXISTING_COMPLETED_ARTIFACT_ROOT']:need(roots[k].is_dir(),'MISSING_ROOT')
 for k in ['NEW_CONTINUATION_OUTPUT_ROOT','PREPARATION_QA_ROOT']:
  p=roots[k]
  need(p!=roots['SOURCE_ROOT'] and roots['AUTHORITY_ROOT'] not in p.parents and roots['EXISTING_COMPLETED_ARTIFACT_ROOT'] not in p.parents,'OUTPUT_IN_PROTECTED_ROOT')
 need(roots['NEW_CONTINUATION_OUTPUT_ROOT']!=roots['PREPARATION_QA_ROOT'],'QA_EXECUTION_COLLISION')
 return c

def load_roots():
 c=read_json(CONFIG)
 # Pinned authority is a separate immutable local routing record, not output ancestry.
 expected=read_json(STAGE/'00_Authority/root_identity.json')
 return validate_roots(c,expected)

def classify_storage_target(value):
 """Exact null identities only. Never resolve an arbitrary path into an exception."""
 if isinstance(value,int):return 'FILESYSTEM_BACKED_PATH',str(value)
 requested=os.fsdecode(value)
 if os.name=='nt':
  # Windows names are case-insensitive. No trimming, basename, prefix or substring rule.
  canonical=Path(os.devnull).resolve().__fspath__()
  known={os.devnull.casefold(),canonical.casefold()}
  # Path.resolve emits a device-root trailing separator; the bare device is equivalent.
  if canonical.casefold()=='\\\\.\\nul\\':known.add('\\\\.\\nul')
  if requested.casefold() in known:return 'NON_STORAGE_NULL_DEVICE','WINDOWS_NULL_SINK'
 elif requested==os.devnull:return 'NON_STORAGE_NULL_DEVICE','POSIX_NULL_SINK'
 return 'FILESYSTEM_BACKED_PATH',requested

def install_write_guard(allowed_roots):
 """Retain containment checks; log exact null opens and all checked write targets."""
 import threading
 from datetime import datetime,timezone
 allowed=[Path(p).resolve() for p in allowed_roots]
 local=threading.local()
 def record(event,value,classification,mode,normalized):
  if not allowed or getattr(local,'logging',False):return
  local.logging=True
  try:
   directory=allowed[0]/'runtime_audit';directory.mkdir(parents=True,exist_ok=True)
   row=dict(EVENT_TYPE='NON_STORAGE_DEVICE_ALLOWED' if classification=='RECOGNIZED_NULL_DEVICE' else 'FILESYSTEM_WRITE_CHECK',REQUESTED_PATH=os.fsdecode(value) if not isinstance(value,int) else str(value),NORMALIZED_DEVICE_ID=normalized if classification=='RECOGNIZED_NULL_DEVICE' else '',NORMALIZED_PATH=normalized,CLASSIFICATION=classification,PROCESS_ID=os.getpid(),MODULE_CONTEXT=sys._getframe(2).f_globals.get('__name__','unknown'),ACCESS_MODE=str(mode),AUDIT_EVENT=event,TIMESTAMP=datetime.now(timezone.utc).isoformat())
   with (directory/(str(os.getpid())+'.jsonl')).open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=True)+'\n')
  finally:local.logging=False
 def writable(value,event,mode):
  if isinstance(value,int):return
  p=Path(os.fsdecode(value)).resolve()
  permitted=any(p==a or a in p.parents for a in allowed)
  record(event,value,'CONTROLLED_NEW_WORKSPACE' if permitted else 'PROTECTED_BLOCKED',mode,str(p))
  need(permitted,'PROTECTED_WRITE_BLOCKED:'+str(p))
 def audit(event,args):
  if event=='open':
   path,mode,flags=args
   category,normalized=classify_storage_target(path)
   if category=='NON_STORAGE_NULL_DEVICE':
    record(event,path,'RECOGNIZED_NULL_DEVICE',dict(mode=mode,flags=flags),normalized)
    return
   if (isinstance(mode,str) and any(c in mode for c in 'wax+')) or (flags and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):writable(path,event,dict(mode=mode,flags=flags))
  elif event in ['os.remove','os.rmdir','os.mkdir','os.chmod','os.utime','os.truncate']:writable(args[0],event,args[1:])
  elif event in ['os.rename','os.link','os.symlink']:
   writable(args[0],event,args[2:]);writable(args[1],event,args[2:])
 sys.addaudithook(audit)

def route_runtime_temp(root):
 """Task-owned temp only; no host-temp write exemption or model-setting change."""
 import tempfile
 destination=Path(root).resolve()/'runtime_tmp'
 destination.mkdir(parents=True,exist_ok=True)
 for name in ['TEMP','TMP','TMPDIR']:os.environ[name]=str(destination)
 tempfile.tempdir=str(destination)
 return destination

def authorize_preparation(c,fid,phase):
 specs=read_json(Path(c['AUTHORITY_ROOT'])/'00_Authority/task_specification_lock.json')
 need(fid in specs,'UNKNOWN_PREPARATION_FAMILY')
 if os.environ.get('M15AR3_MODE')=='preparation_qa':
  need(phase=='views','QA_FUTURE_ACCESS_FORBIDDEN')
  install_write_guard([c['PREPARATION_QA_ROOT']])
  return {'scope':'PREPARATION_ONLY_NO_FITS'}
 return authorize_launch(c)

def validate_state(plan,state,expected):
 """Pure metadata admission, also used by adversarial synthetic tests."""
 need(len(plan)==1248 and len({r['fit_id'] for r in plan})==1248,'INVALID_PLAN')
 ids=[r['fit_id'] for r in plan]
 need(state['ordered_ids']==ids,'MANIFEST_ORDER_OR_ID_MISMATCH')
 need(state['completed_ids']==ids[:312],'COMPLETED_IDS_NOT_EXACT_312')
 need(state['remaining_ids']==ids[312:] and len(state['remaining_ids'])==936,'REMAINING_IDS_NOT_EXACT_936')
 need(state['completed_families']==SIX,'INCOMPLETE_OR_UNEXPECTED_FAMILY')
 for f in SIX:need(sum(r['family']==f for r in plan[:312])==52,'INCOMPLETE_FAMILY_UNIT')
 need(state['commitments']=={f:['selection','refit','prediction','result','complete'] for f in SIX},'MISSING_COMMITMENT')
 need(state['hashes_match'] is True,'ARTIFACT_HASH_MISMATCH')
 need(state['input_identity'] is True,'INPUT_IDENTITY_FAILED')
 need(state['existing_access']=='READ_ONLY','EXISTING_ROOT_WRITABLE')
 need(state['superseded_ids']==[],'SUPERSEDED_INCIDENT_FITS_INCLUDED')
 need(state['partial_scientific_fits']==[],'PARTIAL_SEVENTH_FAMILY_FIT')
 need(state['output_empty'] is True,'OUTPUT_PREPOPULATED')
 need(state['next_fit_id']==ids[312],'NEXT_FIT_MISMATCH')
 for key in ['source_root','authority_root','implementation_lock_hash','manifest_hash','implementation_version']:
  need(state[key]==expected[key],'PIN_MISMATCH:'+key)
 return dict(reused=312,remaining=936,next_fit_id=ids[312],completed_families=SIX.copy())

def verify_existing(c):
 old=Path(c['EXISTING_COMPLETED_ARTIFACT_ROOT']);authority=Path(c['AUTHORITY_ROOT'])
 plan=rows(old/'01_Execution_Lock/planned_fit_manifest.csv')
 attempts=rows(old/'10_Reproducibility/fit_attempts.csv')
 need(len(attempts)==312 and all(r['status']=='PASS' and r['attempt']=='1' for r in attempts),'COMPLETED_ATTEMPTS_INVALID')
 need([r['fit_id'] for r in attempts]==[r['fit_id'] for r in plan[:312]],'ATTEMPT_ID_ORDER_MISMATCH')
 for a,p in zip(attempts,plan):need(all(str(a[k])==str(p[k]) for k in KEYS),'ATTEMPT_SCIENTIFIC_ID_MISMATCH')
 seal=rows(old/'08_Results/hash_manifest.csv')
 expected_files={r['path'].replace('\\','/') for r in seal}|{'08_Results/hash_manifest.csv','11_Reproducibility/hash_manifest.csv'}
 actual_files={p.relative_to(old).as_posix() for p in old.rglob('*') if p.is_file()}
 need(actual_files==expected_files,'UNEXPECTED_OR_MISSING_OLD_ARTIFACT')
 def check(r):
  p=(old/r['path']).resolve();need(old.resolve() in p.parents,'HASH_PATH_ESCAPE')
  need(p.is_file() and sha(p)==r['sha256'],'OLD_ARTIFACT_HASH_MISMATCH:'+str(p))
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(check,seal))
 complete=[];commitments={};found=[]
 execution=old/'07_Development_Execution'
 for folder in sorted(p for p in execution.iterdir() if p.is_dir()):
  if folder.name not in SIX:
   need(folder.name=='F019' and not any(folder.rglob('*')),'UNEXPECTED_PARTIAL_FAMILY_CONTENT')
   continue
  complete.append(folder.name)
  need(read_json(folder/'complete.json')['fits']==52,'INCOMPLETE_FAMILY')
  for kind in ['selection','refit','prediction','result']:verify(folder/(kind+'_commit.json'))
  commitments[folder.name]=['selection','refit','prediction','result','complete']
  jobs=sorted(p.stem for p in folder.glob('M15A*_*.json'))
  wanted=sorted(r['fit_id'] for r in plan[:312] if r['family']==folder.name)
  need(jobs==wanted,'JOB_ID_MISMATCH');found.extend(jobs)
  for row in [r for r in plan[:312] if r['family']==folder.name]:
   status=read_json(folder/row['phase']/(row['model']+'_'+row['seed'])/'status.json')
   need(status['status']=='PASS','FIT_STATUS_NOT_PASS')
 need(complete==SIX and len(found)==312,'INCOMPLETE_SIX')
 superseded=rows(authority/'01_Incident_Preservation/old_14_fit_registry.csv')
 need(len(superseded)==14 and not ({r['FIT_ID'] for r in superseded}&{r['fit_id'] for r in plan}),'SUPERSEDED_ID_COLLISION')
 return plan,dict(completed_ids=[r['fit_id'] for r in attempts],completed_families=complete,commitments=commitments,hashes_match=True,superseded_ids=[],partial_scientific_fits=[])

def verify_lock():
 lock=read_json(LOCK)
 need(lock['implementation_version']==VERSION and all(lock['gates'].values()),'IMPLEMENTATION_LOCK_NOT_PASS')
 for p,h in lock['files'].items():need(sha(p)==h,'LOCKED_FILE_CHANGED:'+p)
 return lock

def admit_certified(c):
 lock=verify_lock();receipt=read_json(STAGE/'14_Decision/certification_receipt.json')
 need(sha(LOCK)==receipt['implementation_lock_hash'],'WRONG_IMPLEMENTATION_LOCK')
 need(sha(MANIFEST)==receipt['manifest_hash'],'STALE_OR_UNKNOWN_MANIFEST')
 cert=read_json(STAGE/'12_Continuation_Manifest/reuse_certification.json')
 need(sha(STAGE/'12_Continuation_Manifest/reuse_certification.json')==receipt['reuse_certification_hash'],'CERTIFICATION_CHANGED')
 need(cert['reuse_certified_fits']==312 and cert['all_phase_a_pass'] is True,'INPUT_CERTIFICATION_FAILED')
 plan,state=verify_existing(c);manifest=rows(MANIFEST)
 need(len(manifest)==1248,'MANIFEST_ROW_COUNT')
 for i,(r,p) in enumerate(zip(manifest,plan)):
  need(all(str(r[k])==str(p[k]) for k in KEYS),'MANIFEST_SCIENTIFIC_ID_CHANGED')
  need(r['status']==('CERTIFIED_EXISTING_COMPLETED' if i<312 else 'NOT_STARTED'),'MANIFEST_STATUS_CHANGED')
  for k in ['implementation_lock_hash','reuse_certification_hash']:need(r[k]==receipt[k],'ROW_CERTIFICATION_MISMATCH')
  need(r['authority_version']==c['AUTHORITY_VERSION'] and r['continuation_control_version']==c['CONTINUATION_CONTROL_VERSION'],'ROW_VERSION_MISMATCH')
 out=Path(c['NEW_CONTINUATION_OUTPUT_ROOT'])
 expected=dict(source_root=c['SOURCE_ROOT'],authority_root=c['AUTHORITY_ROOT'],implementation_lock_hash=sha(LOCK),manifest_hash=sha(MANIFEST),implementation_version=VERSION)
 state.update(expected,ordered_ids=[r['fit_id'] for r in manifest],remaining_ids=[r['fit_id'] for r in manifest[312:]],input_identity=True,existing_access=c['EXISTING_ACCESS'],output_empty=not out.exists() or not any(out.iterdir()),next_fit_id=manifest[312]['fit_id'])
 return validate_state(plan,state,expected)

def authorize_launch(c):
 p=STAGE/'14_Decision/EXPLICIT_FUTURE_AUTHOR_LAUNCH.json'
 need(p.is_file(),'EXPLICIT_FUTURE_AUTHOR_AUTHORIZATION_REQUIRED')
 a=read_json(p)
 need(a.get('explicit_author_launch_approved') is True and a.get('implementation_version')==VERSION,'INVALID_FUTURE_AUTHORIZATION')
 need(a.get('manifest_hash')==sha(MANIFEST) and a.get('implementation_lock_hash')==sha(LOCK),'AUTHORIZATION_NOT_BOUND_TO_CERTIFICATION')
 install_write_guard([c['NEW_CONTINUATION_OUTPUT_ROOT']])
 return a

class ProductionContext:
 def __init__(self):
  self.config=load_roots();authorize_launch(self.config)
  self.admission=admit_certified(self.config)
  self.authority_root=Path(self.config['AUTHORITY_ROOT']);self.output=Path(self.config['NEW_CONTINUATION_OUTPUT_ROOT'])
  self.lock=read_json(self.authority_root/'09_Implementation_Lock/M15A1_IMPLEMENTATION_LOCK.json')
  from execution_context import verify_runtime
  verify_runtime(self.lock['environment_versions'])
  for rel,h in self.lock['input_hashes'].items():need(sha(Path(self.config['SOURCE_ROOT'])/rel)==h,'FROZEN_INPUT_CHANGED')
 def validate(self,families):need(families==self.lock['families'],'FAMILY_ORDER_CHANGED')
 def reuse_family(self,fid):return fid in self.admission['completed_families']
 def adapter(self,args,check=True):
  return subprocess.run(args[:2]+[str(Path(__file__).with_name('guarded_entry.py'))]+args[2:],check=check)
 def worker(self,args):
  from runtime import bounded
  return bounded(args[:2]+[str(Path(__file__).with_name('guarded_entry.py'))]+args[2:])
