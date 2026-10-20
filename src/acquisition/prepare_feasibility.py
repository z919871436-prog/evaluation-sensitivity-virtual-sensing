"""Read frozen task records for M03 design checks only. No model imports or fits."""
from pathlib import Path
import ast,json,hashlib,csv
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'08_M02_5_Evidence';E=R/'15_M03_Evidence';E.mkdir(exist_ok=True);(E/'task_views').mkdir(exist_ok=True)
old=pd.read_csv(R/'06_M02_5_Hardening/FINAL_PRIMARY_TASK_REGISTRY.csv').set_index('family_id')
registry=pd.read_csv(R/'06_M02_5_Hardening/FINAL_FAMILY_REGISTRY.csv').set_index('family_id')
new=pd.read_csv(R/'10_SD02_Candidate_Hardening/SD02_PRIMARY_TASK_REGISTRY.csv').set_index('family_id')
nr=pd.read_csv(R/'10_SD02_Candidate_Hardening/SD02_FAMILY_HARDENING_REGISTRY.csv').set_index('family_id')
spec={}
def capture(fid,d,t,target,preds,source,**kw):
 if fid=='F048':fid='F025'
 d=d.reset_index(drop=True);t=pd.Series(t).reset_index(drop=True)
 a=d[[target]+preds].copy();a.insert(0,'time',t);a=a.sort_values('time',kind='stable').reset_index(drop=True)
 assert a.time.notna().all() and not a.time.duplicated().any()
 nominal=float(old.loc[fid,'sampling_interval_seconds']); numeric=[c for c in preds if pd.api.types.is_numeric_dtype(a[c])]
 a['complete_pair']=a[[target]+preds].notna().all(axis=1)
 gap=a.time.diff().dt.total_seconds();a['session_id']=((gap>1.5*nominal)|(gap<=0)|~a.complete_pair|~a.complete_pair.shift(fill_value=False)).cumsum()
 a.to_pickle(E/'task_views'/f'{fid}.pkl')
 spec[fid]=dict(target=target,predictors=preds,numeric_predictors=numeric,nominal_seconds=nominal,quality=old.loc[fid,'quality'],calibration=old.loc[fid,'calibration_regime'],task_id=old.loc[fid,'primary_task_id'],domain=registry.loc[fid,'domain'],name=registry.loc[fid,'dataset_name'],source=source,primary=old.loc[fid,'quality'] in ['HIGH','MEDIUM'] and old.loc[fid,'calibration_regime']=='CALIBRATION-AVAILABLE')
# Extract only loader function definitions, never execute prior audit entry points.
# Drop original write_text side effects from loader bodies (metadata logs only).
class RemoveWrites(ast.NodeTransformer):
 def visit_Expr(self,node):
  if any(isinstance(n,ast.Attribute) and n.attr in ['write_text','to_csv','to_pickle'] for n in ast.walk(node)):return None
  return self.generic_visit(node)
ns=dict(__name__='m03_read_only_adapter',P=P,R=R,A=R/'03_Evidence',B=R/'06_M02_Evidence',check=capture)
exec('import pandas as pd,numpy as np,json,zipfile,io,re,gzip,traceback,sys',ns)
for f in ['harden.py','harden_new.py']:
 tree=ast.parse((P/f).read_text(encoding='utf8'));defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name not in ['check','run']]
 tree=RemoveWrites().visit(ast.Module(body=defs,type_ignores=[]));exec(compile(ast.fix_missing_locations(tree),str(P/f),'exec'),ns)
small=[(374,'F001','Appliances',['T1','RH_1','T2','RH_2','T3','RH_3']),(357,'F002','CO2',['Temperature','Humidity','Light']),(381,'F006','pm2.5',['DEWP','TEMP','PRES','cbwd']),(849,'F007','Zone 1 Power Consumption',['Temperature','Humidity','Wind Speed','general diffuse flows','diffuse flows']),(864,'F004','S5_CO2',['S1_Temp','S1_Light','S1_Sound','S6_PIR'])]
for args in small:ns['small'](*args);print(args[1],flush=True)
for f in ['sml','jena','metro','kelmarsh','smear','cosmos','noaa','ideal','eawag','household','waterplant','usgs','naiades','horti','thames','skab','motor','gas']:
 ns[f]();print(f,flush=True)
cfg=json.loads((R/'12_SD02_Evidence/task_spec_pre_QA.json').read_text())
for fid,v in nr.iterrows():
 if not v.final_status.startswith('ADD_'):continue
 c=cfg[fid];a=pd.read_pickle(R/'12_SD02_Evidence/parsed'/f'{fid}.pkl');a.to_pickle(E/'task_views'/f'{fid}.pkl')
 spec[fid]=dict(target=c['target'],predictors=c['predictors'],numeric_predictors=c['predictors'],nominal_seconds=c['nominal_seconds'],quality=v.quality,calibration=v.calibration_regime,task_id=c['task_id'],domain=v.domain,name=v.canonical_name,source=f'12_SD02_Evidence/parsed/{fid}.pkl',primary=v.quality in ['HIGH','MEDIUM'])
(E/'task_views_spec.json').write_text(json.dumps(spec,indent=2,ensure_ascii=False),encoding='utf8')
assert len(spec)==31 and sum(x['primary'] for x in spec.values())==26
print('31 task views; 26 primary; no performance calculations')
