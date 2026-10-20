"""Frozen cohort reporting body with read-only split-root routing; refuses partial cohorts."""
from pathlib import Path
import sys,json,csv,datetime
import numpy as np,pandas as pd
P=Path(__import__('os').environ['REPRO_SOURCE_ROOT']);O=P/'57_M15A_R5_Certified_Continuation';A=P/'56_M15A_R4_NonStorage_Guard_Certification';D=P/'.M15AR_certified_runtime';OLD=P/'52_M15A_Restart_Development';NEW=A/'Future_Continuation_Execution'
sys.path.insert(0,str(A/'02_Implementation_v5/02_Corrected_Implementation'))
from provenance import sha,verify
from decision import CLASSES
from metrics import summary,tail,influence
from statistics_frozen import bootstrap
from continuation_control import verify_lock

def load(p):return json.loads(p.read_text(encoding='utf8'))
def readcsv(p):
 if not p.exists():return []
 with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def family_root(fid):return (OLD if fid in ['F001','F002','F003','F006','F007','F010'] else NEW)/'07_Development_Execution'/fid
state=load(NEW/'11_Decision/execution_status.json');assert state['status']=='COMPLETE','ALL_24_REQUIRED_NO_PARTIAL_INTERPRETATION'
verify_lock()
manifest=readcsv(A/'continuation_manifest_certified.csv');families=sorted({r['family'] for r in manifest});assert len(families)==24
attempts=readcsv(OLD/'10_Reproducibility/fit_attempts.csv')+readcsv(NEW/'10_Reproducibility/fit_attempts.csv')
passed=[r for r in attempts if r['status']=='PASS'];assert len(passed)==1248 and [r['fit_id'] for r in passed]==[r['fit_id'] for r in manifest]
for fid in families:
 assert load(family_root(fid)/'complete.json')['fits']==52
 for kind in ['selection','refit','prediction','result']:verify(family_root(fid)/(kind+'_commit.json'))
# Only after every family and complete fit set passes may outcome-bearing records be read.
for name in ['08_Results','09_Influence','13_Decision']:(O/name).mkdir(exist_ok=True)
lock=load(D/'09_Implementation_Lock/M15A1_IMPLEMENTATION_LOCK.json')
elig=pd.read_csv(D/'00_Authority/Structural_Eligibility/development_family_eligibility.csv').sort_values('SOURCE_FAMILY_ID')
retries=readcsv(NEW/'10_Reproducibility/retry_log.csv');failures=readcsv(NEW/'10_Reproducibility/failure_log.csv')
status_counts=dict(status='COMPLETE',completed_families=24,passed_attempts=1248,certified_existing=312,new_continuation_fits=936,technical_retries=len(retries),failure_records=len(failures),logged_attempts=len(attempts))
numeric=O/'08_Results/numerical_consistency_log.csv';nr=readcsv(OLD/'10_Reproducibility/numerical_events.csv')+readcsv(NEW/'10_Reproducibility/numerical_events.csv')
assert len(nr)==120
with numeric.open('w',encoding='utf8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(nr[0]));w.writeheader();w.writerows(nr)
def out(name,records,fields=None):
 df=pd.DataFrame(records,columns=fields);df.to_csv(O/'08_Results'/name,index=False);return df
def md(name,s):(O/('M15A_R_'+name+'.md')).write_text('# M15A-R '+name.replace('_',' ')+'\n\n'+s+'\n',encoding='utf8')
def mdtable(df,index=False):
 if index:df=df.reset_index()
 return '| '+' | '.join(map(str,df.columns))+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))
tables={k:[] for k in ['validation_seed_losses','validation_class_mean_losses','protocol_excess_losses','prr_scores','selection_decisions','tie_traces','final_refit_manifest','future_seed_losses','future_class_losses','future_oracle_losses','future_regrets','selection_disagreement']}
for fid in families:
 root=family_root(fid)
 verify(root/'result_commit.json');verify(root/'selection_commit.json');verify(root/'prediction_commit.json');verify(root/'refit_commit.json')
 sel=load(root/'selection.json');res=load(root/'result.json');dec=sel['decision'];q=lock['calibration_q'][fid];g=res['regret']
 for view,v in sel['validation'].items():
  for i,m in enumerate(CLASSES):
   tables['validation_class_mean_losses'].append(dict(family=fid,view=view,model=m,mean_native_mae=v['means'][i],seed_sd_population=v['seed_sd_population'][i]))
   for seed,value in v['seed_losses'][m].items():tables['validation_seed_losses'].append(dict(family=fid,view=view,model=m,seed=int(seed),native_mae=value))
   tables['protocol_excess_losses'].append(dict(family=fid,model=m,view=view,native_excess=dec['excess'][i][['R','C','P'].index(view)]))
 for i,m in enumerate(CLASSES):
  tables['prr_scores'].append(dict(family=fid,model=m,prr=dec['prr'][i],prr_over_Q=dec['prr'][i]/q))
  tables['future_class_losses'].append(dict(family=fid,model=m,mean_native_mae=res['class_losses'][i],seed_sd_population=res['seed_sd_population'][i],Q=q,normalized_mae=g['normalized_mae'][i],native_excess=g['native_excess'][i],normalized_excess=g['native_excess'][i]/q))
  for seed,value in res['seed_future_losses'][m].items():
   tables['future_seed_losses'].append(dict(family=fid,model=m,seed=int(seed),native_mae=value))
   tables['final_refit_manifest'].append(dict(family=fid,model=m,seed=int(seed),model_sha256=sha(root/'H'/f'{m}_{seed}'/'model.pkl'),preprocessing_sha256=sha(root/'H/preprocessing.json')))
 tables['future_oracle_losses'].append(dict(family=fid,oracle_native_mae=g['oracle'],Q=q,denominator=g['denominator'],floor=g['floor'],floor_active=g['floor_active']))
 for strategy,m in res['selections'].items():
  i=CLASSES.index(m);tables['selection_decisions'].append(dict(family=fid,strategy=strategy,model=m))
  tables['future_regrets'].append(dict(family=fid,strategy=strategy,model=m,ordinary=g['ordinary'][i],stabilized=g['stabilized'][i],native_excess=g['native_excess'][i],normalized_mae=g['normalized_mae'][i],normalized_excess=g['native_excess'][i]/q,oracle=g['oracle'],Q=q,denominator=g['denominator'],floor_active=g['floor_active'],numerical_event_id=f'{fid}:{m}'))
 for t in dec['tie_trace']:tables['tie_traces'].append(dict(family=fid,stage=t['stage'],minimum=t['minimum'],candidates=json.dumps(t['candidates']),tau=dec['tau']))
 s=res['selections'];tables['selection_disagreement'].append(dict(family=fid,R=s['B1'],C=s['B2'],P=s['B3'],PRR=s['PRR'],R_vs_C=s['B1']!=s['B2'],C_vs_P=s['B2']!=s['B3'],R_vs_P=s['B1']!=s['B3'],PRR_vs_B2=s['PRR']!=s['B2'],PRR_vs_B3=s['PRR']!=s['B3'],C_P_COINCIDENT=sel['C_P_COINCIDENT']))
dfs={name:out(name+'.csv',rows) for name,rows in tables.items()}
wide=dfs['future_regrets'].pivot(index='family',columns='strategy',values='stabilized').loc[families]
b=wide.B2.to_numpy();p=wide.PRR.to_numpy();d=b-p;stats=summary(b,p)
draws,ci=bootstrap(b,p);domains=elig.DOMAIN.to_list();domain_draws,domain_ci=bootstrap(b,p,domains)
np.save(O/'09_Influence/paired_bootstrap_draws.npy',draws);np.save(O/'09_Influence/domain_stratified_bootstrap_draws.npy',domain_draws)
out('paired_primary_contrast.csv',[dict(family=f,domain=dom,B2=float(x),PRR=float(y),B2_minus_PRR=float(z)) for f,dom,x,y,z in zip(families,domains,b,p,d)])
tailrows=[];secondary=[]
for strategy in wide:
 x=wide[strategy].to_numpy();tailrows.append(dict(strategy=strategy,upper_quarter_conditional_mean=tail(x),mean=float(x.mean()),median=float(np.median(x)),maximum=float(x.max())))
 if strategy!='PRR':
  _,c=bootstrap(x,p);secondary.append(dict(comparator=strategy,mean_difference=float(np.mean(x-p)),tail_difference=tail(x)-tail(p),mean_CI_low=c['mean_difference'][0],mean_CI_high=c['mean_difference'][1],role='PRIMARY' if strategy=='B2' else 'MANDATORY_SECONDARY' if strategy=='B3' else 'SECONDARY'))
out('tail_metric_records.csv',tailrows);out('secondary_comparisons.csv',secondary)
inf=influence(b,p)
for r in inf:r['removed_family']=families[r.pop('removed_index')]
out('influence_records.csv',inf)
domainrows=[];domainleave=[]
for domain in sorted(set(domains)):
 mask=np.array(domains)==domain;s=summary(b[mask],p[mask]);domainrows.append(dict(domain=domain,families=int(mask.sum()),**s))
 if (~mask).any():domainleave.append(dict(removed_domain=domain,remaining_families=int((~mask).sum()),**summary(b[~mask],p[~mask])))
out('domain_summaries.csv',domainrows);out('leave_one_domain_out.csv',domainleave)
absolute=np.abs(d);den=absolute.sum();contributions=[dict(family=f,paired_difference=float(v),signed_mean_contribution=float(v/24),absolute_share=float(abs(v)/den) if den else 0.,largest_absolute_contribution=bool(abs(v)==absolute.max())) for f,v in zip(families,d)]
out('family_contributions.csv',contributions)
counts=dfs['selection_decisions'].groupby(['strategy','model']).size().unstack(fill_value=0).reindex(columns=CLASSES,fill_value=0)
counts.to_csv(O/'08_Results/selected_class_counts.csv')
numericrows=readcsv(numeric);assert len(numericrows)==120 and all(not r['status'].startswith('FAIL_') for r in numericrows)
numeric_summary=dict(records=120,status_counts={str(k):int(v) for k,v in pd.Series([r['status'] for r in numericrows]).value_counts().items()},floor_active_families=int(dfs['future_oracle_losses'].floor_active.sum()))
payload=dict(stats=stats,paired_CI=ci,domain_stratified_CI=domain_ci,selection_counts=counts.to_dict(orient='index'),disagreement_counts=dfs['selection_disagreement'].drop(columns=['family','R','C','P','PRR']).sum().astype(int).to_dict(),influence=inf,contributions=contributions,secondary=secondary,numerical=numeric_summary,operational=status_counts)
(O/'13_Decision/full_results_for_review.json').write_text(json.dumps(payload,indent=2,allow_nan=False))
md('NUMERICAL_CONSISTENCY_REPORT',json.dumps(numeric_summary,indent=2)+'\n\nEach of the120 canonical class regret computations has a numerical event record. Strategy rows alias the same class event via family:model, rather than computing a second metric. Direct values are diagnostics only. No FAIL status was accepted.')
md('SELECTION_REPORT',mdtable(counts,index=True)+'\n\nFamily choices are in selection_decisions.csv; S1 is the frozen B5 alias. Selection commitments preceded all-H fitting and future scoring. Counts do not imply universal class superiority.')
md('PRIMARY_ENDPOINT_REPORT','DEVELOPMENT EVIDENCE ONLY. N=24.\n\n'+json.dumps(stats,indent=2)+'\n\nPaired family bootstrap (10,000, PCG64 seed20261014), two-sided95% percentile intervals with linear quantiles:\n\n'+json.dumps(ci,indent=2)+'\n\nDomain-stratified sensitivity (seed20261015):\n\n'+json.dumps(domain_ci,indent=2)+'\n\nFamilies, not windows or seeds, are resampling units. Intervals describe this development-family approximation and are not evidence of independent external replication. Regret fractions are not percentages. Native losses are retained by family/unit, never pooled across incompatible units.')
md('TAIL_RISK_REPORT',mdtable(pd.DataFrame(tailrows))+'\n\nB2 minus PRR tail contrast: '+str(stats['tail_difference'])+'; paired pointwise secondary interval: '+str(ci['tail_difference'])+'. Each strategy’s own largest six regrets define its24-family upper-quarter conditional mean. Fractional boundary weights are recomputed for bootstrap and leave-one-out cohorts; no tail of paired differences is substituted.')
md('TYPICAL_PERFORMANCE_REPORT',json.dumps({k:stats[k] for k in ['median_b2','median_prr','median_difference','wins','ties','losses','max_b2','max_prr']},indent=2)+'\n\nMedian paired difference is distinct from difference of strategy medians. Full family distribution is preserved; no arbitrary pass threshold is introduced.')
md('SELECTION_DISAGREEMENT_REPORT',json.dumps(payload['disagreement_counts'],indent=2)+'\n\nAll family choices and structural coincidence flags are preserved. C/P are correlated views, not independent regimes. No post-hoc purge enlargement was made.')
md('INFLUENCE_REPORT',mdtable(pd.DataFrame(inf))+'\n\nAll family contribution shares and leave-one-domain results are separately retained. No influential family was removed from the primary estimate. Interpretation of dominance remains a scientific assessment, not a deletion rule.')
print(json.dumps(payload,indent=2))
