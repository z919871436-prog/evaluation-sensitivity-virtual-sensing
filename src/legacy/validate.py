from common import *
import sys
def validate(final=False):
 verify_frozen();df=pd.read_csv(F/'08_Fit_Accounting.csv');assert len(df)==552;assert set(df.dataset)==set(DATASETS);checks=0
 # Independent interval-union implementation; do not call training geometry helper.
 cache={}
 for ds in DATASETS:
  x,y,t=arrays(ds);v=SCHEMAS[ds];cache[ds]=(x,y,t)
  assert x.shape[1]==len(v['predictors']);d=int(.1*len(x));pp=preprocessing(ds)
  assert np.allclose(np.nanmean(x[:d],0),pp['x_mean']);assert np.isclose(np.nanquantile(y[:d],.75)-np.nanquantile(y[:d],.25),pp['reference_iqr'])
 for path in (F/'03_Split_Manifests').glob('*.json'):
  m=json.loads(path.read_text());ds=m['dataset'];x,y,t=cache[ds];z=np.load(path.with_suffix('.npz'));tr=z['train'];te=z['test'];L=m['L'];a=np.zeros(len(x),bool);b=np.zeros(len(x),bool)
  for end in tr:a[end-L+1:end+1]=True
  for end in te:b[end-L+1:end+1]=True
  assert np.isfinite(x[a|b]).all() and np.isfinite(y[np.r_[tr,te]]).all();assert len(np.intersect1d(tr,te))==0;assert not b[:m['reference_end']+L].any()
  q=np.array([a[end-L+1:end+1].sum() for end in te]);assert np.isclose(q.mean()/L,m['shared_row_fraction']) and int((q>0).sum())==m['test_shared_count']
  arm=m['split_id'].split('_L')[0].split('_')[-1]
  if arm not in ['S1','C1']:assert not (a&b).any()
  assert sha(path.with_suffix('.npz'))==m['manifest_hash'];checks+=1
 for ds in DATASETS:
  for seed in SEEDS:
   L=SCHEMAS[ds]['primary_L'];read=lambda a:np.load(F/'03_Split_Manifests'/f'{ds}_{a}_L{L}_s1_p{seed}.npz')
   c0,c1=read('C0'),read('C1');assert np.array_equal(c0['test'],c1['test']) and len(c0['train'])==len(c1['train'])
   a,b,c=read('S4'),read('G0'),read('G4');assert np.array_equal(a['test'],b['test']) and np.array_equal(a['test'],c['test']);assert len(a['train'])==len(b['train'])==len(c['train'])==len(read('S1')['train'])
   # Coarse C time strata match exactly, including identical reference examples.
   n=len(cache[ds][0]);dev=int(.1*n)
   for j in range(10):
    lo=dev+(n-dev)*j//10;hi=dev+(n-dev)*(j+1)//10
    assert ((c0['train']>=lo)&(c0['train']<hi)).sum()==((c1['train']>=lo)&(c1['train']<hi)).sum()
 if not final:
  dump(E/'validation/freeze_gate.json',dict(status='PASS',logical_cells=len(df),unique_fits=df.physical_fit_id.nunique(),independently_checked_splits=checks));print('FREEZE_GATE_PASS',checks,flush=True);return
 rows=[]
 for row in df.to_dict('records'):
  eid=row['experiment_id'];m=json.loads((E/'metrics'/f'{eid}.json').read_text());assert m['status']=='complete';p=pd.read_csv(E/'predictions'/f'{eid}.csv.gz');x,y,t=cache[row['dataset']];z=np.load(F/'03_Split_Manifests'/f"{row['split_id']}.npz");te=z['test'];assert np.array_equal(p.endpoint,te) and len(p)==row['test_count'];assert np.allclose(p.y_true,y[te],rtol=0,atol=1e-10);assert np.array_equal(p.timestamp.to_numpy(),t[te]);assert np.isfinite(p.y_pred).all()
  err=p.y_pred.to_numpy()-p.y_true.to_numpy();mae=float(sum(abs(err))/len(err));rmse=float(np.sqrt(sum(err*err)/len(err)));ss=float(sum((p.y_true-p.y_true.mean())**2));r2=None if ss==0 else float(1-sum(err*err)/ss)
  for name,value in [('MAE',mae),('RMSE',rmse),('R2',r2)]:assert (value is None and m[name] is None) or np.isclose(value,m[name],rtol=1e-9,atol=1e-10),(eid,name)
  cfg=json.loads((E/'configs'/f'{eid}.json').read_text());assert canonical_hash(cfg)==row['config_hash'];rows.append({**m,'MAE':mae,'RMSE':rmse,'R2':r2})
 pd.DataFrame(rows).to_csv(E/'tables/validated_runs.csv',index=False)
 protected=json.loads((E/'validation/protected_before.json').read_text());bad=[p for p,h in protected.items() if sha(p)!=h];assert not bad
 dump(E/'validation/final_integrity.json',dict(status='PASS',logical_cells=len(rows),unique_fits=df.physical_fit_id.nunique(),split_checks=checks,protected_files=len(protected),changed_files=bad,metric_recomputed_from_predictions=True));print('FINAL_VALIDATION_PASS',len(rows),flush=True)
if __name__=='__main__':validate(len(sys.argv)>1 and sys.argv[1]=='final')
