"""Frozen base-model fits only. Independent vectorized LSTMs; no meta-prediction."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import json,time,hashlib,random,sys,traceback,math,platform
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'17_M04A_Outcomes';EX=R/'19_M04A_Execution'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
 temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8');temp.replace(p)
def finished(row):return (O/'fit_records'/f"{row['model_fit_id']}.json").exists()
def record_failure(row,error,category):
 dump(O/'failures'/f"{row['model_fit_id']}.json",dict(model_fit_id=row['model_fit_id'],family_id=row['family_id'],protocol=row['protocol'],model=row['model'],fit_status=category,error=str(error),trace=traceback.format_exc(),time=time.time()))
def finalize(row,pred,started,extra=None):
 key=row['split_id'];fitid=row['model_fit_id'];inp=np.load(R/row['input_artifact']);pred=np.asarray(pred,dtype=np.float64);assert np.isfinite(pred).all()
 folder=O/'predictions'/row['family_id']/row['protocol'];folder.mkdir(exist_ok=True,parents=True);unscored=folder/f'{fitid}_unscored.npz'
 if unscored.exists():assert np.array_equal(np.load(unscored)['y_pred'],pred)
 else:np.savez_compressed(unscored,endpoint_index=inp['test_index'],endpoint_timestamp=inp['test_timestamp'],y_pred=pred,model_fit_id=fitid)
 # Native-unit predictions now immutable before test target file is opened.
 prediction_before_scoring_sha256=sha(unscored)
 truth=np.load(O/'inputs'/f'{key}_scoring_labels.npz')['y_true'];assert pred.shape==truth.shape and np.isfinite(truth).all()
 err=truth-pred;mae=float(np.mean(abs(err)));rmse=float(np.sqrt(np.mean(err*err)));sst=float(np.sum((truth-truth.mean())**2));r2=float(1-np.sum(err*err)/sst) if sst>0 else None
 assert np.isfinite([mae,rmse]).all();artifact=folder/f'{fitid}.npz'
 if artifact.exists():assert np.array_equal(np.load(artifact)['y_pred'],pred) and np.array_equal(np.load(artifact)['y_true'],truth)
 else:np.savez_compressed(artifact,endpoint_index=inp['test_index'],endpoint_timestamp=inp['test_timestamp'],y_true=truth,y_pred=pred,family_id=row['family_id'],protocol=row['protocol'],arm=row['arm'],model=row['model'],partition_seed=row['partition_seed'],fitting_seed=row['fitting_seed'],model_fit_id=fitid)
 rec=dict(row,fit_status='FIT_SUCCESS',MAE=mae,RMSE=rmse,R2=r2,prediction_artifact=str(artifact.relative_to(R)),prediction_sha256=sha(artifact),prediction_before_scoring_sha256=prediction_before_scoring_sha256,reuse_status='NEW_PHYSICAL_FIT',physical_fit_count=1,seconds=time.time()-started,notes='R2 undefined when test target is constant' if r2 is None else '')
 if extra:rec.update(extra)
 dump(O/'fit_records'/f'{fitid}.json',rec)
 # Identical preprocessing copied per fit for an explicit per-fit provenance link.
 pp=O/'preprocessing'/f'{key}.json';recpath=O/'preprocessing'/f'{fitid}.json'
 if not recpath.exists():recpath.write_bytes(pp.read_bytes())
 return fitid
def cpu_fit(row):
 if finished(row):return row['model_fit_id']+' previously complete'
 if any((O/'failures').glob(f"{row['family_id']}_*.json")):return row['model_fit_id']+' SKIPPED_FAMILY_STOP'
 started=time.time()
 try:
  from sklearn.linear_model import Ridge
  from sklearn.ensemble import RandomForestRegressor
  data=np.load(R/row['input_artifact']);xt=data['X_train'].reshape(int(row['train_count']),-1);xe=data['X_test'].reshape(int(row['test_count']),-1);y=data['y_train']
  if row['model']=='Ridge':model=Ridge(alpha=1.,fit_intercept=True,solver='svd')
  else:model=RandomForestRegressor(n_estimators=200,criterion='squared_error',max_depth=12,min_samples_split=2,min_samples_leaf=5,max_features=1.,bootstrap=True,max_samples=None,oob_score=False,ccp_alpha=0.,max_leaf_nodes=None,n_jobs=4,random_state=int(row['fitting_seed']))
  model.fit(xt,y);pred=model.predict(xe)*float(data['target_sd'])+float(data['target_mean']);return finalize(row,pred,started,dict(completed_epochs=0,tree_count=200 if row['model']=='RF' else 0))
 except Exception as e:
  cat='RESOURCE_FAILURE' if isinstance(e,MemoryError) else 'FIT_NUMERICAL_FAILURE' if isinstance(e,(FloatingPointError,AssertionError)) else 'OTHER_IMPLEMENTATION_FAILURE';record_failure(row,e,cat);return row['model_fit_id']+' FAILURE '+str(e)

def torch_setup():
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 return torch
def single(torch,p,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 model=torch.nn.ModuleDict({'rnn':torch.nn.LSTM(p,32,1,bias=True,batch_first=True,dropout=0.,bidirectional=False,proj_size=0),'head':torch.nn.Linear(32,1)})
 with torch.no_grad():
  for param in model.parameters():param.uniform_(-1/math.sqrt(32),1/math.sqrt(32))
 return model
def batch_model(torch,models,device):
 class IndependentLSTMs(torch.nn.Module):
  def __init__(self):
   super().__init__();self.ps=torch.nn.ParameterList([torch.nn.Parameter(torch.stack([list(m.parameters())[i].detach() for m in models]).to(device)) for i in range(6)])
  def forward(self,x):
   wi,wh,bi,bh,wo,bo=self.ps;k,b,_,_=x.shape;h=x.new_zeros(k,b,32);c=x.new_zeros(k,b,32)
   for step in range(4):
    gates=torch.bmm(x[:,:,step,:],wi.transpose(1,2))+bi[:,None,:]+torch.bmm(h,wh.transpose(1,2))+bh[:,None,:];i,f,g,o=gates.chunk(4,dim=-1);c=torch.sigmoid(f)*c+torch.sigmoid(i)*torch.tanh(g);h=torch.sigmoid(o)*torch.tanh(c)
   return (torch.bmm(h,wo.transpose(1,2))+bo[:,None,:]).squeeze(-1)
 return IndependentLSTMs()
def clip_independent(torch,model):
 norms=torch.stack([torch.linalg.vector_norm(p.grad.reshape(len(p),-1),ord=2,dim=1) for p in model.ps]);total=torch.linalg.vector_norm(norms,ord=2,dim=0);scale=(1./(total+1e-6)).clamp(max=1.)
 for p in model.ps:p.grad.mul_(scale.reshape((-1,)+(1,)*(p.ndim-1)))
def synthetic_test():
 torch=torch_setup();dev='cuda';models=[single(torch,3,k).to(dev) for k in [101,203]];bat=batch_model(torch,models,dev);opts=[torch.optim.Adam(m.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,amsgrad=False,foreach=False) for m in models];opt=torch.optim.Adam(bat.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,amsgrad=False,foreach=False)
 gen=np.random.Generator(np.random.PCG64(0));xx=torch.tensor(gen.normal(size=(2,7,4,3)),dtype=torch.float32,device=dev);yy=torch.tensor(gen.normal(size=(2,7)),dtype=torch.float32,device=dev);maxpred=0.;maxparam=0.
 for step in range(5):
  bp=bat(xx);plain=torch.stack([m['head'](m['rnn'](xx[k])[0][:,-1,:]).squeeze(-1) for k,m in enumerate(models)]);maxpred=max(maxpred,float((bp-plain).abs().max().item()));assert torch.allclose(bp,plain,atol=2e-5,rtol=2e-5)
  opt.zero_grad();((bp-yy)**2).mean(dim=1).sum().backward();clip_independent(torch,bat);opt.step()
  for opt_single in opts:opt_single.zero_grad()
  ((plain-yy)**2).mean(dim=1).sum().backward()
  for k,m in enumerate(models):torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opts[k].step()
  for i,bp in enumerate(bat.ps):
   for k,m in enumerate(models):delta=float((bp[k]-list(m.parameters())[i]).abs().max().item());maxparam=max(maxparam,delta);assert delta<2e-5
 # Deterministic frozen initialization and step independence confirmed without benchmark targets.
 dump(EX/'synthetic_lstm_equivalence.json',dict(PASS=True,reference='torch.nn.LSTM + Linear; separate Adam; per-fit clip_grad_norm_',independent_models=2,synthetic_steps=5,max_abs_prediction_difference=maxpred,max_abs_parameter_difference=maxparam,atol=2e-5,benchmark_outcomes_used=False,device=torch.cuda.get_device_name(0)))
 print('SYNTHETIC EQUIVALENCE PASS',maxpred,maxparam,flush=True)
def gpu_run():
 torch=torch_setup();assert json.loads((EX/'synthetic_lstm_equivalence.json').read_text())['PASS'];mf=pd.read_csv(O/'M04A_EXECUTION_MANIFEST.csv',keep_default_na=False);rows=mf[mf.model=='LSTM'].to_dict('records');started=time.time()
 for fid in sorted(mf.family_id.unique()):
  pending=[r for r in rows if r['family_id']==fid and not finished(r)]
  if not pending:continue
  if any((O/'failures').glob(f'{fid}_*.json')):print(fid,'family failure already recorded; stopped',flush=True);continue
  groups={}
  for row in pending:
   data=np.load(R/row['input_artifact']);group=(data['X_train'].shape[0],data['X_train'].shape[2]);groups.setdefault(group,[]).append((row,data))
  for (n,p),group in groups.items():
   begin=time.time();models=[single(torch,p,int(row['fitting_seed'])) for row,_ in group];model=batch_model(torch,models,'cuda');opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,amsgrad=False,foreach=False);x=torch.tensor(np.stack([data['X_train'] for _,data in group]),dtype=torch.float32,device='cuda');y=torch.tensor(np.stack([data['y_train'] for _,data in group]),dtype=torch.float32,device='cuda');gens=[torch.Generator().manual_seed(int(row['fitting_seed'])) for row,_ in group];ids=torch.arange(len(group),device='cuda')[:,None];steps=0
   try:
    for epoch in range(30):
     permutations=torch.stack([torch.randperm(n,generator=g) for g in gens]).to('cuda')
     for st in range(0,n,64):
      ix=permutations[:,st:st+64];xb=x[ids,ix];yb=y[ids,ix];opt.zero_grad(set_to_none=True);out=model(xb);loss=((out-yb)**2).mean(dim=1).sum();loss.backward();clip_independent(torch,model);opt.step();steps+=1
    torch.cuda.synchronize();assert all(torch.isfinite(z).all().item() for z in model.parameters())
    # Evaluate differing test lengths without padding affecting fitted models.
    for k,(row,data) in enumerate(group):
     sm=single(torch,p,int(row['fitting_seed'])).to('cuda')
     with torch.no_grad():
      for dest,src in zip(sm.parameters(),model.ps):dest.copy_(src[k])
      sm.eval();xt=torch.tensor(data['X_test'],dtype=torch.float32,device='cuda');pr=sm['head'](sm['rnn'](xt)[0][:,-1,:]).squeeze(-1).cpu().numpy().astype(float)*float(data['target_sd'])+float(data['target_mean'])
     ck=O/'preprocessing'/f"{row['model_fit_id']}_lstm_state.npz";np.savez_compressed(ck,**{f'p{i}':v[k].detach().cpu().numpy() for i,v in enumerate(model.ps)})
     finalize(row,pr,begin,dict(completed_epochs=30,batch_size=64,optimizer_steps=steps,independent_vectorization_group_size=len(group),state_artifact=str(ck.relative_to(R)),tree_count=0,fit_seconds_scope='group wall time; do not sum as serial duration'))
    print(fid,'LSTM group',len(group),'complete',round(time.time()-begin,1),'sec',flush=True)
   except Exception as e:
    for row,_ in group:
     if not finished(row):record_failure(row,e,'RESOURCE_FAILURE' if 'out of memory' in str(e).lower() else 'FIT_NUMERICAL_FAILURE' if isinstance(e,(AssertionError,FloatingPointError)) else 'OTHER_IMPLEMENTATION_FAILURE')
    print(fid,'LSTM FAILURE',repr(e),flush=True);break
 print('GPU WORKER COMPLETE',round(time.time()-started,1),flush=True)
def cpu_run():
 from concurrent.futures import ProcessPoolExecutor,as_completed
 mf=pd.read_csv(O/'M04A_EXECUTION_MANIFEST.csv',keep_default_na=False);rows=mf[mf.model!='LSTM'].to_dict('records');done=0
 with ProcessPoolExecutor(max_workers=2) as pool:
  futures={pool.submit(cpu_fit,row):row for row in rows if not finished(row)}
  for fut in as_completed(futures):
   msg=fut.result();done+=1
   if done%20==0 or 'FAILURE' in msg:print('CPU completed',done,'/',len(futures),msg,flush=True)
 print('CPU WORKER COMPLETE',flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='synthetic':synthetic_test()
 elif mode=='cpu':cpu_run()
 elif mode=='gpu':gpu_run()
