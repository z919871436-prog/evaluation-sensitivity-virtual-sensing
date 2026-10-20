from common import *
import time,traceback,sys,joblib,torch
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

class SmallLSTM(torch.nn.Module):
 def __init__(self,p):
  super().__init__();self.lstm=torch.nn.LSTM(p,32,batch_first=True);self.head=torch.nn.Linear(32,1)
 def forward(self,x):return self.head(self.lstm(x)[0][:,-1,:]).squeeze(-1)

def fit_one(row,smoke=False):
 eid=row['experiment_id'];out=E/('validation/smoke' if smoke else '.');out.mkdir(parents=True,exist_ok=True)
 x,y,t=arrays(row['dataset']);pp=preprocessing(row['dataset']);z=np.load(F/'03_Split_Manifests'/f"{row['split_id']}.npz");tr=z['train'];te=z['test'];L=int(row['L']);model=row['model'];seed=int(row['fitting_seed'])
 if smoke:
  # Development-only engineering examples; no final-test outcomes used.
  d=int(pp['reference_rows'][1]);dev=tr[tr<d-L];tr=dev[:min(128,len(dev))];te=dev[min(128,len(dev)//2):min(160,len(dev))];assert len(tr) and len(te)
 xs=(x-np.array(pp['x_mean']))/np.array(pp['x_std']);ys=(y-pp['y_mean'])/pp['y_std'];start=time.perf_counter();physical=row['physical_fit_id'];reuse=(physical!=eid and not smoke)
 history=[];fitstart=time.perf_counter()
 if model=='LSTM':
  torch.set_num_threads(1);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
  net=SmallLSTM(x.shape[1]).cuda();path=E/'models'/f'{physical}.pt'
  if reuse:net.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
  else:
   optimizer=torch.optim.Adam(net.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0)
   xt=torch.as_tensor(tensor(xs,tr,L),dtype=torch.float32,device='cuda');yt=torch.as_tensor(ys[tr],dtype=torch.float32,device='cuda');gen=torch.Generator(device='cuda').manual_seed(seed);updates=3 if smoke else 2000
   net.train()
   for step in range(updates):
    idx=torch.randint(len(tr),(64,),device='cuda',generator=gen);optimizer.zero_grad(set_to_none=True);prediction=net(xt[idx]);loss=torch.nn.functional.mse_loss(prediction,yt[idx]);
    if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at {step}')
    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True);optimizer.step()
    if step%100==0 or step==updates-1:history.append(dict(update=step+1,training_mse_scaled=float(loss.detach().cpu())))
   torch.cuda.synchronize();savepath=(out/f'{model}.pt') if smoke else path;torch.save(dict(state_dict=net.cpu().state_dict(),preprocessing=pp,config_hash=row['config_hash'],updates=updates),savepath);net.cuda()
   del xt,yt
  fit_seconds=time.perf_counter()-fitstart;net.eval();pred=[]
  with torch.no_grad():
   for i in range(0,len(te),4096):pred.extend(net(torch.as_tensor(tensor(xs,te[i:i+4096],L),dtype=torch.float32,device='cuda')).cpu().numpy().astype(float))
  pred=np.asarray(pred)*pp['y_std']+pp['y_mean'];del net;torch.cuda.empty_cache()
 else:
  path=E/'models'/f'{physical}.joblib'
  with threadpool_limits(limits=1):
   if reuse:est=joblib.load(path)['estimator']
   else:
    cfg=MODELS[model].copy()
    if model=='RF':cfg['random_state']=seed
    est=(Ridge if model=='Ridge' else RandomForestRegressor)(**cfg);xx=tensor(xs,tr,L).reshape(len(tr),-1);est.fit(xx,ys[tr]);savepath=(out/f'{model}.joblib') if smoke else path;joblib.dump(dict(estimator=est,preprocessing=pp,config_hash=row['config_hash']),savepath,compress=3);del xx
   fit_seconds=time.perf_counter()-fitstart;pred=est.predict(tensor(xs,te,L).reshape(len(te),-1))*pp['y_std']+pp['y_mean']
  if smoke:
   restored=joblib.load(savepath)['estimator'];assert np.allclose(pred,restored.predict(tensor(xs,te,L).reshape(len(te),-1))*pp['y_std']+pp['y_mean'])
   if model=='Ridge':
    xx=tensor(xs,tr,L).reshape(len(tr),-1);xc=xx-xx.mean(0);yc=ys[tr]-ys[tr].mean();coef=np.linalg.solve(xc.T@xc+np.eye(xx.shape[1]),xc.T@yc);manual=(tensor(xs,te,L).reshape(len(te),-1)-xx.mean(0))@coef+ys[tr].mean();assert np.allclose(pred,manual*pp['y_std']+pp['y_mean'],atol=1e-7)
 assert np.isfinite(pred).all();assert np.isfinite(y[te]).all()
 result=dict(**row,**metrics(y[te],pred),runtime_seconds=time.perf_counter()-start,fit_seconds=fit_seconds,status='complete',convergence_status='fixed_budget_complete' if model=='LSTM' else 'fit_complete',error=None,reused_model=reuse,updates=(3 if smoke else 2000) if model=='LSTM' else None)
 predframe=pd.DataFrame(dict(experiment_id=eid,endpoint=te,timestamp=t[te],y_true=y[te],y_pred=pred))
 if smoke:
  result['label']='ENGINEERING TEST — NOT SCIENTIFIC RESULT';predframe.to_csv(out/f'{model}_ENGINEERING_ONLY.csv',index=False);dump(out/f'{model}_ENGINEERING_ONLY.json',result)
  if model=='LSTM':
   ck=torch.load(out/f'{model}.pt',weights_only=False);a=SmallLSTM(x.shape[1]);a.load_state_dict(ck['state_dict']);a.eval()
   with torch.no_grad():cp=a(torch.as_tensor(tensor(xs,te,L),dtype=torch.float32)).numpy()*pp['y_std']+pp['y_mean']
   assert np.allclose(cp,pred,atol=1e-4,rtol=1e-4),'CPU/GPU reload mismatch'
 else:
  predframe.to_csv(E/'predictions'/f'{eid}.csv.gz',index=False,compression='gzip');dump(E/'metrics'/f'{eid}.json',result)
  if history:pd.DataFrame(history).to_csv(E/'logs'/f'{eid}_training.csv',index=False)
 return result

def worker(stage,kind):
 verify_frozen();assert json.loads((E/'validation/smoke_gate.json').read_text())['status']=='PASS'
 df=pd.read_csv(F/'08_Fit_Accounting.csv').fillna('');rows=df.loc[(df.stage==stage)&((df.model=='LSTM') if kind=='gpu' else (df.model!='LSTM'))].to_dict('records')
 for idx,row in enumerate(rows):
  eid=row['experiment_id'];path=E/'metrics'/f'{eid}.json'
  if path.exists() and json.loads(path.read_text())['status']=='complete':continue
  try:
   fit_one(row);print(f'{stage} {kind} {idx+1}/{len(rows)} COMPLETE {eid}',flush=True)
  except Exception as exc:
   failure={**row,'status':'failed','error':str(exc),'traceback':traceback.format_exc(),'retry_changes_scientific_config':False};dump(E/'logs'/f'{eid}_failure_{time.time_ns()}.json',failure);dump(path,failure);print('FAILED '+eid,flush=True);raise

if __name__=='__main__':
 if sys.argv[1]=='smoke':
  verify_frozen();assert json.loads((E/'validation/freeze_gate.json').read_text())['status']=='PASS';df=pd.read_csv(F/'08_Fit_Accounting.csv')
  for m in ['Ridge','RF','LSTM']:fit_one(df.loc[(df.dataset=='A')&(df.model==m)].iloc[0].to_dict(),smoke=True)
  dump(E/'validation/smoke_gate.json',dict(status='PASS',label='ENGINEERING TEST — NOT SCIENTIFIC RESULT',checks=['development-only arrays','inverse scaling','finite predictions','model reload','CPU GPU LSTM compatibility','independent Ridge normal equations'],scientific_configuration_unchanged=True));print('SMOKE_PASS',flush=True)
 else:worker(sys.argv[1],sys.argv[2])
