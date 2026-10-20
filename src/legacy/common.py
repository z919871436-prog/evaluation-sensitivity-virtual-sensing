from pathlib import Path
import hashlib,json,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[2];E=R/'Experiments';F=R/'Execution_Freeze';H=Path(__import__('os').environ['REPRO_EXTERNAL_ROOT'])
DATASETS=['A','Tetouan','AirQuality','Bristol_D'];SEEDS=[11,23,37];FITSEEDS=[101,203,307]
SCHEMAS={
 'A':dict(target='humidity',predictors=['temperature','light_intensity'],lengths=[6,12,30],primary_L=12,seconds=60,unit='nominal %RH',entity='esp32_01'),
 'Tetouan':dict(target='Zone 1 Power Consumption',predictors=['Temperature','Humidity','Wind Speed','general diffuse flows','diffuse flows'],lengths=[6,18,36],primary_L=18,seconds=600,unit='native demand units',entity='Zone1'),
 'AirQuality':dict(target='CO(GT)',predictors=['PT08.S1(CO)','PT08.S2(NMHC)','PT08.S3(NOx)','PT08.S4(NO2)','PT08.S5(O3)','T','RH'],lengths=[4,12,24],primary_L=12,seconds=3600,unit='mg/m3',entity='UCI_station'),
 'Bristol_D':dict(target='Temperature',predictors=['Humidity','Light'],lengths=[6,12,30],primary_L=12,seconds=60,unit='degC',entity='D')}
MODELS={'Ridge':dict(alpha=1.0,fit_intercept=True,solver='cholesky'),'RF':dict(n_estimators=300,max_depth=12,min_samples_leaf=5,max_features=1.0,bootstrap=True,criterion='squared_error',n_jobs=8),'LSTM':dict(hidden_size=32,num_layers=1,dropout=0.0,bias=True,optimizer='Adam',lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=0.0,batch_size=64,updates=2000,gradient_clip=1.0,loss='MSE',early_stopping=False,max_epochs=None,sampling='with_replacement_every_update',initialization='PyTorch seeded default LSTM and Linear',dtype='float32',deterministic=True)}
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(path,obj):
 Path(path).parent.mkdir(parents=True,exist_ok=True)
 Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf8')
def canonical_hash(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def endpoints(x,y,L,s):
 ok=np.isfinite(x).all(axis=1);valid=np.convolve(ok.astype(int),np.ones(L,dtype=int),'valid')==L
 e=np.arange(L-1,len(x),s);return e[valid[::s]&np.isfinite(y[e])]
def coverage(e,L,n):
 d=np.zeros(n+1,np.int64);np.add.at(d,e-L+1,1);np.add.at(d,e+1,-1);return np.cumsum(d[:-1])>0
def geometry(tr,te,L,n,dt):
 assert len(tr)>0 and len(te)>0
 a=coverage(tr,L,n);b=coverage(te,L,n);cs=np.r_[0,np.cumsum(a)];q=cs[te+1]-cs[te-L+1];ta=np.flatnonzero(a);tb=np.flatnonzero(b);ix=np.searchsorted(ta,tb);sep=np.minimum(abs(tb-ta[np.maximum(ix-1,0)]),abs(tb-ta[np.minimum(ix,len(ta)-1)]))
 return dict(train_count=len(tr),test_count=len(te),test_shared_count=int((q>0).sum()),test_shared_pct=float((q>0).mean()*100),mean_shared_rows=float(q.mean()),shared_row_fraction=float(q.mean()/L),minimum_separation_seconds=int(sep.min())*dt,target_label_overlap=int(len(np.intersect1d(tr,te))),test_target_time_in_train_features_pct=float(a[te].mean()*100),train_target_time_in_test_features_pct=float(b[tr].mean()*100),feature_support_overlap_rows=int((a&b).sum()),future_feature_rows=0)
def arrays(ds):
 z=np.load(E/'data'/f'{ds}.npz',allow_pickle=False);return z['x'],z['y'],z['timestamps']
def preprocessing(ds):return json.loads((E/'configs'/f'{ds}_preprocessing.json').read_text())
def tensor(x,e,L):return x[e[:,None]-np.arange(L-1,-1,-1)[None,:]]
def metrics(y,p):
 mae=float(np.mean(abs(y-p)));rmse=float(np.sqrt(np.mean((y-p)**2)));sst=float(np.sum((y-y.mean())**2));r2=None if len(y)<2 or sst==0 else float(1-np.sum((y-p)**2)/sst)
 return dict(MAE=mae,RMSE=rmse,R2=r2)
def verify_frozen():
 m=json.loads((F/'seal.json').read_text());bad=[p for p,h in m.items() if sha(R/p)!=h]
 if bad:raise RuntimeError('Frozen artifacts changed: '+str(bad))
