import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import math,random,numpy as np,torch
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
_thread_limit=threadpool_limits(limits=1)
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
class Neural(torch.nn.Module):
    def __init__(self,kind,d):
        super().__init__();self.kind=kind
        if kind=='MLP':
            self.net=torch.nn.Sequential(torch.nn.Linear(4*d,64),torch.nn.ReLU(),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
            for layer in self.net:
                if isinstance(layer,torch.nn.Linear):
                    bound=1/math.sqrt(layer.in_features);torch.nn.init.uniform_(layer.weight,-bound,bound);torch.nn.init.uniform_(layer.bias,-bound,bound)
        else:
            self.lstm=torch.nn.LSTM(d,32,num_layers=1,bias=True,batch_first=True,dropout=0,bidirectional=False,proj_size=0)
            self.head=torch.nn.Linear(32,1)
            for p in self.parameters():torch.nn.init.uniform_(p,-1/math.sqrt(32),1/math.sqrt(32))
    def forward(self,x):
        if self.kind=='MLP':return self.net(x.flatten(1)).flatten()
        z,_=self.lstm(x);return self.head(z[:,-1,:]).flatten()
def sklearn_factory(kind,seed):
    if kind=='Ridge':model=Ridge(alpha=1,fit_intercept=True,solver='svd')
    elif kind=='RF':model=RandomForestRegressor(n_estimators=200,criterion='squared_error',max_depth=12,min_samples_split=2,min_samples_leaf=5,max_features=1.,bootstrap=True,max_samples=None,oob_score=False,ccp_alpha=0,max_leaf_nodes=None,n_jobs=1,random_state=seed)
    elif kind=='HGB':model=HistGradientBoostingRegressor(loss='squared_error',learning_rate=.1,max_iter=100,max_leaf_nodes=31,max_depth=None,min_samples_leaf=20,l2_regularization=0,max_bins=255,max_features=1.,categorical_features=None,monotonic_cst=None,interaction_cst=None,early_stopping=False,scoring='loss',validation_fraction=.1,n_iter_no_change=10,tol=1e-7,warm_start=False,random_state=seed)
    else:raise ValueError('NOT_SKLEARN_MODEL')
    return model

def fit(kind,seed,x,y):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('NONFINITE_TRAINING')
    if kind in ('MLP','LSTM'):
        model=Neural(kind,x.shape[2]);xx=torch.tensor(x,dtype=torch.float32);yy=torch.tensor(y,dtype=torch.float32)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False,foreach=False,fused=False)
        generator=torch.Generator().manual_seed(seed)
        for epoch in range(30):
            order=torch.randperm(len(yy),generator=generator)
            for start in range(0,len(yy),64):
                ix=order[start:start+64];optimizer.zero_grad();loss=((model(xx[ix])-yy[ix])**2).mean()
                if not torch.isfinite(loss):raise ValueError('NONFINITE_TRAINING_LOSS')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('NONFINITE_PARAMETERS')
        return model
    model=sklearn_factory(kind,seed)
    model.fit(x.reshape(len(x),-1),y);return model
def predict(model,x):
    if isinstance(model,Neural):
        model.eval();out=[]
        with torch.no_grad():
            for start in range(0,len(x),8192):out.append(model(torch.tensor(x[start:start+8192],dtype=torch.float32)).numpy().astype(np.float64))
        p=np.concatenate(out)
    else:p=model.predict(x.reshape(len(x),-1)).astype(np.float64)
    if not np.isfinite(p).all():raise ValueError('NONFINITE_PREDICTIONS')
    return p
