import numpy as np
from eligibility import support
def transform_history(numeric,categorical,y,train,endpoints,allowed_rows):
    """All arrays restricted to H by caller; rejects endpoints outside allowed scope."""
    train=np.asarray(train,dtype=int);endpoints=np.asarray(endpoints,dtype=int);allowed=set(int(v) for v in allowed_rows)
    ts=support(train);vs=support(endpoints)
    if not set(ts).issubset(allowed) or not set(vs).issubset(allowed):raise ValueError('FORBIDDEN_F_ROWS')
    params={'numeric':{},'categorical':{},'FIT_ROWS':ts.tolist(),'FIT_TARGET_ROWS':train.tolist(),'FIT_PERIOD':'H','FIT_TARGET_ACCESS':'TRAIN_ENDPOINTS_ONLY','FIT_PREDICTOR_ACCESS':'TRAIN_UNIQUE_SUPPORT_ONLY'}
    cols=[]
    for name,value in numeric.items():
        v=np.asarray(value,dtype=float);mean=float(v[ts].mean());sd=float(v[ts].std(ddof=0));sd=sd if sd>0 else 1
        params['numeric'][name]={'mean':mean,'sd':sd};cols.append(((v-mean)/sd)[:,None])
    for name,value in categorical.items():
        v=np.asarray(value,dtype=str);cats=sorted(set(v[ts].tolist()));params['categorical'][name]=cats
        cols.append(np.stack([v==c for c in cats],axis=1).astype(float))
    x=np.concatenate(cols,axis=1);yy=np.asarray(y,dtype=float)[train];ym=float(yy.mean());ys=float(yy.std(ddof=0));ys=ys if ys>0 else 1
    params['target']={'mean':ym,'sd':ys}
    return x[train[:,None]+np.arange(-3,1)],(yy-ym)/ys,x[endpoints[:,None]+np.arange(-3,1)],params
def transform_predictors(numeric,categorical,params,endpoints):
    cols=[]
    for name,p in params['numeric'].items():cols.append(((np.asarray(numeric[name],dtype=float)-p['mean'])/p['sd'])[:,None])
    for name,cats in params['categorical'].items():
        v=np.asarray(categorical[name],dtype=str);cols.append(np.stack([v==c for c in cats],axis=1).astype(float))
    x=np.concatenate(cols,axis=1)
    return x[np.asarray(endpoints)[:,None]+np.arange(-3,1)]
