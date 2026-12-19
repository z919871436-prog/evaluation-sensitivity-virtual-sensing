"""Original support, fitting and transform routines."""
import numpy as np
def support(ids,w):
    if not len(ids):return np.array([],dtype=np.int64)
    mask=np.zeros(int(ids[-1])+1,dtype=bool)
    for k in range(w):mask[ids-k]=True
    return np.flatnonzero(mask)
def parameters(df,c,ids,w):
    rows=support(ids,w);nums=df[c['numeric_predictors']].iloc[rows].to_numpy(float);mean=nums.mean(axis=0);sd=nums.std(axis=0,ddof=0);sd[sd==0]=1
    cats=[n for n in c['predictors'] if n not in c['numeric_predictors']]
    vocab={n:sorted(set(df[n].iloc[rows].astype(str).tolist())) for n in cats}
    y=df[c['target']].iloc[ids].to_numpy(float);assert np.isfinite(y).all()
    ys=float(y.std(ddof=0));ys=ys if ys>0 else 1.
    return {'numeric':c['numeric_predictors'],'mean':mean.tolist(),'sd':sd.tolist(),'vocab':vocab,'ym':float(y.mean()),'ys':ys,'W':w}
def transform(df,ids,params):
    w=params['W'];dim=len(params['numeric'])+sum(len(v) for v in params['vocab'].values())
    if not len(ids):return np.empty((0,w,dim),dtype=np.float64)
    rows=support(ids,w);nums=df[params['numeric']].iloc[rows].to_numpy(float);cols=[(nums-np.array(params['mean']))/np.array(params['sd'])]
    for name,vocab in params['vocab'].items():
        cat=df[name].iloc[rows].astype(str).to_numpy();cols.append(np.column_stack([cat==v for v in vocab]).astype(float))
    x=np.concatenate(cols,axis=1);assert np.isfinite(x).all()
    result=np.empty((len(ids),w,dim),dtype=np.float64)
    for start in range(0,len(ids),8192):
        ix=ids[start:start+8192,None]+np.arange(-w+1,1);result[start:start+8192]=x[np.searchsorted(rows,ix)]
    return result
