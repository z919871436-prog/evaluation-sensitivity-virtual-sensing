import numpy as np
CLASSES=['Ridge','RF','HGB','MLP','LSTM']
SEEDS={m:([0] if m=='Ridge' else [101,203,307]) for m in CLASSES}
def aggregate(records):
    """Records keyed by exact expected class and seed; no partial mean."""
    if set(records)!=set(CLASSES):raise ValueError('INCOMPLETE_CLASSES')
    means=[];sd=[]
    for m in CLASSES:
        if set(records[m])!=set(SEEDS[m]):raise ValueError('INCOMPLETE_SEEDS')
        v=np.array([records[m][s] for s in SEEDS[m]],dtype=np.float64)
        if not np.isfinite(v).all() or (v<0).any():raise ValueError('INVALID_LOSS')
        means.append(v.mean());sd.append(v.std(ddof=0))
    return np.array(means),np.array(sd)
def select(class_mean_matrix):
    a=np.asarray(class_mean_matrix,dtype=np.float64)
    if a.shape!=(5,3) or not np.isfinite(a).all() or (a<0).any():raise ValueError('INVALID_CLASS_MEAN_MATRIX')
    excess=a-a.min(axis=0);prr=excess.max(axis=1);tau=float(1e-12*a.max());remain=np.arange(5);trace=[]
    for name,score in [('PRR',prr),('MEAN_EXCESS',excess.mean(axis=1)),('C_LOSS',a[:,1])]:
        v=float(score[remain].min());remain=remain[score[remain]<=v+tau]
        trace.append({'stage':name,'minimum':v,'candidates':[CLASSES[i] for i in remain]})
    chosen={'PRR':CLASSES[remain[0]],'B1':CLASSES[a[:,0].argmin()],'B2':CLASSES[a[:,1].argmin()],'B3':CLASSES[a[:,2].argmin()],'B4':'Ridge','B5':CLASSES[a.mean(axis=1).argmin()],'S2':CLASSES[a.max(axis=1).argmin()]}
    chosen['S1']=chosen['B5']
    return dict(selections=chosen,excess=excess.tolist(),prr=prr.tolist(),tau=tau,tie_trace=trace)
