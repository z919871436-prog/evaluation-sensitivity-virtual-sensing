"""M37 protocol primitives. No estimator, source decoder or outcome-file access."""
import math
import numpy as np

CLASSES = ['Ridge','RF','HGB','MLP','LSTM']
SEEDS = {m:([0] if m=='Ridge' else [101,203,307]) for m in CLASSES}
VIEWS = ['R','C','P','H']
GRID = {
 'Ridge':[{'alpha':x} for x in [.01,.1,1.,10.]],
 'RF':[{'max_depth':d,'min_samples_leaf':l} for d,l in [(8,5),(12,5),(12,20),(20,20)]],
 'HGB':[{'learning_rate':lr,'max_iter':it,'max_leaf_nodes':leaves,'early_stopping':False} for lr,it,leaves in [(.05,100,15),(.05,300,31),(.1,100,31),(.1,300,15)]],
 'MLP':[{'learning_rate':lr,'weight_decay':wd,'max_epochs':100,'patience':10} for lr,wd in [(.0003,0),(.0003,.0001),(.001,0),(.001,.0001)]],
 'LSTM':[{'learning_rate':lr,'weight_decay':wd,'max_epochs':100,'patience':10} for lr,wd in [(.0003,0),(.0003,.0001),(.001,0),(.001,.0001)]]}

def window(delta):
    if not math.isfinite(delta) or delta<=0: raise ValueError('INVALID_CADENCE')
    return min(4,max(1,1+math.floor(1800/delta)))

def nested(ids,origin):
    ids=np.asarray(ids,dtype=np.int64)
    if origin not in (80,100) or not len(ids) or np.any(np.diff(ids)<=0): raise ValueError('INVALID_IDS_OR_ORIGIN')
    n=len(ids)*origin//100
    prefix=ids[:n]; a=7*n//10; b=85*n//100
    fit=prefix[:a]; stop=prefix[a:b]; score=prefix[b:]
    if not len(stop) or not len(score):raise ValueError('EMPTY_SPLIT')
    fit=fit[fit<stop[0]-3]
    stop=stop[stop<score[0]-3]
    return fit,stop,score

def check_nested(parent,fit,stop,score):
    if min(len(fit)-100,len(stop)-20,len(score)-20)<0: raise ValueError('INNER_SAMPLE_FLOOR')
    for x in (fit,stop,score):
        if not np.isin(x,parent).all():raise ValueError('UNAUTHORIZED_ENDPOINT')
    if fit[-1]>=stop[0]-3 or stop[-1]>=score[0]-3: raise ValueError('INNER_SUPPORT_LEAK')
    return True

def selector(matrix,views=(0,1,2)):
    a=np.asarray(matrix,dtype=float)
    if a.shape!=(5,3) or not np.isfinite(a).all() or (a<0).any():raise ValueError('INVALID_MATRIX')
    if tuple(views) not in ((0,1,2),(1,2)):raise ValueError('INVALID_VIEWS')
    # Same tolerance formula on retained views; CP selection has no R dependence.
    z=a[:,views];tau=1e-12*float(z.max());excess=z-z.min(axis=0)
    remain=np.arange(5)
    for scores in (excess.max(axis=1),excess.mean(axis=1),a[:,1]):
        remain=remain[scores[remain]<=scores[remain].min()+tau]
    return int(remain[0]),excess.max(axis=1),tau

def hp_choice(losses):
    x=np.asarray(losses,dtype=float)
    if x.shape!=(4,) or not np.isfinite(x).all() or (x<0).any():raise ValueError('INVALID_HP_LOSS')
    return int(np.flatnonzero(x<=x.min()+1e-12*x.max())[0])

def stop_trace(losses,q):
    if not math.isfinite(q) or q<=0:raise ValueError('INVALID_Q')
    best=float('inf');epoch=0;stale=0;last=0
    for last,value in enumerate(losses,1):
        if last>100:break
        if not math.isfinite(value) or value<0:raise ValueError('INVALID_STOP_LOSS')
        if value<best-1e-12*q:best=value;epoch=last;stale=0
        else:stale+=1
        if stale==10 or last==100:break
    if not epoch:raise ValueError('NO_CHECKPOINT')
    return epoch,last

def transfer_epochs(epochs):
    if len(epochs)!=2 or any(not isinstance(x,int) or x<1 or x>100 for x in epochs):raise ValueError('INVALID_EPOCHS')
    return math.ceil(sum(epochs)/2)

def authorize_fields(stage,keys):
    permitted={'fit':{'ids','rows','X','y'},'stop':{'ids','rows','X','y'},'inner_score':{'ids','rows','X','y'},'predict':{'ids','rows','X'},'future_truth':{'ids','y'}}
    if stage not in permitted or set(keys)!=permitted[stage]:raise ValueError('PACKET_SCHEMA')
    return True
