"""M33 contracts: no source-data or model imports."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
MODELS={'Ridge':[0],'RF':[101,203,307],'HGB':[101,203,307],'MLP':[101,203,307],'LSTM':[101,203,307]}
PARTITIONS=[11,23,37]
ARMS={'older':3,'recent':4}
def require(ok,code):
 if not ok:raise ValueError(code)
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def idhash(ids):return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
def jhash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def readcsv(path):
 with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(path,rows):
 with open(path,'w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def support(ids):return np.unique((np.asarray(ids,dtype=np.int64)[:,None]+np.arange(-3,1)).ravel())
def check_ids(ids):
 require(np.asarray(ids).dtype.kind in 'iu','NONINTEGER_IDS')
 require(len(ids)>0 and np.all(np.diff(ids)>0) and min(ids)>=3,'INVALID_IDS')
def select(h,f,partition,arm):
 check_ids(h);check_ids(f);require(partition in PARTITIONS and arm in ARMS,'SEED_OR_ARM')
 b=int(h[len(h)//2]);older=h[h<b];recent=h[h-3>=b];n=min(10000,len(older),len(recent))
 require(n>=100 and len(f)>=64,'SAMPLE_FLOOR')
 require(not np.intersect1d(support(h),support(f)).size,'F_SUPPORT_INTERSECTION')
 require(not np.intersect1d(support(older),support(recent)).size,'ARM_SUPPORT_INTERSECTION')
 pool=older if arm=='older' else recent
 rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([32,partition,ARMS[arm]])))
 return np.sort(rng.choice(pool,n,replace=False)),b

def certify_windows(ids,t,valid,delta):
 check_ids(ids);require(np.isfinite(t).all() and np.all(np.diff(t)>0),'TIMESTAMPS')
 require(delta>0 and np.isfinite(delta),'CADENCE')
 require(max(ids)<len(t),'OUT_OF_BOUNDS')
 sessions=np.r_[0,np.cumsum(np.diff(t)>1.5*delta)]
 require(np.all(valid[ids[:,None]+np.arange(-3,1)]),'MISSING_PREDICTOR')
 require(np.all(sessions[ids]==sessions[ids-3]),'SESSION_CROSSING')
def normalization(q,expected):
 require(np.isfinite(q) and q>0 and q==expected,'INVALID_OR_CHANGED_Q')
 # No epsilon floor is in M32: positive near-zero Q is retained, never clamped.
 return q

def complete(rows,manifest):
 expected={r['run_id'] for r in manifest};actual=[r['run_id'] for r in rows]
 require(len(actual)==len(set(actual)) and set(actual)==expected,'INCOMPLETE_OR_DUPLICATE_RUNS')
 for r in rows:
  e=next(x for x in manifest if x['run_id']==r['run_id'])
  require(all(str(r[k])==str(e[k]) for k in ['family','task','model','arm','partition','fit_seed','config_hash']),'RUN_JOIN')

def aggregate(rows,manifest):
 complete(rows,manifest)
 # Native endpoint MAE is calculated by the scorer; average scalar errors, not predictions.
 families=sorted({r['family'] for r in manifest}); model_effects=[];family_effects=[]
 for f in families:
  ds=[]
  for m in MODELS:
   partitions=[]
   for p in PARTITIONS:
    arms={}
    for arm in ARMS:
     rr=[r for r in rows if r['family']==f and r['model']==m and int(r['partition'])==p and r['arm']==arm]
     require(sorted(int(r['fit_seed']) for r in rr)==MODELS[m],'SEED_COVERAGE')
     q=float(rr[0]['Q']);normalization(q,float(rr[0]['original_Q']))
     require(all(float(x['Q'])==q for x in rr),'Q_JOIN')
     arms[arm]=float(np.mean([float(x['MAE']) for x in rr]))
    partitions.append((arms['older']-arms['recent'])/q)
   d=float(np.mean(partitions));require(np.isfinite(d),'NONFINITE_CONTRAST');ds.append(d)
   model_effects.append({'family':f,'model':m,'delta':d})
  family_effects.append({'family':f,'delta':float(np.mean(ds))})
 return family_effects
