"""Rebuild derived family metrics and summaries from stored losses. No model runtime."""
from pathlib import Path
import csv,hashlib,itertools
import numpy as np
from scipy.stats import rankdata
root=Path(__file__).resolve().parent
T=root/'inputs';O=root/'rebuilt';O.mkdir(exist_ok=True)
def read(name):
 with (T/(name+'.csv')).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def write(name,rr):
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8') as h:
  w=csv.DictWriter(h,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def check(a,b):np.testing.assert_allclose(float(a),float(b),rtol=1e-12,atol=1e-14)
def choose(x):
 exc=x-x.min(axis=0);tau=x.max()*1e-12;s=np.arange(5)
 for v in (exc.max(axis=1),exc.mean(axis=1),x[:,-2]):
  s=s[v[s]<=v[s].min()+tau]
 return s[0]
models=['Ridge','RF','HGB','MLP','LSTM']
design=read('design');families=[x['family'] for x in design];assert len(set(families))==24
views={(r['experiment'],r['family'],r['model'],r['view']):r for r in read('views')}
scores={};plot=[dict(family=f) for f in families];identities=[];allrows=[]
quality='mean_normalized_quality_improvement'
for e in ['E3','E1','E2']:
 values=read('fixed' if e=='E3' else e)
 ff={(r['family'],r['model'],int(r['seed'])):float(r['native_mae']) for r in values}
 assert len(ff)==len(values)==312
 expected={(r['family'],r['rule']):r for r in read(e+'_choices')}
 fam=read(e+'_family_results');assert [r['family'] for r in fam]==families
 for i,(d,r) in enumerate(zip(design,fam)):
  f=families[i];q=float(d['Q']);a=np.array([[float(views['E1' if e=='E3' else e,f,m,v]['fixed_native_mae' if e=='E3' else 'new_native_mae']) for v in 'RCP'] for m in models])
  loss=np.array([np.mean([ff[f,m,s] for s in ([0] if m=='Ridge' else [101,203,307])]) for m in models])
  oracle=loss.min();den=max(oracle,1e-6*q)
  choices={'B2':a[:,1].argmin(),'B3':a[:,2].argmin()}
  if e=='E3':choices.update(RCP_PRR=choose(a),CP_PRR=choose(a[:,1:]))
  else:choices.update(PRR=choose(a))
  reg={}
  for rule,j in choices.items():
   ref=expected[f,rule];assert models[j]==ref['model']
   reg[rule]=(loss[j]-oracle)/den
   for k,v in [('regret',reg[rule]),('oracle',oracle),('denominator',den),('native_mae',loss[j])]:check(v,ref[k])
   identities.append(dict(experiment=e,family=f,rule=rule,model=models[j],native=loss[j],oracle=oracle,denominator=den,regret=reg[rule]))
  sub={h+'_regret':v for h,v in reg.items()}
  if e=='E3':
   for l,b in [('RCP','CP'),('B2','CP'),('B3','CP'),('B2','RCP'),('B3','RCP')]:
    sub[l+'_minus_'+b]=reg.get(l,reg.get(l+'_PRR'))-reg[b+'_PRR']
   plot[i].update(fixed=sub['B2_minus_RCP'],remove_R=sub['RCP_minus_CP'],RCP=reg['RCP_PRR'],CP=reg['CP_PRR'])
   check(plot[i]['fixed'],read('original')[i]['B2_minus_PRR'])
  else:
   fixed,base,f0=scores['E3',f];delta=(fixed-loss)/q
   sub[quality]=delta.mean()
   for m,x in zip(models,delta):sub[m+'_fixed_minus_new_over_Q']=x
   for j,k in itertools.combinations(range(3),2):
    key='RCP'[j]+'-'+'RCP'[k];x=np.mean(abs(base[:,j]-base[:,k])/q-abs(a[:,j]-a[:,k])/q)
    sub[key+'_absolute_gap_reduction_over_Q']=x
    if e=='E1':plot[i][key]=x
   for h in ['B2','B3']:
    sub[h+'_minus_PRR']=reg[h]-reg['PRR'];sub['change_'+h+'_minus_PRR']=sub[h+'_minus_PRR']-f0[h+'_minus_RCP']
   sub['future_class_rank_discordance']=np.mean([abs(np.sign(loss[j]-loss[k])-np.sign(fixed[j]-fixed[k]))/2 for j,k in itertools.combinations(range(5),2)])
   plot[i][e]=sub['B2_minus_PRR'];plot[i]['quality_'+e]=sub[quality]
   for m,x in zip(models,delta):plot[i][e+'_'+m]=x
  for key in sub.keys()&r.keys():check(sub[key],r[key])
  scores[e,f]=(loss,a,sub)
  allrows.extend(dict(experiment=e,family=f,metric=k,value=v) for k,v in sub.items())
write('family',allrows);write('choices',identities);write('fig7_points',plot)
def interval(x):return np.quantile(x,[.025,.975],method='linear')
def tail(x):
 n=x.shape[-1]/4;w=np.clip(n-np.arange(x.shape[-1]),0,1)
 return (np.sort(x,axis=-1)[...,::-1]*w).sum(axis=-1)/n
summaries=[];influence=[];tails=[];td=[]
for tag,seed in [('original',20261014),('E1',370101),('E2',370201),('short',370202),('E3',370301)]:
 fs=[d['family'] for d in design if tag!='short' or int(d['W_E2'])<4]
 e={'original':'E3','short':'E2'}.get(tag,tag);n=len(fs)
 ix=np.random.Generator(np.random.PCG64(seed)).integers(0,n,(10000,n))
 def vector(k):return np.array([scores[e,f][2][k] for f in fs])
 if tag=='original':
  x=vector('B2_minus_RCP');lo,hi=interval(x[ix].mean(1));assert [round(i,4) for i in [lo,hi]]==[-.0361,.0488]
  refs=[dict(contrast='B2_minus_RCP')]
 else:refs=read(tag+'_paired_statistics')
 if tag in ('E1','E2'):refs+=[r for r in read('additional') if r['experiment']==tag]
 for r in refs:
  k=r['contrast'];x=vector(k);lo,hi=interval(x[ix].mean(1));ml,mh=interval(np.median(x[ix],axis=1))
  rec=dict(population=tag,contrast=k,N=n,mean=x.mean(),mean_ci_low=lo,mean_ci_high=hi,median=np.median(x),median_ci_low=ml,median_ci_high=mh,positive=sum(x>0),zero=sum(x==0),negative=sum(x<0),minimum=x.min(),maximum=x.max())
  for key in set(r)&set(rec)-{'contrast','population'}:check(rec[key],r[key])
  summaries.append(rec)
 if tag=='original':continue
 for r in read(tag+'_influence'):
  k=r['contrast'];x=vector(k);i=fs.index(r['omitted']);v=np.delete(x,i).mean()
  check(v,r['leave_one_out_mean']);check(x[i],r['effect'])
  influence.append(dict(population=tag,contrast=k,omitted=fs[i],full=x.mean(),remaining=v,change=v-x.mean()))
 for r in read(tag+'_regret_tails'):
  x=vector(r['rule']+'_regret');t=dict(mean=x.mean(),median=np.median(x),q75=np.quantile(x,.75),q90=np.quantile(x,.9),max=x.max(),worst_quarter_mean=tail(x))
  for k in t:check(t[k],r[k])
  tails.append(dict(population=tag,rule=r['rule'],**t))
 for r in read(tag+'_tail_differences'):
  a,b=[vector(k+'_regret') for k in r['contrast'].split(' minus ')];lo,hi=interval(tail(a[ix])-tail(b[ix]));diff=tail(a)-tail(b)
  check(lo,r['ci_low']);check(hi,r['ci_high']);check(diff,next(v for k,v in r.items() if k.startswith('difference')))
  td.append(dict(population=tag,contrast=r['contrast'],difference=diff,low=lo,high=hi))
write('intervals',summaries);write('influence',influence);write('tails',tails);write('own_tail_differences',td)
def rho(a,b):
 def ranks(x):
  r=rankdata(x,axis=-1,method='average');return r-r.mean(axis=-1,keepdims=True)
 x,y=ranks(a),ranks(b)
 return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
diagnostics=read('diagnostics');assert [r['family'] for r in diagnostics]==families
ix=np.random.default_rng(370302).integers(0,24,(10000,24));b=vector('RCP_minus_CP');res=[]
for r in read('associations'):
 x=np.array([float(z[r['diagnostic']]) for z in diagnostics]);z=rho(x[ix],b[ix]);z=z[np.isfinite(z)];lo,hi=interval(z)
 for v,k in [(len(z),'valid_bootstrap'),(lo,'ci_low'),(hi,'ci_high'),(rho(x,b),'spearman')]:check(v,r[k])
 res.append(dict(diagnostic=r['diagnostic'],rho=rho(x,b),low=lo,high=hi,valid=len(z)))
write('correlations',res)
print('Checked',len(identities),'choices,',len(summaries),'interval rows,',len(influence),'omissions,',len(td),'tail contrasts,',len(res),'correlations.')

