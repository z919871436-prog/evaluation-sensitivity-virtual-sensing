"""Timing/count and early-prefix descriptors only; no performance models or metrics."""
from pathlib import Path
import json,math
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];E=R/'15_M03_Evidence';O=R/'13_M03_Design_Freeze';O.mkdir(exist_ok=True)
spec=json.loads((E/'task_views_spec.json').read_text(encoding='utf8'));rows=[];coverage=[];alternatives=[]
def windows(a,w,lo,hi):
 # Source sessions/missing rows stay intact; raw row IDs are support IDs.
 s=a.session_id.to_numpy();ok=a.complete_pair.to_numpy();idx=np.arange(w-1,len(a));good=ok[idx]&ok[idx-w+1]&(s[idx]==s[idx-w+1])&(idx-w+1>=lo)&(idx<=hi)
 return idx[good]
for fid,c in spec.items():
 a=pd.read_pickle(E/'task_views'/f'{fid}.pkl');n=len(a);paired=np.flatnonzero(a.complete_pair.to_numpy());nom=c['nominal_seconds'];t=a.time
 start=int(paired[0]);eligible=paired[(paired>=paired[min(127,len(paired)-1)]) & ((t.iloc[paired]-t.iloc[start]).dt.total_seconds().to_numpy()>=127*nom)]
 end=int(eligible[0]) if len(eligible) else n-1;p=a.iloc[start:end+1];q=p.loc[p.complete_pair];y=q[c['target']].astype(float);iqr=float(y.quantile(.75)-y.quantile(.25));nonstat=float(abs(y.iloc[:len(y)//2].median()-y.iloc[len(y)//2:].median())/iqr) if iqr>0 else None
 pv=p[c['target']].to_numpy(float);sid=p.session_id.to_numpy();valid=p.complete_pair.to_numpy();m=(sid[1:]==sid[:-1])&valid[1:]&valid[:-1];acpairs=int(m.sum());x=pv[:-1][m];z=pv[1:][m];acf=float(pd.Series(x).rank().corr(pd.Series(z).rank())) if acpairs>=32 and np.std(x)>0 and np.std(z)>0 else None
 corrs=[abs(float(q[col].rank().corr(q[c['target']].rank()))) for col in c['numeric_predictors'] if pd.to_numeric(q[col],errors='coerce').nunique()>1];corrs=[v for v in corrs if np.isfinite(v)];dep=float(np.median(corrs)) if corrs else None
 feat_ok=all(v is not None and np.isfinite(v) for v in [nonstat,acf,dep]) and iqr>0 and len(q)>=128
 coverage.append(dict(family_id=fid,primary=c['primary'],prefix_start=str(t.iloc[start]),prefix_end=str(t.iloc[end]),prefix_start_row=start,prefix_end_row=end,paired_count=len(q),elapsed_seconds=(t.iloc[end]-t.iloc[start]).total_seconds(),target_IQR=iqr,nonstationarity=nonstat,lag1_spearman=acf,dependence=dep,acf_pairs=acpairs,prefix_sessions=q.session_id.nunique(),three_features_estimable=feat_ok))
 # Compare sample-count feasibility without observing any model outcomes.
 for w in [4,8,16,32]:
  widx=windows(a,w,end+1,n-1);alternatives.append(dict(family_id=fid,primary=c['primary'],rule='fixed_samples',window_samples=w,nominal_support_span_seconds=(w-1)*nom,eligible_windows=len(widx)))
 w=4;idx=windows(a,w,end+1,n-1);cut=int(idx[int(.8*len(idx))]) if len(idx)>1 else n
 dev=idx[idx<cut];ct=idx[idx-w+1>=cut];nt=min(1000,len(ct),len(dev)//5);ntrain=min(10000,len(dev)-nt);eok=feat_ok and nt>=40 and ntrain>=100
 # M anchors separated by 4W within each valid session, in the same pre-chronological development pool.
 anchors=[]
 for _,g in pd.DataFrame({'idx':dev,'s':a.session_id.iloc[dev].to_numpy()}).groupby('s',sort=False):anchors.extend(g.idx.to_numpy()[w::4*w])
 anchors=np.array(anchors,dtype=int);anchors=anchors[:1000] # deterministic count cap, spread version refined below
 if len(anchors)>0:
  # Stable evenly spaced anchor cap, never based on values.
  allanchors=[]
  for _,g in pd.DataFrame({'idx':dev,'s':a.session_id.iloc[dev].to_numpy()}).groupby('s',sort=False):allanchors.extend(g.idx.to_numpy()[w::4*w])
  allanchors=np.array(allanchors);anchors=allanchors[np.linspace(0,len(allanchors)-1,min(1000,len(allanchors)),dtype=int)]
 overlap=np.zeros(len(dev),bool)
 if len(anchors):
  j=np.searchsorted(anchors,dev);left=anchors[np.maximum(0,j-1)];right=anchors[np.minimum(len(anchors)-1,j)];overlap=(abs(dev-left)<w)|(abs(dev-right)<w)
 c1=dev[~np.isin(dev,anchors)];c0=dev[~overlap];mcount=min(10000,len(c0));mok=feat_ok and len(anchors)>=20 and mcount>=100
 for seed in [11,23,37]:
  rng=np.random.Generator(np.random.PCG64(seed));rt=np.sort(rng.choice(dev,nt,replace=False)) if nt else np.array([],int);rtpool=dev[~np.isin(dev,rt)];rtrain=np.sort(rng.choice(rtpool,ntrain,replace=False)) if ntrain>0 else np.array([],int);ctrain=np.sort(rng.choice(dev,ntrain,replace=False)) if ntrain>0 else np.array([],int);ctest=np.sort(rng.choice(ct,nt,replace=False)) if nt else np.array([],int)
  assert not len(np.intersect1d(rtrain,rt)) and not len(np.intersect1d(ctrain,ctest))
  assert not len(ctrain) or not len(ctest) or ctrain.max()<ctest.min()-w+1
  assert not len(rtrain) or rtrain.max()<cut
  # Five fixed row-position time strata; exact matched C1/C0 counts per stratum.
  elapsed=(t-t.iloc[0]).dt.total_seconds().to_numpy();edge_end=elapsed[min(cut,n-1)];edges=np.linspace(elapsed[min(end+1,n-1)],max(elapsed[min(end+1,n-1)]+1,edge_end),6);c1s=np.clip(np.searchsorted(edges,elapsed[c1],side='right')-1,0,4);c0s=np.clip(np.searchsorted(edges,elapsed[c0],side='right')-1,0,4);counts0=np.array([(c0s==k).sum() for k in range(5)]);cap=min(10000,int(counts0.sum()));alloc=np.floor(counts0*cap/max(1,counts0.sum())).astype(int)
  for k in np.argsort(-(counts0*cap/max(1,counts0.sum())-alloc),kind='stable')[:cap-alloc.sum()]:alloc[k]+=1
  s1=[];s0=[]
  for k,num in enumerate(alloc):
   s1.extend(rng.choice(c1[c1s==k],num,replace=False));s0.extend(rng.choice(c0[c0s==k],num,replace=False))
  s1=np.array(s1,dtype=int);s0=np.array(s0,dtype=int)
  if len(anchors) and len(s0):assert not np.any(np.min(abs(s0[:,None]-anchors[None,:]),axis=1)<w)
  inter=int(sum(np.any(abs(v-anchors)<w) for v in s1)) if len(anchors) else 0
  rows.append(dict(family_id=fid,primary=c['primary'],partition_seed=seed,window_samples=w,eligible_windows=len(idx),prefix_end_row=end,chronological_boundary_row=cut,chronological_boundary_time=str(t.iloc[cut]) if cut<n else '',development_windows=len(dev),chronological_test_pool=len(ct),train_each_E=ntrain,test_each_E=nt,E_feasible=eok,chronological_support_disjoint=True,chronological_test_targets_absent_both_training_arms=True,M_common_test=len(anchors),M_train_each=len(s0),M_stratum_counts=json.dumps(alloc.tolist()),M_C1_intersecting_train=inter,M_C0_intersecting_train=0,M_feasible=mok and inter>0,reason='PASS' if eok else ('PREFIX_DESCRIPTOR_UNAVAILABLE' if not feat_ok else 'INSUFFICIENT_WINDOWS')))
 print(fid,'prefix',len(q),'iqr',round(iqr,5),'feat',feat_ok,'windows',len(idx),'E',ntrain,nt,eok,'M',len(anchors),mok,flush=True)
for r in rows:
 r['support_audit_basis']='Exact synchronous native row IDs'
 if r['family_id']=='N009':
  r.update(E_feasible=False,M_feasible=False,chronological_support_disjoint=False,reason='ASOF_RAW_CHANNEL_SUPPORT_IDS_NOT_RETAINED',support_audit_basis='Row-level counts only; not proof of raw-channel support disjointness')
pd.DataFrame(rows).to_csv(O/'M03_SPLIT_FEASIBILITY_AUDIT.csv',index=False)
pd.DataFrame(coverage).to_csv(E/'prefix_feature_coverage.csv',index=False)
pd.DataFrame(alternatives).to_csv(E/'window_options_counts.csv',index=False)


