"""Frozen M04A inputs, split/support QA and prefix features; no performance fits."""
from pathlib import Path
import json,hashlib,sys,platform,subprocess,csv
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'17_M04A_Outcomes';EX=R/'19_M04A_Execution';E=R/'15_M03_Evidence'
for folder in [O,EX,O/'inputs',O/'splits',O/'prefix',O/'predictions',O/'preprocessing',O/'fit_records',O/'failures',R/'18_M04A_Decision']:folder.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def support(v):return np.unique((np.asarray(v)[:,None]+np.arange(-3,1)).ravel())
def gap(x,y):
 y=np.sort(y);i=np.searchsorted(y,x);return float(np.minimum(abs(x-y[np.minimum(i,len(y)-1)]),abs(x-y[np.maximum(i-1,0)])).min())
def windows(a,end):
 sid=a.session_id.to_numpy();ok=a.complete_pair.to_numpy();idx=np.arange(3,len(a));return idx[ok[idx]&ok[idx-3]&(sid[idx]==sid[idx-3])&(idx-3>end)]
expected='F001 F002 F003 F006 F007 F010 F019 F021 F023 F024 F025 F031 F037 F040 F049 F058 F059 N001 N003 N004 N005 N006 N007 N008'.split()
spec=json.loads((E/'task_views_spec.json').read_text(encoding='utf8'));pop=pd.read_csv(R/'13_M03_Design_Freeze/M03_PRIMARY_POPULATION.csv').set_index('family_id');audit=pd.read_csv(R/'13_M03_Design_Freeze/M03_SPLIT_FEASIBILITY_AUDIT.csv').set_index(['family_id','partition_seed']);oldpref=pd.read_csv(E/'prefix_feature_coverage.csv').set_index('family_id')
assert sorted(pop[pop.primary_analysis_inclusion].index)==expected
hashrows=[]
for rel,h in json.loads((E/'M03_PACKAGE_HASHES.json').read_text()).items():assert sha(R/rel)==h;hashrows.append(dict(path=rel,sha256=h,kind='M03_FROZEN'))
am=R/'15_M03_1_Amendment/M03_1_HASH_MANIFEST.txt'
for line in am.read_text(encoding='utf8').splitlines():
 if len(line)>66 and all(x in '0123456789abcdef' for x in line[:64]) and line[64:66]=='  ':assert sha(Path(line[66:]))==line[:64]
for p in list((R/'15_M03_1_Amendment').glob('*'))+list((R/'16_M03_1_Decision').glob('*')):
 hashrows.append(dict(path=str(p.relative_to(R)),sha256=sha(p),kind='M03_1_FROZEN'))
for p in [R/'06_M02_5_Hardening/FINAL_FAMILY_REGISTRY.csv',R/'06_M02_5_Hardening/FINAL_PRIMARY_TASK_REGISTRY.csv',R/'10_SD02_Candidate_Hardening/SD02_PRIMARY_TASK_REGISTRY.csv',R/'10_SD02_Candidate_Hardening/SD02_FAMILY_HARDENING_REGISTRY.csv']:
 hashrows.append(dict(path=str(p.relative_to(R)),sha256=sha(p),kind='SOURCE_REGISTRY'))
manifest=[];qa=[];features=[]
for fid in expected:
 c=spec[fid];pkl=E/'task_views'/f'{fid}.pkl';a=pd.read_pickle(pkl);hashrows.append(dict(path=str(pkl.relative_to(R)),sha256=sha(pkl),kind='TASK_VIEW'));t=a.time;elapsed=(t-t.iloc[0]).dt.total_seconds().to_numpy();pairs=np.flatnonzero(a.complete_pair.to_numpy());start=int(pairs[0]);eligible=pairs[(pairs>=pairs[127])&(elapsed[pairs]-elapsed[start]>=127*c['nominal_seconds'])];end=int(eligible[0]);qidx=pairs[(pairs>=start)&(pairs<=end)];q=a.iloc[qidx];y=q[c['target']].astype(float);iqr=float(y.quantile(.75)-y.quantile(.25));half=len(y)//2;rawshift=float(abs(y.iloc[:half].median()-y.iloc[half:].median())/iqr);d1=float(np.log1p(rawshift));p=a.iloc[start:end+1];v=p.complete_pair.to_numpy();si=p.session_id.to_numpy();m=(si[1:]==si[:-1])&v[1:]&v[:-1];left=np.arange(start,end)[m];right=left+1
 rho=float(a[c['target']].iloc[left].reset_index(drop=True).rank().corr(a[c['target']].iloc[right].reset_index(drop=True).rank()));numcols=[col for col in c['numeric_predictors'] if pd.to_numeric(q[col],errors='coerce').nunique()>1];corrs={col:abs(float(q[col].rank().corr(y.rank()))) for col in numcols};d3=float(np.median(list(corrs.values())));d2=abs(rho)
 assert len(left)>=32 and half>=64 and len(y)-half>=64 and iqr>0 and np.isfinite([d1,d2,d3]).all()
 ref=oldpref.loc[fid];assert end==ref.prefix_end_row and start==ref.prefix_start_row and np.allclose([iqr,rawshift,rho,d3],[ref.target_IQR,ref.nonstationarity,ref.lag1_spearman,ref.dependence],rtol=1e-10,atol=1e-12)
 prefixpath=O/'prefix'/f'{fid}_indices.npz';np.savez_compressed(prefixpath,all_interval_rows=np.arange(start,end+1),paired=qidx,descriptor1_early=qidx[:half],descriptor1_late=qidx[half:],descriptor2_left=left,descriptor2_right=right,descriptor3_rows=qidx)
 feature=dict(family_id=fid,task_id=c['task_id'],descriptor_1=d1,descriptor_2=d2,descriptor_3=d3,prefix_IQR=iqr,prefix_start_index=start,prefix_end_index=end,prefix_start=str(t.iloc[start]),prefix_end=str(t.iloc[end]),complete_pair_count=len(qidx),elapsed_span_seconds=elapsed[end]-elapsed[start],prefix_sessions=int(q.session_id.nunique()),prefix_missing_rows=end-start+1-len(qidx),prefix_max_gap_seconds=float(np.diff(elapsed[start:end+1]).max()),numeric_applicable_predictors=json.dumps(numcols),descriptor_source_indices=str(prefixpath.relative_to(R)),descriptor_mask='ALL_THREE_ELIGIBLE',feature_values_verified_against_M03=True)
 features.append(feature);idx=windows(a,end);cut=int(idx[int(.8*len(idx))]);dev=idx[idx<cut];ct=idx[idx-3>=cut];nt=min(1000,len(ct),len(dev)//5);ntrain=min(10000,len(dev)-nt);assert nt>=40 and ntrain>=100
 anchors=[]
 for _,g in pd.DataFrame({'idx':dev,'s':a.session_id.iloc[dev].to_numpy()}).groupby('s',sort=False):anchors.extend(g.idx.to_numpy()[4::16])
 anchors=np.array(anchors,dtype=int);anchors=anchors[np.linspace(0,len(anchors)-1,min(1000,len(anchors)),dtype=int)]
 j=np.searchsorted(anchors,dev);overlap=(abs(dev-anchors[np.maximum(0,j-1)])<4)|(abs(dev-anchors[np.minimum(len(anchors)-1,j)])<4)
 c1=dev[~np.isin(dev,anchors)];c0=dev[~overlap];edges=np.linspace(elapsed[end+1],max(elapsed[end+1]+1,elapsed[cut]),6);c1s=np.clip(np.searchsorted(edges,elapsed[c1],side='right')-1,0,4);c0s=np.clip(np.searchsorted(edges,elapsed[c0],side='right')-1,0,4);counts0=np.array([(c0s==k).sum() for k in range(5)]);cap=min(10000,counts0.sum());alloc=np.floor(counts0*cap/counts0.sum()).astype(int)
 for k in np.argsort(-(counts0*cap/counts0.sum()-alloc),kind='stable')[:cap-alloc.sum()]:alloc[k]+=1
 for seed in [11,23,37]:
  frozen=audit.loc[(fid,seed)];assert [len(idx),cut,nt,ntrain]==[frozen.eligible_windows,frozen.chronological_boundary_row,frozen.test_each_E,frozen.train_each_E]
  rng=np.random.Generator(np.random.PCG64(seed));rt=np.sort(rng.choice(dev,nt,replace=False));rp=dev[~np.isin(dev,rt)];rtrain=np.sort(rng.choice(rp,ntrain,replace=False));ctrain=np.sort(rng.choice(dev,ntrain,replace=False));ctest=np.sort(rng.choice(ct,nt,replace=False))
  conditions=[('E','random',rtrain,rt),('E','chronological',ctrain,ctest)]
  if fid!='F049':
   tr1=[];tr0=[]
   for k,num in enumerate(alloc):tr1.extend(rng.choice(c1[c1s==k],num,replace=False));tr0.extend(rng.choice(c0[c0s==k],num,replace=False))
   tr1=np.sort(tr1);tr0=np.sort(tr0);assert len(anchors)==frozen.M_common_test and len(tr0)==frozen.M_train_each and alloc.tolist()==json.loads(frozen.M_stratum_counts)
   assert sum(np.any(abs(i-anchors)<4) for i in tr1)==frozen.M_C1_intersecting_train
   conditions += [('M','C1',tr1,anchors),('M','C0',tr0,anchors)]
  for protocol,arm,train,test in conditions:
   key=f'{fid}_{protocol}_{arm}_p{seed}';ts=support(train);vs=support(test);shared=len(np.intersect1d(ts,vs));assert not len(np.intersect1d(train,test));assert ts.min()>end and vs.min()>end and train.max()<cut
   assert a.complete_pair.iloc[ts].all() and a.complete_pair.iloc[vs].all()
   assert np.all(a.session_id.iloc[train].to_numpy()==a.session_id.iloc[train-3].to_numpy())
   if arm in ['chronological','C0']:assert shared==0
   if arm=='C1':assert shared>0
   qa_row=dict(family_id=fid,protocol=protocol,arm=arm,partition_seed=seed,split_id=key,train_count=len(train),test_count=len(test),train_start=str(t.iloc[train[0]]),train_end=str(t.iloc[train[-1]]),test_start=str(t.iloc[test[0]]),test_end=str(t.iloc[test[-1]]),shared_raw_support_count=shared*len(c['predictors']),shared_time_row_count=shared,minimum_temporal_gap=gap(elapsed[ts],elapsed[vs]),minimum_endpoint_gap_seconds=gap(elapsed[train],elapsed[test]),prefix_end_index=end,chronological_boundary=cut,all_support_after_prefix=True,train_test_endpoint_intersection=0,training_targets_before_final_block=True,session_safe=True,counts_match_M03=True,time_stratum_counts=json.dumps(alloc.tolist()) if protocol=='M' else '',time_of_day_histogram=json.dumps(t.iloc[test].dt.hour.value_counts().sort_index().to_dict()) if fid!='F049' else 'DATE_ONLY_NOT_APPLICABLE',month_histogram=json.dumps(t.iloc[test].dt.month.value_counts().sort_index().to_dict()))
   qa.append(qa_row);split=O/'splits'/f'{key}.npz';np.savez_compressed(split,train=train,test=test,train_support=ts,test_support=vs,train_timestamps=t.iloc[train].astype(str).to_numpy(dtype=str),test_timestamps=t.iloc[test].astype(str).to_numpy(dtype=str));pre={'numeric':{},'categorical':{},'train_unique_support_count':len(ts),'fit_only_on_train':True};encoded=[]
   for col in c['predictors']:
    if col in c['numeric_predictors']:
     value=a[col].to_numpy(dtype=float);mean=float(np.mean(value[ts]));sd=float(np.std(value[ts],ddof=0));sd=sd if sd>0 else 1.;pre['numeric'][col]={'mean':mean,'sd':sd};encoded.append(((value-mean)/sd)[:,None])
    else:
     cats=sorted(str(x) for x in a[col].iloc[ts].unique());pre['categorical'][col]=cats;vals=a[col].astype(str).to_numpy();encoded.append(np.stack([vals==x for x in cats],axis=1).astype(float))
   X=np.concatenate(encoded,axis=1);trainrows=train[:,None]+np.arange(-3,1);testrows=test[:,None]+np.arange(-3,1);xtr=X[trainrows];xte=X[testrows];ytr=a[c['target']].iloc[train].to_numpy(float);ym=float(ytr.mean());ys=float(ytr.std());ys=ys if ys>0 else 1.;pre['target']={'mean':ym,'sd':ys};assert np.isfinite(xtr).all() and np.isfinite(xte).all() and np.isfinite(ytr).all()
   inp=O/'inputs'/f'{key}.npz';np.savez_compressed(inp,X_train=xtr,X_test=xte,y_train=(ytr-ym)/ys,target_mean=ym,target_sd=ys,test_index=test,test_timestamp=t.iloc[test].astype(str).to_numpy(dtype=str))
   # Sealed labels separate from fit inputs; workers open only after native predictions are persisted.
   np.savez_compressed(O/'inputs'/f'{key}_scoring_labels.npz',y_true=a[c['target']].iloc[test].to_numpy(float));js(O/'preprocessing'/f'{key}.json',pre)
   for model,seeds in [('Ridge',[0]),('RF',[101,203,307]),('LSTM',[101,203,307])]:
    for fitseed in seeds:
     fitid=f'{key}_{model}_s{fitseed}';manifest.append(dict(**qa_row,task_id=c['task_id'],model=model,fitting_seed=fitseed,model_fit_id=fitid,input_artifact=str(inp.relative_to(R)),split_artifact=str(split.relative_to(R)),train_indices=str(split.relative_to(R))+'::train',test_indices=str(split.relative_to(R))+'::test',preprocessing_artifact=str((O/'preprocessing'/f'{key}.json').relative_to(R)),planned_reuse_status='NEW_PHYSICAL_FIT',fit_status='PENDING'))
 print(fid,'prepared',sum(x['family_id']==fid for x in manifest),'fits; split/prefix checks PASS',flush=True)
pd.DataFrame(manifest).to_csv(O/'M04A_EXECUTION_MANIFEST.csv',index=False);pd.DataFrame(qa).to_csv(O/'M04A_SPLIT_SUPPORT_QA.csv',index=False);pd.DataFrame(features).to_csv(O/'M04A_FROZEN_META_FEATURES.csv',index=False);pd.DataFrame(hashrows).to_csv(EX/'frozen_input_hashes.csv',index=False)
assert len(manifest)==1974 and len(features)==24 and len(qa)==282
js(EX/'preflight_status.json',{'PASS':True,'E_families':24,'M_families':23,'planned_fits':1974,'all_counts_match_frozen':True,'prefix_values_match_frozen':True,'outcomes_generated':False})
print('PREFLIGHT COMPLETE',flush=True)
