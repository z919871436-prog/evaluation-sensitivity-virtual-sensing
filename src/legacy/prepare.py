from common import *
import io,zipfile,sys,platform,torch,sklearn,scipy,shutil

def prepare():
 if (F/'seal.json').exists():raise RuntimeError('Freeze exists; do not overwrite')
 for d in ['configs','data','split_manifests','models','predictions','metrics','logs','geometry','plots','tables','validation']:(E/d).mkdir(parents=True,exist_ok=True)
 (F/'03_Split_Manifests').mkdir(parents=True,exist_ok=True)
 protected=json.loads((R/'evidence/preservation_before.json').read_text())
 for p in list(R.glob('*.md'))+list((R/'evidence').glob('*'))+[R/'artifact_manifest.json']:
  if p.is_file():protected[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in protected.items()),'Prior source hash mismatch'
 dump(E/'validation/protected_before.json',protected)
 frames={}
 d=pd.read_csv(H/'results.csv',usecols=['timestamp','temperature','humidity','light_intensity']);d.index=pd.to_datetime(d.pop('timestamp'),unit='s',utc=True).dt.tz_convert('Asia/Singapore').dt.tz_localize(None);d=d.loc[(d.index>='2026-02-13 02:13')&(d.index<'2026-03-25 02:13')];frames['A']=d.resample('1min').mean().reindex(pd.date_range('2026-02-13 02:13','2026-03-25 02:12',freq='1min'))
 d=pd.read_csv(H/'input.csv');d.columns=d.columns.str.strip();d.index=pd.to_datetime(d.pop('DateTime'),format='%m/%d/%Y %H:%M');frames['Tetouan']=d
 aq=H/'AirQualityUCI.csv';d=pd.read_csv(aq,sep=';',decimal=',').dropna(axis=1,how='all').dropna(axis=0,how='all');d.index=pd.to_datetime(d.pop('Date')+' '+d.pop('Time'),format='%d/%m/%Y %H.%M.%S');frames['AirQuality']=d.replace(-200,np.nan)
 bz=H/'fwlmb11wni392kodtyljkw4n2.zip';chunks=[]
 with zipfile.ZipFile(bz) as z:
  names=sorted(n for n in z.namelist() if n.endswith('.csv'))
  for i,n in enumerate(names):
   d=pd.read_csv(io.BytesIO(z.read(n)));chunks.append(d.loc[d.DeviceId.eq('D')&d.Sensor.isin(['Temperature','Humidity','Light']),['Time','Sensor','Value']])
   if i%750==0:print('prepare archive',i,len(names),flush=True)
 d=pd.concat(chunks).pivot_table(index='Time',columns='Sensor',values='Value',aggfunc='mean').sort_index();d.index=pd.to_datetime(d.index,unit='s',utc=True);frames['Bristol_D']=d.resample('1min').mean()
 sourcepaths=[H/'results.csv',H/'input.csv',aq,bz]
 dump(F/'01_Dataset_Hashes.json',{str(p):sha(p) for p in sourcepaths})
 dump(F/'02_Task_Schemas.json',SCHEMAS);dump(F/'04_Window_Stride_Config.json',{k:dict(lengths=v['lengths'],strides='L,L/2,1',primary_L=v['primary_L'],primary_stride=1) for k,v in SCHEMAS.items()});dump(F/'05_Model_Configs.json',MODELS);dump(F/'06_Seed_Config.json',dict(partition=SEEDS,fitting=FITSEEDS,bootstrap=901))
 configs={};allgeometry=[];splits={};cells=[]
 for ds in DATASETS:
  v=SCHEMAS[ds];d=frames[ds][v['predictors']+[v['target']]].sort_index();assert d.index.is_unique
  assert (d.index.to_series().diff().dropna().dt.total_seconds()==v['seconds']).all()
  x=d[v['predictors']].to_numpy(float);y=d[v['target']].to_numpy(float);n=len(d);dev=int(.1*n)
  timestamps=np.asarray([t.isoformat() for t in d.index]);np.savez_compressed(E/'data'/f'{ds}.npz',x=x,y=y,timestamps=timestamps)
  xm=np.nanmean(x[:dev],axis=0);xs=np.nanstd(x[:dev],axis=0);ym=float(np.nanmean(y[:dev]));ys=float(np.nanstd(y[:dev]));iqr=float(np.nanquantile(y[:dev],.75)-np.nanquantile(y[:dev],.25))
  pp=dict(x_mean=xm.tolist(),x_std=np.where(xs==0,1,xs).tolist(),y_mean=ym,y_std=ys if ys else 1,reference_iqr=iqr,reference_rows=[0,dev],std_ddof=0,zero_x_sd=(xs==0).tolist(),zero_y_sd=ys==0)
  dump(E/'configs'/f'{ds}_preprocessing.json',pp)
  def save_split(arm,L,stride,seed,tr,te,guard,extra):
   tr=np.sort(np.asarray(tr,dtype=np.int64));te=np.sort(np.asarray(te,dtype=np.int64));sid=f'{ds}_{arm}_L{L}_s{stride}_p{seed}'
   assert len(np.unique(tr))==len(tr) and len(np.unique(te))==len(te) and not np.intersect1d(tr,te).size
   assert (te-L+1>=dev+L).all(),'reference/guard violation'
   geo=geometry(tr,te,L,n,v['seconds']);assert arm in ['S1','C1'] or geo['test_shared_count']==0
   valid=endpoints(x,y,L,stride);assert np.isin(tr,valid).all() and np.isin(te,valid).all()
   path=F/'03_Split_Manifests'/f'{sid}.npz';np.savez_compressed(path,train=tr,test=te)
   info=dict(split_id=sid,dataset=ds,task=v['target'],entity=v['entity'],L=L,stride=stride,partition_seed=seed,guard=guard,reference_end=dev,train_first=str(timestamps[tr[0]-L+1]),train_last=str(timestamps[tr[-1]]),test_first=str(timestamps[te[0]-L+1]),test_last=str(timestamps[te[-1]]),manifest_hash=sha(path),**geo,**extra)
   dump(F/'03_Split_Manifests'/f'{sid}.json',info);allgeometry.append(info);splits[sid]=info;return sid
  for L in v['lengths']:
   for stride in sorted([1,L//2,L]):
    e=endpoints(x,y,L,stride);common=e[e<dev-L];pool=e[e-L+1>=dev+L]
    # Preserve global endpoint lattice from audit. Guard and cut use raw-bin index.
    start=dev+L;cut=start+int(.7*(n-start));primary=L==v['primary_L'] and stride==1
    teststart=cut+4*L if primary else cut+L
    test=e[e-L+1>=teststart]
    cleanpools={G:pool[pool<teststart-G] for G in ([0,L,4*L] if primary else [L])}
    rejection=np.arange(L-1,n,stride);bad=rejection[~np.isin(rejection,e)];np.savez_compressed(E/'split_manifests'/f'{ds}_L{L}_s{stride}_eligibility.npz',eligible=e,rejected=bad,missing_target=~np.isfinite(y[bad]),predictor_history_incomplete=np.array([not np.isfinite(x[t-L+1:t+1]).all() for t in bad]))
    for seed in SEEDS:
     rng=np.random.default_rng(seed);perm=rng.permutation(pool);rt=perm[:int(.7*len(perm))];rtest=perm[int(.7*len(perm)):];count=min(len(rt),*(len(z) for z in cleanpools.values()));assert count>0 and len(test)>0
     # Do not downsample common development examples. Fresh same seeded ordering of each pool.
     draw=lambda a: np.random.default_rng(seed).permutation(np.sort(a))[:count]
     sid1=save_split('S1',L,stride,seed,np.r_[common,draw(rt)],rtest,0,dict(post_reference_start=start,cut=cut,common_test_start=teststart,matched_post_reference_count=count))
     for G,cp in cleanpools.items():
      arm='S4' if G==L else 'G'+str(G//L)
      save_split(arm,L,stride,seed,np.r_[common,draw(cp)],test,G,dict(post_reference_start=start,cut=cut,common_test_start=teststart,train_boundary_exclusive=teststart-G,matched_post_reference_count=count))
  L=v['primary_L'];e=endpoints(x,y,L,1);common=e[e<dev-L]
  for seed in SEEDS:
   rng=np.random.default_rng(seed);phase=int(rng.integers(4*L));test=e[(e>=dev+2*L)&((e-(L-1))%(4*L)==phase)];pool=e[(e>=dev+2*L)&~np.isin(e,test)];tm=coverage(test,L,n);cs=np.r_[0,np.cumsum(tm)];clean=pool[(cs[pool+1]-cs[pool-L+1])==0];tr0=[];tr1=[];strata=[]
   for j in range(10):
    lo=dev+(n-dev)*j//10;hi=dev+(n-dev)*(j+1)//10;a0=clean[(clean>=lo)&(clean<hi)];a1=pool[(pool>=lo)&(pool<hi)];take=min(len(a0),int(.7*len(a1)));tr0.extend(rng.choice(a0,take,replace=False));tr1.extend(rng.choice(a1,take,replace=False));strata.append(dict(lo=lo,hi=hi,n=take,clean_candidates=len(a0),allowed_candidates=len(a1)))
   for arm,tr in [('C0',tr0),('C1',tr1)]:save_split(arm,L,1,seed,np.r_[common,np.array(tr,dtype=int)],test,0,dict(anchor_phase=phase,anchor_spacing=4*L,strata=strata))
 # Construct stages without duplicated factorial and guard baseline logical cells.
 for stage in ['E','C','factorial','guard']:
  for ds in DATASETS:
   for sid,info in splits.items():
    if info['dataset']!=ds:continue
    primary=info['L']==SCHEMAS[ds]['primary_L'] and info['stride']==1;arm=info['split_id'].split('_L')[0].split('_')[-1]
    selected=(stage=='E' and primary and arm in ['S1','S4']) or (stage=='C' and arm in ['C0','C1']) or (stage=='factorial' and not primary and arm in ['S1','S4']) or (stage=='guard' and arm in ['G0','G4'])
    if not selected:continue
    for model in (['Ridge','RF','LSTM'] if stage in ['E','C'] else ['Ridge']):
     for fs in ([0] if model=='Ridge' else FITSEEDS):
      eid=f'{sid}_{model}_f{fs}';cfg=dict(dataset=ds,task=SCHEMAS[ds]['target'],unit=SCHEMAS[ds]['unit'],arm=arm,L=info['L'],stride=info['stride'],guard=info['guard'],partition_seed=info['partition_seed'],fitting_seed=fs,model=model,parameters=MODELS[model],preprocessing=preprocessing(ds));ch=canonical_hash(cfg)
      z=np.load(F/'03_Split_Manifests'/f'{sid}.npz');supporthash=hashlib.sha256(z['train'].tobytes()).hexdigest();key=canonical_hash(dict(dataset=ds,L=info['L'],model=model,fitting_seed=fs,parameters=MODELS[model],support=supporthash,preprocessing=preprocessing(ds)))
      dump(E/'configs'/f'{eid}.json',cfg);cells.append(dict(experiment_id=eid,stage=stage,dataset=ds,arm=arm,L=info['L'],stride=info['stride'],guard=info['guard'],partition_seed=info['partition_seed'],fitting_seed=fs,model=model,split_id=sid,config_hash=ch,split_manifest_hash=info['manifest_hash'],fit_key=key,train_count=info['train_count'],test_count=info['test_count']))
 df=pd.DataFrame(cells);owners={};df['physical_fit_id']=[owners.setdefault(k,e) for k,e in zip(df.fit_key,df.experiment_id)];assert len(df)==552 and df.groupby('stage').size().to_dict()=={'C':168,'E':168,'factorial':192,'guard':24}
 df.to_csv(F/'08_Fit_Accounting.csv',index=False);pd.DataFrame(allgeometry).drop(columns=['strata'],errors='ignore').to_csv(E/'geometry/all_splits.csv',index=False)
 for ds in DATASETS:
  for seed in SEEDS:
   L=SCHEMAS[ds]['primary_L'];ids=[f'{ds}_{a}_L{L}_s1_p{seed}' for a in ['S4','G0','G4']];zz=[np.load(F/'03_Split_Manifests'/f'{i}.npz') for i in ids]
   assert all(np.array_equal(zz[0]['test'],z['test']) and len(zz[0]['train'])==len(z['train']) for z in zz)
   c0=np.load(F/'03_Split_Manifests'/f'{ds}_C0_L{L}_s1_p{seed}.npz');c1=np.load(F/'03_Split_Manifests'/f'{ds}_C1_L{L}_s1_p{seed}.npz');assert np.array_equal(c0['test'],c1['test']) and len(c0['train'])==len(c1['train'])
 env=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__)
 (F/'09_Environment.txt').write_text(json.dumps(env,indent=2),encoding='utf8')
 (F/'00_Frozen_Protocol.md').write_text('''# Frozen execution protocol
The 11 unchanged feasibility reports and the execution request govern this study. Four families, no B fits. No new model tuning.

## Explicit implementation conventions fixed before outcomes
Raw grid rows are zero-indexed, intervals half-open. Global endpoint lattice is L-1+k*stride, preserved across partitions. Development end d=floor(.1*N); common training endpoints t<d-L (matches audited C implementation). Scaling uses observed values in rows [0,d), population SD (ddof=0), no imputation. Post-reference E window start must be >=d+L. E chronological cut b=d+L+floor(.7*(N-d-L)).

For the primary regime common test input starts >=T=b+4L. Guard arms use training endpoints t<T-G for G=0,L,4L. Thus the G=L primary train boundary is b+3L, not the illustrative pre-audit boundary b. This implements the more precise common-test moving-training-boundary rule in audit 04 and mandated by the execution request; nominal cut b anchors the common test population. All primary arms use training count limited by the smallest G=4L pool and the S1 training pool, preserving common reference examples. Nonprimary factorial S4 uses T=b+L and t<b. No 564-fit alternative is used.

C uses the exact audited sparse-anchor RNG order and ten-stratum matching. All tensors use chronological [oldest,...,current] selected-channel order. Measured target at bin-end availability; no target lags. Sorting retained indices canonicalizes fitting order for fair seeded minibatch coupling and valid deduplication.

The audit specifies 2,000 optimizer updates, taking precedence over the new request to specify maximum epochs. LSTM has no epoch stopping criterion or early stopping; max_epochs is not applicable. Every update samples 64 examples with replacement, a documented fixed implementation of the audited minibatch policy. PyTorch seeded default initialization, Adam defaults explicitly serialized, no scheduler, all 2,000 updates retained. Ridge Cholesky is the explicit deterministic solver choice; RF uses squared error. CPU/RF parallel threads and prediction batch sizes are operational choices, not tuned scientific parameters.

Metric definitions/signs are unchanged. Fitting-seed means are means of individual model errors, not errors of an ensemble. Bootstrap uses fixed seed 901, 2,000 draws, paired calendar-time moving blocks, A 1-day primary/7-day sensitivity, other families 7-day primary/1 and14-day sensitivity; no IID-window significance claim. No application near-tie tolerance has been supplied, so numeric differences and uncertainty are reported without inventing practical significance thresholds.

These explicit engineering conventions resolve implementation details before any scored outcome; they are not claimed to have appeared verbatim in the audit. No dataset/task/length/seed/budget/metric is changed.
''',encoding='utf8')
 (F/'07_Metric_Definitions.md').write_text((R/'06_Model_and_Metric_Design.md').read_text(encoding='utf8'),encoding='utf8')
 dump(F/'10_Code_Hashes.json',{str(p.relative_to(R)):sha(p) for p in (E/'code').glob('*.py')})
 (F/'11_Freeze_Validation.md').write_text(f'# Freeze validation\n\nPASS: exactly four schemas, targets and safe channels; primary L and stride; required seeds; clean S4/C0 geometry; common G=4L-admissible tests with matched counts for all families/seeds; C paired tests/counts; 552 logical cells and {df.physical_fit_id.nunique()} unique physical fits. No forbidden predictor and no B cell. Preparation performed no fitting. Independent gate validator must also pass before smoke.\n',encoding='utf8')
 manifest={str(p.relative_to(R)):sha(p) for root in [F,E/'code',E/'data',E/'configs'] for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='seal.json'}
 dump(F/'seal.json',manifest);print('FREEZE_CREATED',len(df),df.physical_fit_id.nunique(),flush=True)
if __name__=='__main__':prepare()
