"""Full native ingestion and deterministic integrity masks; no performance models."""
import pathlib,json,io,zipfile,pandas as pd,numpy as np,hashlib
R=pathlib.Path(__file__).resolve().parents[2];E=R/'12_SD02_Evidence'; RAW=E/'raw'; OUT=E/'parsed';OUT.mkdir(exist_ok=True)
CFG=json.loads((E/'task_spec_pre_QA.json').read_text(encoding='utf8'));logs={}
def pang(fid):
 f=next((RAW/fid).glob('*.txt'));text=f.read_text(encoding='utf8');head,body=text.split('*/',1);(OUT/(fid+'_metadata.txt')).write_text(head,encoding='utf8');return pd.read_csv(io.StringIO(body.strip()),sep='\t')
def zread(fid,term,**kw):
 z=zipfile.ZipFile(next((RAW/fid).glob('*.zip')));names=[n for n in z.namelist() if term in n];assert len(names)==1,(term,names)
 return pd.read_csv(z.open(names[0]),**kw)
def times(s,utc=False):return pd.to_datetime(s,format='mixed',errors='coerce',utc=utc)
import sys
if len(sys.argv)>1:
 logs=json.loads((E/'ingestion_profiles.json').read_text(encoding='utf8'));CFG={k:v for k,v in CFG.items() if k==sys.argv[1]}
for fid,c in CFG.items():
 meta={'family_id':fid,'alignment':'native same-row','timezone':'UNKNOWN; naive local clock retained without timezone conversion'}
 try:
  if fid=='N001':
   all_=pd.read_csv(RAW/fid/'data.csv');d=all_.copy();d['time']=times(d['timestamp'],utc=True);meta['timezone']='Explicit +01:00 in native timestamps; converted to UTC'
  elif fid=='N002':
   all_=pd.read_excel(next((RAW/fid).glob('*.xlsx')),sheet_name='Sheet1');d=all_.copy();d['time']=times(d['Timestamp']);meta['timezone']='Local plant clock, DST spring gap documented; no invented UTC correction'
  elif fid=='N003':
   all_=pd.read_csv(RAW/fid/'data_2020.csv',sep=';',skiprows=[1]);d=all_.copy();d['time']=times(d['Time'],utc=True);meta['timezone']='Native explicit UTC'
  elif fid=='N004':
   z=zipfile.ZipFile(next((RAW/fid).glob('*.zip')));parts=[];counts={};dup={}
   for ch in [c['target']]+c['predictors']:
    name=next(n for n in z.namelist() if n.startswith('kostakioi_'+ch+'_'));a=pd.read_csv(z.open(name),header=None,names=['time',ch,'flag'],dtype={'flag':'str'});a['time']=times(a['time']);counts[ch]=len(a);dup[ch]=int(a['time'].duplicated(keep=False).sum());a=a.rename(columns={'flag':ch+'_source_flag'});parts.append(a[['time',ch,ch+'_source_flag']].drop_duplicates('time',keep=False).set_index('time'))
   d=pd.concat(parts,axis=1,join='outer').sort_index().reset_index();all_=d.copy();meta.update(alignment='Exact timestamps; outer audit grid, complete-pair mask is exact intersection',native_rows_by_channel=counts,native_duplicate_time_rows=dup)
  elif fid=='N005':
   all_=zread(fid,'caf_sensors/Hourly/CAF003.txt',sep='\t');d=all_.copy();d['time']=times(d['Date']+' '+d['Time'])
   z=zipfile.ZipFile(next((RAW/fid).glob('*.zip')));flags={}
   for name in z.namelist():
    if 'QC/' in name and name.endswith('.txt') and any(t in name for t in ['T_30','T_60','T_90']):
     try:
      f=pd.read_csv(z.open(name),sep='\t');flags[name]={'rows':len(f),'columns':list(f.columns),'CAF003_mentions':int(f.astype(str).apply(lambda x:x.str.contains('CAF003',regex=False)).any(axis=1).sum())}
     except Exception as ex:flags[name]={'error':str(ex)}
   meta['source_flags']=flags
  elif fid=='N006':
   all_=pd.read_csv(RAW/fid/'soil_124ba.csv');d=all_.copy();d['time']=times(d['Date_time'])
   w=pd.read_csv(RAW/fid/'weather_data_124b.csv');meta['rejected_weather_rows']=len(w)
  elif fid=='N007':
   all_=pang(fid);d=all_.copy();d['time']=times(d['Date/Time'])
  elif fid=='N008':
   all_=pang(fid);parts=[]
   for site,name in [('IT25_B1','B1_T_raw'),('IT25_B3','B3_T_raw'),('IT25_P2','P2_T_raw')]:
    a=all_[all_['Event']==site].copy();a['time']=times(a['Date/Time (Time UTC)'],utc=True);a=a.rename(columns={'TTT [°C] (raw)':name});a[name+'_source_quality']=a['Quality (Data quality of air temperature)'];parts.append(a[['time',name,name+'_source_quality']].set_index('time'))
   d=pd.concat(parts,axis=1,join='outer').reset_index();meta.update(alignment='Exact UTC intersection of raw B1/B3/P2 temperature; outer audit grid',timezone='UTC stated in header',source_flags=all_.groupby('Event')['Quality (Data quality of air temperature)'].value_counts(dropna=False).to_dict())
   meta['source_flags']={str(k):v for k,v in meta['source_flags'].items()}
  elif fid=='N009':
   all_=zread(fid,'data/sopa.csv');prefix='meshnet.bicentennialpark.SoilMonitor.'
   raw=all_[all_['stream'].str.endswith('.VWC')].copy();raw['time']=times(raw['datetime'],utc=True);raw['id']=raw['stream'].str.extract(r'(SENS\d+)')
   meta['raw_stream_counts']=raw['id'].value_counts().to_dict();meta['raw_duplicate_keys']=int(raw.duplicated(['id','time'],keep=False).sum())
   raw=raw.drop_duplicates(['id','time'],keep=False);y=raw[raw['id']==c['target']][['time','value']].rename(columns={'value':c['target']}).sort_values('time');d=y
   ages={}
   for ch in c['predictors']:
    x=raw[raw['id']==ch][['time','value']].rename(columns={'value':ch,'time':ch+'_time'}).sort_values(ch+'_time')
    d=pd.merge_asof(d,x,left_on='time',right_on=ch+'_time',direction='backward',tolerance=pd.Timedelta(seconds=900));age=(d['time']-d[ch+'_time']).dt.total_seconds();assert not (age<0).any();ages[ch]={'paired':int(age.notna().sum()),'maximum_age_seconds':float(age.max()),'median_age_seconds':float(age.median())}
   meta.update(alignment='Backward-only native readings; tolerance 900s; target timestamps unchanged; no nearest/future matches',alignment_ages=ages,timezone='Native UTC',excluded_streams='All .processed and KNN-Predictions streams; no MI artifacts used')
  elif fid in ['N010','N011']:
   all_=pang(fid);d=all_.copy();d['time']=times(d['Date/Time'],utc=(fid=='N010'));meta['timezone']='UTC per metadata' if fid=='N010' else meta['timezone']
  cols=[c['target']]+c['predictors'];missing=set(cols)-set(d.columns);assert not missing,missing
  meta.update(native_rows=len(all_),native_columns=list(all_.columns),task_rows_before_masks=len(d),invalid_timestamps=int(d['time'].isna().sum()),native_negative_time_steps=int((d['time'].diff().dt.total_seconds()<0).sum()),duplicate_time_rows=int(d['time'].duplicated(keep=False).sum()))
  # Count values before masking; no arbitrary non-numeric coercion is silently accepted.
  a=d[cols].apply(pd.to_numeric,errors='coerce');meta['coercion_failures']={col:int((a[col].isna() & d[col].notna()).sum()) for col in cols}
  meta['original_missing_count']=a.isna().sum().to_dict();meta['sentinel_candidates']={str(v):(a==v).sum().to_dict() for v in [-9999,-999,-99,9999,99999,0]}
  meta['raw_range']={col:{'min':float(a[col].min()),'max':float(a[col].max())} for col in cols}
  if fid=='N006':a=a.mask(a==-9999)
  bounds={}
  for col,unit in zip(cols,[c['target_unit']]+c['predictor_units']):
   if unit=='degC':bounds[col]=(-80,200) if fid in ['N002','N003'] else (-80,80)
   elif unit=='%':bounds[col]=(0,300) if col=='O2 sat [%]' else (0,100)
   elif unit=='m3/m3':bounds[col]=(0,1)
   elif unit=='ADC count':bounds[col]=(0,1023)
   elif unit=='rpm':bounds[col]=(0,20000)
   elif unit=='kg/cm2':bounds[col]=(-1,100)
   elif unit in ['m3/h','mm','mS/cm','FTU','ug/l','ml/l']:bounds[col]=(0,np.inf)
   elif unit=='W/m2':bounds[col]=(-20,2000)
  if fid=='N003':
   for col in cols:
    if 'T_' in col:bounds[col]=(-30,200)
  if fid=='N004':bounds['air-temperature']=(-30,60)
  bad=pd.DataFrame(False,index=a.index,columns=cols)
  for col,(lo,hi) in bounds.items():bad[col]=a[col].notna() & ~a[col].between(lo,hi)
  meta['physical_bounds']={k:[str(v) for v in vals] for k,vals in bounds.items()};meta['invalid_domain_count']=bad.sum().to_dict();a=a.mask(bad).replace([np.inf,-np.inf],np.nan)
  if fid=='N004':
   meta['source_qc_excluded']={col:int(d[col+'_source_flag'].notna().sum()) for col in cols}
   meta['flagged_with_numeric_values']={col:int((d[col+'_source_flag'].notna() & a[col].notna()).sum()) for col in cols}
   for col in cols:a.loc[d[col+'_source_flag'].notna(),col]=np.nan
  if fid=='N008':
   meta['source_qc_excluded']={col:int((d[col+'_source_quality']!='Ok').sum()) for col in cols}
   for col in cols:a.loc[d[col+'_source_quality']!='Ok',col]=np.nan
  meta['clean_missing_count']=a.isna().sum().to_dict();a['time']=d['time'];dup=a['time'].duplicated(keep=False);a.loc[dup,cols]=np.nan;a=a.sort_values('time',kind='stable').reset_index(drop=True)
  dt=a['time'].diff().dt.total_seconds();threshold=c['nominal_seconds']*(2 if fid in ['N001','N009'] else 1.5);base=(dt>threshold)|(dt<=0)|a['time'].isna();pair=a[cols].notna().all(axis=1)&a['time'].notna();start=base|~pair|~pair.shift(fill_value=False);a['session_id']=start.cumsum();a['complete_pair']=pair
  if fid=='N004':
   # Kostakioi has no documented relocation in source; gap/missingness boundaries remain mandatory.
   pass
  meta['complete_paired_rows']=int(pair.sum());meta['first_timestamp']=str(a['time'].min());meta['last_timestamp']=str(a['time'].max());meta['first_valid_target']=str(a.loc[a[c['target']].notna(),'time'].min());meta['first_complete_pair']=str(a.loc[pair,'time'].min());meta['last_complete_pair']=str(a.loc[pair,'time'].max())
  pos=dt[dt>0];meta['interval_distribution_seconds']={str(k):int(v) for k,v in pos.value_counts().head(12).items()};meta['interval_quantiles_seconds']=pos.quantile([0,.25,.5,.75,.95,.99,1]).to_dict();meta['maximum_gap_seconds']=float(pos.max());meta['gaps_gt_1_5_nominal']=int((dt>c['nominal_seconds']*1.5).sum());meta['paired_session_count']=int(a.loc[pair,'session_id'].nunique());meta['longest_complete_session_rows']=int(a.loc[pair].groupby('session_id').size().max()) if pair.any() else 0
  meta['task_clean_range']={col:{'min':float(a[col].min()),'max':float(a[col].max())} for col in cols};meta['ingestion_status']='FULL_SELECTED_RECORD_INGESTED';a.to_pickle(OUT/(fid+'.pkl'))
 except Exception as ex:meta.update(ingestion_status='ERROR',error=repr(ex))
 logs[fid]=meta;print(fid,meta['ingestion_status'],meta.get('native_rows'),meta.get('complete_paired_rows'),meta.get('error',''),flush=True)
(E/'ingestion_profiles.json').write_text(json.dumps(logs,indent=2,ensure_ascii=False,default=lambda x:int(x) if isinstance(x,np.integer) else str(x)),encoding='utf8')
