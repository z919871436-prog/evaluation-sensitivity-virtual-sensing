"""Deterministic ingestion and leakage integrity checks. No predictive models/outcomes."""
from pathlib import Path
import pandas as pd,numpy as np,json,zipfile,io,re,gzip,traceback,sys
P=Path(__file__).resolve().parent;R=P.parent;A=R/'03_Evidence';B=R/'06_M02_Evidence'
RESULT=json.loads((P/'hardening_checks.json').read_text()) if (P/'hardening_checks.json').exists() else {}
def check(fid,d,t,target,preds,source,sessions=None,notes=''):
 d=d.reset_index(drop=True);t=pd.Series(t).reset_index(drop=True)
 orig=t.diff().dt.total_seconds();order=np.argsort(t.to_numpy(),kind='stable');d=d.iloc[order].reset_index(drop=True);t=t.iloc[order].reset_index(drop=True)
 cols=[target]+preds;values=d[cols].apply(pd.to_numeric,errors='coerce');missing={c:int(d[c].isna().sum()) for c in cols}
 dif=t.diff().dt.total_seconds();positive=dif[dif>0];nom=float(positive.mode().iloc[0]) if len(positive) else None
 diagnostics=[]
 for c in preds:
  y=values[target].to_numpy(float);x=values[c].to_numpy(float);mask=np.isfinite(x)&np.isfinite(y);xx=x[mask];yy=y[mask]
  z={'predictor':c,'paired_numeric':int(mask.sum()),'exact_equal':False,'near_affine':False,'obvious_transform':[],'shift_equal':[]}
  if len(xx)>20 and np.ptp(xx)>0 and np.ptp(yy)>0:
   z['exact_equal']=bool(np.array_equal(xx,yy));corr=float(np.corrcoef(xx,yy)[0,1]);z['near_affine']=abs(corr)>0.999999;z['near_affine_correlation']=corr if z['near_affine'] else None
   for name,trans in [('square',yy**2),('absolute',np.abs(yy)),('reciprocal',np.divide(1.,yy,out=np.full_like(yy,np.nan),where=yy!=0))]:
    good=np.isfinite(trans)
    if good.sum()>20 and np.allclose(xx[good],trans[good],rtol=1e-9,atol=1e-10):z['obvious_transform'].append(name)
   for lag in [-10,-2,-1,1,2,10]:
    sh=pd.Series(y).shift(lag).to_numpy();ok=np.isfinite(x)&np.isfinite(sh)
    # Exclude tested pairs crossing time gaps; bounded equality screen, not an exhaustive lag search.
    contiguous=dif.fillna(nom).le((nom or 0)*1.5).rolling(abs(lag)+1,min_periods=1).min().astype(bool).to_numpy()
    ok &= contiguous
    if ok.sum()>20 and np.array_equal(x[ok],sh[ok]):z['shift_equal'].append(lag)
  elif not pd.api.types.is_numeric_dtype(d[c]):z['non_numeric']='Categorical channel; no numeric transform test'
  diagnostics.append(z)
 complete=d[cols].notna().all(axis=1);n=len(d);k=max(1,n//5);prefix=t.iloc[:k];gaps=int((dif>(nom or 0)*1.5).sum())
 out=dict(family_id=fid,status='FULL_SELECTED_RECORD_INSPECTED',source=source,rows=n,target=target,predictors=preds,first=str(t.min()),last=str(t.max()),unparsed=int(t.isna().sum()),original_backwards=int((orig<0).sum()),duplicates=int(t.duplicated().sum()),nominal_seconds=nom,max_gap_seconds=float(positive.max()) if len(positive) else None,gaps_above_1_5_nominal=gaps,missing=missing,complete_rows=int(complete.sum()),prefix_probe_rule='First20% of ordered rows, diagnostic coverage probe only; NOT frozen analysis prefix',prefix_rows=k,prefix_complete_rows=int(complete.iloc[:k].sum()),prefix_span_seconds=float((prefix.max()-prefix.min()).total_seconds()),leakage=diagnostics,notes=notes)
 out['prefix_nonconstant_numeric']={c:bool(values[c].iloc[:k].dropna().nunique()>1) for c in cols}
 RESULT[fid]=out;(P/'hardening_checks.json').write_text(json.dumps(RESULT,indent=2));print(fid,n,int(complete.sum()),gaps,flush=True)
def run(fid,fn):
 if len(sys.argv)>1 and fid not in sys.argv[1:]:return
 try:fn()
 except Exception as e:RESULT[fid]={'family_id':fid,'status':'ERROR','error':str(e),'trace':traceback.format_exc()};print(fid,'ERROR',str(e),flush=True);(P/'hardening_checks.json').write_text(json.dumps(RESULT,indent=2))
def small(i,fid,target,preds):
 d=pd.read_csv(A/f'uci_{i}_sample.csv')
 if i==374:t=pd.to_datetime(d.date,format='%Y-%m-%d%H:%M:%S')
 if i==357:
  d=d[d.date!='Temperature'].reset_index(drop=True);t=pd.to_datetime(d.date);d[preds+[target]]=d[preds+[target]].apply(pd.to_numeric)
 if i==381:t=pd.to_datetime(d[['year','month','day','hour']])
 if i==849:t=pd.to_datetime(d.DateTime)
 if i==864:t=pd.to_datetime(d.Date+' '+d.Time)
 check(fid,d,t,target,preds,f'03_Evidence/uci_{i}_sample.csv')
for args in [(374,'F001','Appliances',['T1','RH_1','T2','RH_2','T3','RH_3']),(357,'F002','CO2',['Temperature','Humidity','Light']),(381,'F006','pm2.5',['DEWP','TEMP','PRES','cbwd']),(849,'F007','Zone 1 Power Consumption',['Temperature','Humidity','Wind Speed','general diffuse flows','diffuse flows']),(864,'F004','S5_CO2',['S1_Temp','S1_Light','S1_Sound','S6_PIR'])]:run(args[1],lambda args=args:small(*args))
def sml():
 z=zipfile.ZipFile(A/'sml_zip.source');frames=[]
 for n in z.namelist():
  raw=z.read(n).decode();cols=[x.split(':',1)[1] for x in raw.splitlines()[0].split() if ':' in x];d=pd.read_csv(io.StringIO(raw),sep=r'\s+',comment='#',header=None,names=cols);frames.append(d)
 d=pd.concat(frames,ignore_index=True);check('F003',d,pd.to_datetime(d.Date+' '+d.Time,dayfirst=True),'Temperature_Comedor_Sensor',['Humedad_Comedor_Sensor','Lighting_Comedor_Sensor','CO2_Comedor_Sensor','Temperature_Exterior_Sensor'],'03_Evidence/sml_zip.source',notes='Two source runs; preserve session break and completed-bin interpretation')
run('F003',sml)
def jena():
 z=zipfile.ZipFile(A/'jena_2023a.zip');d=pd.read_csv(z.open(z.namelist()[0]),encoding='latin1');check('F019',d,pd.to_datetime(d['Date Time'],dayfirst=True),'T (degC)',['p (mbar)','wv (m/s)','wd (deg)','SWDR (W/m²)','rain (mm)'],'03_Evidence/jena_2023a.zip')
run('F019',jena)
def metro():
 z=zipfile.ZipFile(B/'metro_full.raw');d=pd.read_csv(z.open('MetroPT3(AirCompressor).csv'));check('F010',d,pd.to_datetime(d.timestamp),'Oil_temperature',['TP2','TP3','Motor_current','Reservoirs'],'06_M02_Evidence/metro_full.raw')
run('F010',metro)
def motor():
 z=zipfile.ZipFile(B/'motor_zip.raw');d=pd.read_csv(z.open('measures_v2.csv'));d=d[d.profile_id==20].reset_index(drop=True);check('F030',d,pd.to_datetime(np.arange(len(d))*.5,unit='s',origin='1970-01-01'),'pm',['ambient','coolant','motor_speed','i_d','i_q','u_d','u_q'],'06_M02_Evidence/motor_zip.raw',notes='Time origin is a computational placeholder for relative elapsed seconds, NOT a calendar date. Only profile20.')
run('F030',motor)
def kelmarsh():
 z=zipfile.ZipFile(B/'kelmarsh_2016.raw');n=z.namelist()[0];head=z.read(n)[:12000].decode('utf-8-sig');skip=next(i for i,x in enumerate(head.splitlines()) if 'Date and time' in x);d=pd.read_csv(z.open(n),skiprows=skip);d.columns=[c.strip('# ') for c in d];check('F031',d,pd.to_datetime(d.iloc[:,0]),'Power (kW)',['Wind speed (m/s)'],'06_M02_Evidence/kelmarsh_2016.raw',notes='Native NaN missing/error masks;10-minute bins; UTC. M02 wind-direction predictor removed because first20% had zero complete rows; no model outcomes used.')
run('F031',kelmarsh)
def smear():
 d=pd.read_csv(B/'smear_record.source');t=pd.to_datetime(d.iloc[:,:6].set_axis(['year','month','day','hour','minute','second'],axis=1));check('F037',d,t,'KUM_META.t',['KUM_META.rh','KUM_META.p','KUM_META.ws'],'06_M02_Evidence/smear_record.source')
run('F037',smear)
def cosmos():
 f=B/'cosmos_COSMOS_UK_ALIC1_30M_202301010000_202401010000.csv';names=['time']+f.read_text().splitlines()[5].split(',')[1:];d=pd.read_csv(f,skiprows=8,header=None,names=names);d=d[pd.to_datetime(d.time,utc=True)<pd.Timestamp('2024-01-01',tz='UTC')].copy()
 for c in ['tdt1_vwc','ta','pa','swin','rh']:d.loc[d[c+'_flag'].notna(),c]=np.nan
 check('F040',d,pd.to_datetime(d.time,utc=True),'tdt1_vwc',['ta','pa','swin','rh'],str(f.relative_to(R)),notes='All flagged values excluded, including source interpolation; calendar2023 only')
run('F040',cosmos)
def noaa():
 d=pd.read_csv(B/'noaa_station.source',sep=r'\s+',header=None);sel=pd.DataFrame({'soil':d[28],'temp':d[9],'solar':d[13],'RH':d[26]});sel=sel.mask(sel<=-99);t=pd.to_datetime(d[1].astype(str)+d[2].astype(str).str.zfill(4),format='%Y%m%d%H%M');check('F021',sel,t,'soil',['temp','solar','RH'],'06_M02_Evidence/noaa_station.source',notes='UTC hour-end; source sentinels <=-99 masked; QC availability source-documented')
run('F021',noaa)
def ideal():
 frames=[]
 for file,col in [('ideal_rooms.member','temperature'),('ideal_humidity.member','humidity')]:
  d=pd.read_csv(B/file,compression='gzip',names=['time',col]);d[col]=d[col]/10;frames.append(d)
 d=frames[0].merge(frames[1],on='time',how='inner',validate='one_to_one');check('F023',d,pd.to_datetime(d.time),'temperature',['humidity'],'06_M02_Evidence/ideal_rooms.member + ideal_humidity.member',notes='Exact timestamp intersection only; each full stream inspected in M02; no fill')
run('F023',ideal)
def eawag():
 frames=[]
 for file in ['flume_turbimax_turbidity.csv','flume_scan_temperature.csv','hall_cs2_flow.csv']:
  d=pd.read_csv(B/file);frames.append(d.loc[d.valid_data==1,['timestamp_iso',d.columns[2]]])
 d=frames[0].merge(frames[1],on='timestamp_iso',validate='one_to_one').merge(frames[2],on='timestamp_iso',validate='one_to_one');check('F024',d,pd.to_datetime(d.timestamp_iso),d.columns[1],list(d.columns[2:]),'06_M02_Evidence/three extracted Eawag sensor CSVs',notes='Joint source-valid timestamps only; masks excluded from predictors')
run('F024',eawag)
def household():
 d=pd.read_csv(P/'household.csv',na_values=['?'],low_memory=False);print('household cols',list(d),flush=True);t=pd.to_datetime(d.Date+' '+d.Time,dayfirst=True);check('F008',d,t,'Sub_metering_1',['Global_active_power','Global_reactive_power','Voltage'],'08_M02_5_Evidence/household.csv',notes='Submeter/whole-house part-whole relation is physical, not identical channel; source missing ?')
if (P/'household.csv').exists():run('F008',household)
def ampds():
 frames=[]
 for meter in ['CDE','WHE']:
  d=pd.read_csv(P/f'ampds_{meter}.tab',sep='\t');print(meter,list(d),flush=True);d=d.rename(columns={'W':meter});frames.append(d[[d.columns[0],meter]].rename(columns={d.columns[0]:'time'}))
 d=frames[0].merge(frames[1],on='time',validate='one_to_one');check('F015',d,pd.to_datetime(d.time,unit='s',utc=True),'CDE',['WHE'],'08_M02_5_Evidence/ampds_CDE.tab + ampds_WHE.tab',notes='Whole-house/component part-whole relation; exact timestamp join')
if (P/'ampds_CDE.tab').exists() and (P/'ampds_WHE.tab').exists():run('F015',ampds)
def ukdale():
 fs=[]
 for n,c in [(12,'fridge_W'),(1,'mains_VA')]:fs.append(pd.read_csv(P/f'ukdale_channel_{n}.dat',sep=r'\s+',names=['time',c]))
 # Exact simultaneous observations avoid a tuned as-of tolerance.
 d=fs[0].merge(fs[1],on='time',validate='one_to_one');check('F017',d,pd.to_datetime(d.time,unit='s',utc=True),'fridge_W',['mains_VA'],'08_M02_5_Evidence/ukdale_channel_12.dat + ukdale_channel_1.dat',notes='Exact timestamp intersection; no interpolation; activeW versus apparentVA')
if (P/'ukdale_channel_12.dat').exists() and (P/'ukdale_channel_1.dat').exists():run('F017',ukdale)
def gas():
 outer=zipfile.ZipFile(P/'gas487.zip');z=zipfile.ZipFile(io.BytesIO(outer.read('gas-sensor-array-temperature-modulation.zip')));frames=[];times=[];log=[]
 for name in sorted(x for x in z.namelist() if x.endswith('.csv')):
  d=pd.read_csv(z.open(name));t=pd.Timestamp.strptime(name[:-4],'%Y%m%d_%H%M%S') if False else pd.to_datetime(name[:-4],format='%Y%m%d_%H%M%S');ts=t+pd.to_timedelta(d['Time (s)'],unit='s');log.append(dict(file=name,rows=len(d),start=str(ts.min()),end=str(ts.max()),backwards=int((ts.diff().dt.total_seconds()<0).sum())));frames.append(d);times.append(ts)
 d=pd.concat(frames,ignore_index=True);ts=pd.concat(times,ignore_index=True);check('F013',d,ts,'CO (ppm)',[f'R{i} (MOhm)' for i in range(1,15)],'08_M02_5_Evidence/gas487.zip',notes='13 separately dated runs; source controlled mixture labels; preserve session boundaries; no calendar fabrication');(P/'gas_sessions.json').write_text(json.dumps(log,indent=2))
if (P/'gas487.zip').exists():run('F013',gas)
