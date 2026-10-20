import sys
sys.argv=['harden_new.py','NO_AUTORUN']
from harden import *
def waterplant():
 z=zipfile.ZipFile(P/'F047_raw.source');d=pd.read_csv(z.open('water-treatment.data'),header=None,na_values='?');d.columns=['date']+['v'+str(i) for i in range(1,39)];check('F047',d,pd.to_datetime(d.date.str.removeprefix('D-'),format='%d/%m/%y'),'v3',['v1','v2','v6','v9'],'08_M02_5_Evidence/F047_raw.source',notes='Influent pH target; inflow,zinc,suspended solids,conductivity inputs. Exclude all downstream and removal-efficiency channels. Input units not supplied in native names file; retain native units. Calendar days only, no intraday clock invented.')
def usgs():
 raw=json.loads((P/'F048_usgs.source').read_text());frames=[];log=[]
 for series in raw['value']['timeSeries']:
  code=series['variable']['variableCode'][0]['value'];groups=[g for g in series['values'] if g['value']];assert len(groups)==1
  d=pd.DataFrame(groups[0]['value']);d['value']=pd.to_numeric(d.value);d.loc[d.value==float(series['variable']['noDataValue']),'value']=np.nan
  stamp=pd.to_datetime(d.dateTime,utc=True)
  log.append({'code':code,'unit':series['variable']['unit'],'method':groups[0]['method'],'rows':len(d),'duplicate_timestamps':int(stamp.duplicated().sum()),'backwards':int((stamp.diff().dt.total_seconds()<0).sum()),'qualifiers':d.qualifiers.astype(str).value_counts().to_dict()})
  # Approved observed values only; estimated qualifiers excluded.
  ok=d.qualifiers.map(lambda q:'A' in q and not any(x in q for x in ['e','P']))
  d.loc[~ok,'value']=np.nan;frames.append(d[['dateTime','value']].rename(columns={'value':code}))
 d=frames[0]
 for f in frames[1:]:d=d.merge(f,on='dateTime',how='outer',validate='one_to_one')
 d=d.assign(_sort=pd.to_datetime(d.dateTime,utc=True)).sort_values('_sort').drop(columns='_sort').reset_index(drop=True)
 check('F048',d,pd.to_datetime(d.dateTime,utc=True),'00400',['00010','00095','00300'],'08_M02_5_Evidence/F048_usgs.source',notes='Potomac01646500 multiparameter sonde,2023; approved A values only; observed pH target, measuredT/specific conductivity/DO inputs. Do not confuse inactive empty method groups with missing entire series.')
 (P/'usgs_channels.json').write_text(json.dumps(log,indent=2))
def naiades():
 d=pd.read_csv(P/'F058_raw.source',comment='#',low_memory=False);d=d[(d._time!='_time')&(d.devaddr=='*46a1821f02')];assert d.duplicated(['_time','_field']).sum()==0
 d=d.pivot(index='_time',columns='_field',values='_value').reset_index();d.iloc[:,1:]=d.iloc[:,1:].apply(pd.to_numeric);check('F058',d,pd.to_datetime(d._time,utc=True),'water_SOIL',['temp_SOIL','conduct_SOIL'],'08_M02_5_Evidence/F058_raw.source',notes='First listed stable sensor ID, no performance selection; flowerbox/bed field deployment. Export filename mean20min versus Flux default last; no future fill performed, interpret completed intervals, retain aggregation ambiguity as limitation.')
def horti():
 d=pd.read_csv(P/'F059_raw.csv',encoding='gb18030');check('F059',d,pd.to_datetime(d['时间']),'土壤温度',['空气温度','相对湿度'],'08_M02_5_Evidence/F059_raw.csv; horti_selected.json',notes='First raw sensor/treatment1 file: actualMay1-Jul1 2023 despite May folder. Exclude interpolated processed products. SoilT from airT and RH; allunits degC/%. Controlled cultivation, not independent farms.')
def skab():
 d=pd.read_csv(P/'F053_raw.source',sep=';');check('F053',d,pd.to_datetime(d.datetime),'Temperature',['Thermocouple','Current','Pressure','Voltage'],'08_M02_5_Evidence/F053_raw.source',notes='Only published anomaly-free reference run; seconds-scale laboratory circulation loop; body temperature versus fluid temperature. Short session robustness, not field evidence.')
def thames():
 z=zipfile.ZipFile(P/'F049_complete.zip');d=pd.read_csv(z.open('data/thamesinitiativewaterquality_2009_2023.csv'),encoding='latin1',na_values=['-',' ']);d.columns=d.columns.str.strip();d=d[d.Site_name.str.strip()=='Thames at Wallingford'].copy();cols=['Field_pH','Water_Temperature (oC)','Conductivity_(µS/cm)'];d[cols]=d[cols].apply(pd.to_numeric,errors='coerce');t=pd.to_datetime(d.Date,dayfirst=True)
 start=t[d.Field_pH.notna()].min();d=d[t>=start].copy();t=pd.to_datetime(d.Date,dayfirst=True);check('F049',d,t,'Field_pH',['Water_Temperature (oC)','Conductivity_(µS/cm)'],'08_M02_5_Evidence/F049_complete.zip',notes='Wallingford field measurements only; drop leading era before first observed Field_pH, then retain later gaps. Daily sample-date basis with weekly visits; no fabricated time-of-day. Exclude Lab_pH and all delayed laboratory chemistry. No between-visit interpolation.')
for fid,fn in [('F047',waterplant),('F048',usgs),('F049',thames),('F053',skab),('F058',naiades),('F059',horti)]:
 try:fn()
 except Exception as e:RESULT[fid]={'family_id':fid,'status':'ERROR','error':str(e),'trace':traceback.format_exc()};(P/'hardening_checks.json').write_text(json.dumps(RESULT,indent=2));print(fid,e)
