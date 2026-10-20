"""Frozen fit aggregation and integrity only; deliberately no feature-outcome associations."""
from pathlib import Path
import json,hashlib,csv,platform,sys
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'17_M04A_Outcomes';D=R/'18_M04A_Decision';EX=R/'19_M04A_Execution'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows,columns=None):pd.DataFrame(rows,columns=columns).to_csv(O/name,index=False)
mf=pd.read_csv(O/'M04A_EXECUTION_MANIFEST.csv',keep_default_na=False);spec=json.loads((R/'15_M03_Evidence/task_views_spec.json').read_text(encoding='utf8'));pop=pd.read_csv(R/'13_M03_Design_Freeze/M03_PRIMARY_POPULATION.csv',keep_default_na=False).set_index('family_id');features=pd.read_csv(O/'M04A_FROZEN_META_FEATURES.csv').set_index('family_id');records=[];numqa=[];failures=[];prediction_manifest=[]
for row in mf.to_dict('records'):
 path=O/'fit_records'/f"{row['model_fit_id']}.json"
 if path.exists():
  r=json.loads(path.read_text(encoding='utf8'));a=np.load(R/r['prediction_artifact']);assert sha(R/r['prediction_artifact'])==r['prediction_sha256'];e=a['y_true']-a['y_pred'];mae=float(np.mean(abs(e)));rmse=float(np.sqrt(np.mean(e*e)));sst=np.sum((a['y_true']-a['y_true'].mean())**2);r2=float(1-np.sum(e*e)/sst) if sst>0 else None
  assert np.isfinite(a['y_pred']).all() and np.isfinite([mae,rmse]).all() and np.allclose([mae,rmse],[r['MAE'],r['RMSE']],rtol=1e-12,atol=1e-12)
  assert (r2 is None and r['R2'] is None) or (r2 is not None and np.isclose(r2,r['R2'],rtol=1e-12,atol=1e-12))
  split=np.load(R/r['split_artifact']);assert np.array_equal(split['test'],a['endpoint_index']);assert not np.intersect1d(split['train'],split['test']).size
  assert len(split['train'])==r['train_count'] and len(split['test'])==r['test_count'];shared=len(np.intersect1d(split['train_support'],split['test_support']));assert shared==r['shared_time_row_count']
  if r['arm'] in ['chronological','C0']:assert shared==0
  if r['arm']=='C1':assert shared>0
  assert split['train_support'].min()>r['prefix_end_index'] and split['test_support'].min()>r['prefix_end_index'] and split['train'].max()<r['chronological_boundary']
  if r['model']=='RF':assert r['tree_count']==200 and r['fitting_seed'] in [101,203,307]
  if r['model']=='LSTM':assert r['completed_epochs']==30 and r['optimizer_steps']==30*int(np.ceil(r['train_count']/64)) and r['fitting_seed'] in [101,203,307]
  if r['model']=='Ridge':assert r['fitting_seed']==0
  numqa.append(dict(model_fit_id=r['model_fit_id'],family_id=r['family_id'],fit_status='FIT_SUCCESS',finite_predictions=True,finite_MAE_RMSE=True,metric_recomputation_pass=True,R2_negative=r2 is not None and r2<0,R2_undefined_constant_test=r2 is None,prediction_hash_pass=True,counts_support_seeds_budget_pass=True))
  prediction_manifest.append(dict(model_fit_id=r['model_fit_id'],prediction_artifact=r['prediction_artifact'],sha256=r['prediction_sha256'],rows=len(a['y_pred']),unscored_prediction_sha256=r['prediction_before_scoring_sha256']))
 else:
  f=O/'failures'/f"{row['model_fit_id']}.json";r=dict(row,fit_status=json.loads(f.read_text())['fit_status'] if f.exists() else 'PENDING_OR_SKIPPED_FAMILY_STOP',MAE=None,RMSE=None,R2=None,prediction_artifact='',reuse_status='NOT_FITTED',physical_fit_count=0)
 records.append(r)
for folder,resolved in [(O/'failures',False),(O/'resolved_implementation_failures',True)]:
 for p in folder.glob('*.json') if folder.exists() else []:
  f=json.loads(p.read_text());failures.append(dict(model_fit_id=f['model_fit_id'],family_id=f['family_id'],protocol=f['protocol'],model=f['model'],failure_category=f['fit_status'],error=f['error'],resolved=resolved,resolution='Recovered unchanged existing predictions; no refit' if resolved else 'Author review required',physical_fit_retry_count=0,source_log=str(p.relative_to(R))))
fit=pd.DataFrame(records);assert fit.model_fit_id.is_unique and mf.model_fit_id.is_unique and set(fit.model_fit_id)==set(mf.model_fit_id)
for key,g in fit.groupby(['family_id','protocol','arm','partition_seed','model']):
 assert sorted(g.fitting_seed.tolist())==([0] if key[-1]=='Ridge' else [101,203,307])
fit.to_csv(O/'M04A_FIT_LEVEL_METRICS.csv',index=False);save('M04A_FIT_FAILURE_LOG.csv',failures,['model_fit_id','family_id','protocol','model','failure_category','error','resolved','resolution','physical_fit_retry_count','source_log']);save('M04A_NUMERICAL_QA.csv',numqa);save('M04A_PREDICTION_MANIFEST.csv',prediction_manifest)
# Update only current execution status; immutable manifest structure/IDs preserved.
status=fit.set_index('model_fit_id').fit_status.to_dict();mf['fit_status']=mf.model_fit_id.map(status);mf.to_csv(O/'M04A_EXECUTION_MANIFEST.csv',index=False)
model_tables={};family_tables={};partition_rows=[]
for protocol,arms in [('E',['random','chronological']),('M',['C1','C0'])]:
 modelrows=[];familyrows=[];fids=sorted(mf.loc[mf.protocol==protocol,'family_id'].unique())
 for fid in fids:
  contrasts=[];iqr=float(features.loc[fid,'prefix_IQR']);assert iqr>0
  for model in ['Ridge','RF','LSTM']:
   z=fit[(fit.family_id==fid)&(fit.protocol==protocol)&(fit.model==model)];expected=6 if model=='Ridge' else 18;complete=len(z)==expected and z.fit_status.eq('FIT_SUCCESS').all();value=None;relative=None;signed=None;ma=None;mb=None
   if complete:
    arm=z.groupby(['partition_seed','arm']).MAE.mean().unstack();assert len(arm)==3 and arm.notna().all().all();delta=arm[arms[1]]-arm[arms[0]];signed=float(delta.mean());value=signed/iqr;ma=float(arm[arms[0]].mean());mb=float(arm[arms[1]].mean());relative=signed/ma if ma>1e-6*iqr else None
    for seed,x in delta.items():partition_rows.append(dict(family_id=fid,protocol=protocol,model=model,partition_seed=seed,arm0=arms[0],arm1=arms[1],fitting_seed_mean_MAE_arm0=float(arm.loc[seed,arms[0]]),fitting_seed_mean_MAE_arm1=float(arm.loc[seed,arms[1]]),signed_native_contrast=float(x),prefix_IQR=iqr,normalized_contrast=float(x)/iqr))
    contrasts.append(value)
   modelrows.append(dict(family_id=fid,task_id=spec[fid]['task_id'],model=model,protocol=protocol,arm0=arms[0],arm1=arms[1],mean_MAE_arm0=ma,mean_MAE_arm1=mb,signed_native_contrast=signed,prefix_IQR=iqr,normalized_contrast=value,relative_MAE_contrast=relative,status='COMPLETE' if complete else 'INCOMPLETE',fitting_seeds_per_partition=1 if model=='Ridge' else 3,partitions=3,aggregation_order='mean fit seeds -> signed arm difference -> mean partitions -> divide prefix IQR'))
  full=len(contrasts)==3;familyrows.append(dict(family_id=fid,task_id=spec[fid]['task_id'],**{f'S_{protocol}':float(np.median(np.abs(contrasts))) if full else None},signed_family_contrast=float(np.median(contrasts)) if full else None,status='COMPLETE' if full else 'INCOMPLETE',models_in_aggregation=3 if full else len(contrasts),aggregation='median absolute model-specific normalized contrast; no partial median'))
 model_tables[protocol]=pd.DataFrame(modelrows);family_tables[protocol]=pd.DataFrame(familyrows);save(f'M04A_{protocol}_MODEL_CONTRASTS.csv',modelrows);save(f'M04A_{protocol}_FAMILY_SENSITIVITY.csv',familyrows)
save('M04A_PARTITION_CONTRASTS.csv',partition_rows)
meta=[]
for fid in sorted(features.index):
 p=pop.loc[fid];f=features.loc[fid];repo='UCI' if p.is_uci_source else str(p.canonical_source).split('/')[2] if str(p.canonical_source).startswith('http') else str(p.canonical_source)
 row=dict(family_id=fid,task_id=spec[fid]['task_id'],quality_tier=p.quality,domain_group=p.broad_domain,repository_group=repo,calibration_regime=p.calibration_regime,descriptor_1=f.descriptor_1,descriptor_2=f.descriptor_2,descriptor_3=f.descriptor_3,prefix_IQR=f.prefix_IQR,M_available=fid!='F049',descriptor_source_indices=f.descriptor_source_indices,scientific_design='M03 + M03.1; M04A execution only',split_QA='PASS',task_source=p.source)
 for protocol in ['E','M']:
  vals=model_tables[protocol];fam=family_tables[protocol];selected=fam[fam.family_id==fid];row[f'S_{protocol}']=float(selected.iloc[0][f'S_{protocol}']) if len(selected) and selected.iloc[0].status=='COMPLETE' else None
  for model in ['Ridge','RF','LSTM']:
   v=vals[(vals.family_id==fid)&(vals.model==model)];row[f'{protocol}_{model}']=float(v.iloc[0].normalized_contrast) if len(v) and v.iloc[0].status=='COMPLETE' else None
 row['E_status']='COMPLETE' if row['S_E'] is not None else 'INCOMPLETE';row['M_status']='MISSING_BY_DESIGN' if fid=='F049' else 'COMPLETE' if row['S_M'] is not None else 'INCOMPLETE';meta.append(row)
save('M04A_STAGE1_META_DATASET.csv',meta);mt=pd.DataFrame(meta)
recon=[]
for protocol,planfits,planlogical in [('E',1008,432),('M',966,414)]:
 z=fit[fit.protocol==protocol];successful=int(z.fit_status.eq('FIT_SUCCESS').sum());recon.append(dict(protocol=protocol,planned_model_arm_partition_conditions=planlogical,actual_model_arm_partition_conditions=z[['family_id','model','arm','partition_seed']].drop_duplicates().shape[0],planned_seed_level_evaluations=planfits,actual_successful_seed_level_evaluations=successful,planned_physical_fits=planfits,actual_completed_physical_fits=int(z.physical_fit_count.sum()),model_reuse=0,refits=0,unresolved_fit_failures=sum(v['protocol']==protocol and not v['resolved'] for v in failures),resolved_record_serialization_failures=sum(v['protocol']==protocol and v['resolved'] for v in failures),pending_or_skipped=int(z.fit_status.eq('PENDING_OR_SKIPPED_FAMILY_STOP').sum()),reconciliation='Seed-level evaluations equal physical fits. M03 logical condition excludes fitting-seed replication. Record recovery introduced no additional fit.'))
save('M04A_COMPUTE_RECONCILIATION.csv',recon)
complete=fit.fit_status.eq('FIT_SUCCESS').all() and mt.E_status.eq('COMPLETE').all() and mt[mt.M_available].M_status.eq('COMPLETE').all();core=['descriptor_1','descriptor_2','descriptor_3','prefix_IQR','E_Ridge','E_RF','E_LSTM','S_E'];primaryfinite=bool(np.isfinite(mt[core].to_numpy(float)).all());mfinite=bool(np.isfinite(mt[mt.M_available][['M_Ridge','M_RF','M_LSTM','S_M']].to_numpy(float)).all())
assert len(mt)==24 and len(family_tables['M'])==23 and len(fit)==1974 and mt.family_id.is_unique
if complete:assert primaryfinite and mfinite
for row in pd.read_csv(EX/'frozen_input_hashes.csv').to_dict('records'):assert sha(R/row['path'])==row['sha256']
gate='M04A COMPLETE — FROZEN STAGE-1 META-DATASET READY FOR PREDICTION ANALYSIS' if complete and primaryfinite and mfinite else 'HOLD — PRIMARY OUTCOME POPULATION INCOMPLETE'
summary=dict(complete=bool(complete),E_families_complete=int(mt.E_status.eq('COMPLETE').sum()),M_families_complete=int(mt.M_status.eq('COMPLETE').sum()),fit_success=int(fit.fit_status.eq('FIT_SUCCESS').sum()),primary_values_finite=primaryfinite,M_available_values_finite=mfinite,frozen_inputs_unchanged=True,three_descriptors_available=bool(np.isfinite(mt[['descriptor_1','descriptor_2','descriptor_3']]).all().all()),resolved_logging_errors=sum(v['resolved'] for v in failures),unresolved_failures=sum(not v['resolved'] for v in failures),meta_model_run=False,gate=gate)
(EX/'final_QA_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
ans=[f"E completion: {summary['E_families_complete']}/24.",f"M completion: {summary['M_families_complete']}/23.",'All frozen split minima preserved; count-for-count comparison with M03 passed.','All prefix rules preserved; indices/IQR/descriptors matched M03 feasibility evidence.','W=4, stride one and source sessions preserved for all fit inputs.','Fixed model budgets preserved (200 RF trees; LSTM 30 epochs); no tuning.','Partition 11/23/37; RF/LSTM fitting 101/203/307; Ridge 0 preserved.',f"Unresolved fit failures: {summary['unresolved_failures']}; resolved metadata serialization incidents: {summary['resolved_logging_errors']}. See failure categories, not model quality.",'No family was dropped; incomplete outcomes, if any, remain explicit.','No family substitutions or additions.',f"E logical seed-level evaluations: {recon[0]['actual_successful_seed_level_evaluations']} (432 model/arm/partition configurations).",f"E completed physical fits: {recon[0]['actual_completed_physical_fits']}.",f"M logical seed-level evaluations: {recon[1]['actual_successful_seed_level_evaluations']} (414 model/arm/partition configurations).",f"M completed physical fits: {recon[1]['actual_completed_physical_fits']}.",f"Families assigned S_E: {summary['E_families_complete']}/24; no partial-model median.",f"Families assigned S_M: {summary['M_families_complete']}/23.",'All three frozen descriptors available for 24 E families.','No new descriptor applicability exception; original numeric-predictor masks retained.',f"Primary descriptor/E numeric values all finite: {primaryfinite}; M finite where available: {mfinite}. F049 M is missing by design and never imputed.",'No positive-prefix-IQR normalization failure.','No accidental endpoint/prefix/required-support leakage found by implementation QA; original source-processing caveats remain.','No scientific post-freeze changes. Implementation-only fixes: source-pickle runtime compatibility and NaN blank-metadata serialization; immutable predictions recovered without retraining.','Canonical Stage-1 meta-dataset has exactly 24 rows.',f"Ready for M04B data input: {'YES, pending separate author approval; not run' if complete else 'NO; incomplete outcomes require review'}.",'Strongest execution-stage risk: original prefix scales can be small and native physical spans differ; correct finite outcomes do not remove that interpretation constraint. Record serialization failure demonstrates why immutable predictions and metric recomputation are required.']
report='# M04A outcome generation report\n\nThis is base-outcome and integrity reporting only. No predictive utility, feature–outcome association, model ranking or recommendation gate was evaluated.\n\n'+'\n'.join(f'{i}. {x}' for i,x in enumerate(ans,1))+'\n\nEngineering: independent LSTM parameter blocks are evaluated together on the GPU to reduce launch overhead. Each model has separate parameters, per-fit mean loss, Adam state, gradient-norm clipping, fitting seed and 30-epoch sample order. Synthetic comparison against independent torch.nn.LSTM/Adam passed before benchmark training. This is computational batching, not shared training or model reuse.\n\nThe logging repair preserved 25 existing prediction hashes and made no additional physical fits. Original failure records are retained. Poor MAE, negative R² and counter-directional contrasts are retained without exclusion. Test labels are in separate scoring files opened only after native predictions are persisted. Frozen design/task hashes verified again at finalization.\n\nSTOP after M04A. Do not run M04B or future gate audits automatically.\n\n### '+gate+'\n'
(D/'M04A_OUTCOME_GENERATION_REPORT.md').write_text(report,encoding='utf8')
(D/'M04A_STAGE1_DATASET_READINESS.md').write_text('# Stage-1 meta-dataset readiness\n\n'+gate+'\n\n'+json.dumps(summary,indent=2,ensure_ascii=False)+'\n\nOne row per authorized E family; F049 has missing-by-design M. Exactly three primary descriptors. Domain/repository/quality columns are metadata, not additional primary features. Do not select predictors from this table or fit the meta-model until author approval for M04B.\n',encoding='utf8')
(D/'M04A_STAGE2_3_GATE_STATUS.md').write_text('# Stage-2 / Stage-3 gate status\n\n- Base-model outcomes now exist.\n- Formal ranking-gate evaluation has NOT yet been performed.\n- Formal recommendation-gate evaluation has NOT yet been performed.\n- A separate author-approved gate audit is required.\n',encoding='utf8')
(O/'M04A_SOURCE_AND_PROVENANCE_LOG.md').write_text('''# M04A source and provenance log

Authority: the supplied M04A taskbook; M03 scientific definitions plus M03.1 sample-floor amendment. Original M03 files are unchanged. No M04B or Stage-2/3 operation is authorized in this campaign.

Source registries and all selected task views are hashed in ../19_M04A_Execution/frozen_input_hashes.csv. All split arrays and timestamps are saved under splits/. Prefix source indices and applicability masks are saved under prefix/ and M04A_FROZEN_META_FEATURES.csv. No model outcomes enter descriptors. Preparation uses the original bundled runtime because older pandas could not deserialize its microsecond timestamp pickle; the source data and chronology were not changed.

Fits use the existing iot_env runtime recorded in M04A_RUNTIME_ENVIRONMENT.txt. CPU Ridge/RF and GPU independent LSTMs use the frozen configurations. Batched independent LSTM algebra, optimizer and per-fit clipping were checked against standard torch.nn.LSTM/Adam on synthetic data; see synthetic_lstm_equivalence.json. Training-only means/SDs use unique raw support rows, not duplicated window cells. Train-only categorical levels retain unknown-as-zero behavior.

Twenty-five initial fits completed and saved predictions but failed JSON metadata serialization because an inapplicable blank E time-stratum field was parsed as NaN. The logging repair uses keep_default_na=False. Those existing prediction hashes were unchanged during recovery; no model was refit or selected on performance. Original failures and recovery records are retained. This was an implementation-only change after initial outcomes, not a scientific redesign. PRE_OUTCOME_CODE_HASHES.json and final source hashes distinguish versions.

Canonical fit records, native predictions, unscored predictions, split IDs, preprocessing records and LSTM states are retained. M04A_PREDICTION_MANIFEST.csv binds all final prediction artifacts. Predictions were saved before opening separate scoring labels. CSV R² blanks indicate constant-test-target undefined R², not a clipped negative score. E and M signed differences use the fixed order, followed by partition means, prefix-IQR normalization and median absolute model contrast.

Logical-count terminology: M03 counted model/arm/partition configurations (432 E, 414 M). Expanding stochastic fitting seeds gives 1008 E and 966 M evaluations/physical fits. Deterministic Ridge is fitted once, not triplicated. No cross-arm/model reuse and no extra retry fit occurred. The canonical compute table reconciles both grains.

No feature–outcome correlations, meta-regression, LOFO predictions, bootstrap utility test, winner labels, ranking-gate assessment or recommendation analysis is part of this implementation.
''',encoding='utf8')
files=list(O.glob('M04A_*'))+list(D.glob('*.md'))+list(EX.glob('*.py'))+list(EX.glob('*.json'))+list(EX.glob('*.csv'))
hashes=['SHA256 manifest; paths relative to project root. Self excluded. Prediction artifacts bound individually by M04A_PREDICTION_MANIFEST.csv.']
hashes += [sha(p)+'  '+str(p.relative_to(R)) for p in sorted(files) if p.is_file() and p.name!='M04A_RESULT_HASH_MANIFEST.txt']
(O/'M04A_RESULT_HASH_MANIFEST.txt').write_text('\n'.join(hashes)+'\n',encoding='utf8')
print(json.dumps(summary,indent=2,ensure_ascii=False))
