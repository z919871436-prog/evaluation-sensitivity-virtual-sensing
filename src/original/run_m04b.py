"""Frozen M04B. No base-model imports, outcomes regenerated, or model selection."""
from pathlib import Path
import hashlib, json, platform, sys, re, warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata
import sklearn
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '19_M04B_Prediction'
DEC = ROOT / '20_M04B_Decision'
EV = ROOT / '21_M04B_Evidence'
for p in (OUT, DEC, EV): p.mkdir(exist_ok=True)
EXPECTED = 'F001 F002 F003 F006 F007 F010 F019 F021 F023 F024 F025 F031 F037 F040 F049 F058 F059 N001 N003 N004 N005 N006 N007 N008'.split()
FEATURES = ['descriptor_1', 'descriptor_2', 'descriptor_3']
SEED, DRAWS = 20261006, 10000
START = datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def save(rows, name, directory=OUT):
    frame = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(directory/name,index=False,float_format='%.17g')
def read(rel): return pd.read_csv(ROOT/rel, float_precision='round_trip')
def truth(s): return s.astype(str).str.lower().eq('true')

def preflight():
    records=[]
    manifest=ROOT/'17_M04A_Outcomes/M04A_RESULT_HASH_MANIFEST.txt'
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        match=re.match(r'^([0-9a-f]{64})  (.+)$',line)
        if match:
            expected,rel=match.groups(); p=ROOT/rel
            actual=sha(p) if p.exists() else 'MISSING'
            records.append(dict(path=rel,expected_sha256=expected,actual_sha256=actual,match=actual==expected,authority='M04A result manifest'))
    assert len(records)>9000, 'Unexpected manifest format/count'
    assert all(r['match'] for r in records), 'M04A HASH FAILURE'
    for r in read('19_M04A_Execution/frozen_input_hashes.csv').to_dict('records'):
        p=ROOT/r['path']; actual=sha(p) if p.exists() else 'MISSING'
        records.append(dict(path=r['path'],expected_sha256=r['sha256'],actual_sha256=actual,match=actual==r['sha256'],authority='M04A frozen inputs'))
    save(records,'M04B_INPUT_HASH_VERIFICATION.csv',EV)
    assert all(r['match'] for r in records), 'FROZEN INPUT HASH FAILURE'
    data=read('17_M04A_Outcomes/M04A_STAGE1_META_DATASET.csv').sort_values('family_id').reset_index(drop=True)
    assert data.family_id.tolist()==EXPECTED and data.family_id.is_unique
    assert np.isfinite(data[FEATURES+['S_E']].to_numpy()).all()
    feats=read('17_M04A_Outcomes/M04A_FROZEN_META_FEATURES.csv').set_index('family_id').loc[EXPECTED]
    outcomes=read('17_M04A_Outcomes/M04A_E_FAMILY_SENSITIVITY.csv').set_index('family_id').loc[EXPECTED]
    
    # default parser before writing the canonical table. Reproduce that lineage
    # exactly for QA, while fitting only the saved canonical values.
    original_parser_features=pd.read_csv(ROOT/'17_M04A_Outcomes/M04A_FROZEN_META_FEATURES.csv').set_index('family_id').loc[EXPECTED]
    assert np.array_equal(data[FEATURES].to_numpy(),original_parser_features[FEATURES].to_numpy())
    save([dict(family_id=f,descriptor=col,canonical_value=data.loc[i,col],standalone_roundtrip_value=feats.loc[f,col],difference=data.loc[i,col]-feats.loc[f,col],matches_M04A_default_parser=True) for i,f in enumerate(EXPECTED) for col in FEATURES], 'M04B_DESCRIPTOR_SERIALIZATION_AUDIT.csv',EV)
    assert np.array_equal(data.S_E.to_numpy(),outcomes.S_E.to_numpy())
    assert (data.S_E>=0).all()
    info=dict(timestamp=START,hash_checks=len(records),all_hashes_match=True,primary_n=len(data),ids=EXPECTED,predictor_whitelist=FEATURES,target='saved S_E',descriptor_source_match=True,target_source_match=True,script_sha256=sha(Path(__file__)),implementation_lock_sha256=sha(EV/'IMPLEMENTATION_LOCK.md'))
    (EV/'PREFIT_INTEGRITY.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info),flush=True)
    return data, records

def rho(a,b,axis=-1):
    ar=rankdata(a,axis=axis); br=rankdata(b,axis=axis)
    ar=ar-ar.mean(axis=axis,keepdims=True); br=br-br.mean(axis=axis,keepdims=True)
    den=np.sqrt((ar*ar).sum(axis=axis)*(br*br).sum(axis=axis))
    with np.errstate(divide='ignore',invalid='ignore'): return (ar*br).sum(axis=axis)/den
def interval(x):
    x=np.asarray(x); x=x[np.isfinite(x)]
    return (*np.quantile(x,[.025,.975],method='linear'),len(x)) if len(x) else (np.nan,np.nan,0)

SCALING=[]; COEFS=[]; ALLPREDS=[]; CHECKS=[]
def predict(data,analysis,mode='LOFO'):
    n=len(data); x=data[FEATURES].to_numpy(); y=data.S_E.to_numpy()
    groups=data.family_id.to_numpy() if mode=='LOFO' else data.domain_group.to_numpy()
    rows=[]
    for held in sorted(set(groups)):
        test=np.flatnonzero(groups==held); train=np.flatnonzero(groups!=held)
        assert len(train)>=3 and not set(train)&set(test)
        mean=x[train].mean(axis=0); scale=x[train].std(axis=0,ddof=0); constant=scale==0
        safe=np.where(constant,1,scale)
        tr=(x[train]-mean)/safe; te=(x[test]-mean)/safe
        tr[:,constant]=0; te[:,constant]=0
        preds={'B0':np.repeat(y[train].mean(),len(test))}; raw={}
        for model,cols in [('B1',[0]),('B2',[0,1,2])]:
            fit=Ridge(alpha=len(train),fit_intercept=True,solver='svd').fit(tr[:,cols],y[train])
            raw[model]=fit.predict(te[:,cols]); preds[model]=np.maximum(0,raw[model])
            # Independent normal-equation verification, not a second statistical analysis.
            centered=tr[:,cols]-tr[:,cols].mean(axis=0)
            beta=np.linalg.solve(centered.T@centered+len(train)*np.eye(len(cols)),centered.T@(y[train]-y[train].mean()))
            intercept=y[train].mean()-tr[:,cols].mean(axis=0)@beta
            assert np.allclose(raw[model],te[:,cols]@beta+intercept,rtol=1e-12,atol=1e-12)
            CHECKS.append(dict(analysis=analysis,fold=str(held),model=model,normal_equation_max_error=float(np.max(np.abs(raw[model]-(te[:,cols]@beta+intercept)))),train_n=len(train),test_n=len(test)))
            for j,b in zip(cols,fit.coef_):
                COEFS.append(dict(analysis=analysis,fold=str(held),model=model,descriptor=FEATURES[j],coefficient=float(b),intercept=float(fit.intercept_),alpha=len(train),train_n=len(train)))
        for k,i in enumerate(test):
            src=data.iloc[i]
            rec=dict(analysis=analysis,family_id=src.family_id,domain_group=src.domain_group,quality_tier=src.quality_tier,repository_group=src.repository_group,D1=x[i,0],D2=x[i,1],D3=x[i,2],true_S_E=y[i],primary_prediction=preds['B2'][k],mean_baseline_prediction=preds['B0'][k],secondary_baseline_prediction=preds['B1'][k],primary_unclipped_prediction=raw['B2'][k],secondary_unclipped_prediction=raw['B1'][k],primary_absolute_error=abs(y[i]-preds['B2'][k]),baseline_absolute_error=abs(y[i]-preds['B0'][k]),secondary_absolute_error=abs(y[i]-preds['B1'][k]),primary_squared_error=(y[i]-preds['B2'][k])**2,baseline_squared_error=(y[i]-preds['B0'][k])**2,prediction_residual=y[i]-preds['B2'][k],fold=str(held),train_n=len(train),training_family_ids=';'.join(data.iloc[train].family_id),scaling_provenance='M04B_FOLD_SCALING_PARAMETERS.csv')
            rec['improvement_d']=rec['baseline_absolute_error']-rec['primary_absolute_error']
            rows.append(rec)
            for j,feature in enumerate(FEATURES):
                SCALING.append(dict(analysis=analysis,fold=str(held),held_out_family=src.family_id,descriptor=feature,training_mean=mean[j],training_scale=scale[j],training_constant=bool(constant[j]),held_out_transformed=te[k,j],train_n=len(train),training_family_ids=rec['training_family_ids'],ddof=0))
    result=pd.DataFrame(rows).sort_values('family_id').reset_index(drop=True)
    assert len(result)==n and result.family_id.is_unique
    assert np.isfinite(result[['primary_prediction','mean_baseline_prediction','secondary_baseline_prediction']]).all().all()
    ALLPREDS.append(result)
    return result

def evaluate(pred,analysis,bootstrap=True):
    y=pred.true_S_E.to_numpy(); n=len(y)
    ps={'B0':pred.mean_baseline_prediction.to_numpy(),'B1':pred.secondary_baseline_prediction.to_numpy(),'B2':pred.primary_prediction.to_numpy()}
    errors={k:abs(y-v) for k,v in ps.items()}
    d=errors['B0']-errors['B2']; bmae=errors['B0'].mean()
    den=np.sum((y-ps['B0'])**2)
    metrics=[]; draws=None
    if bootstrap:
        idx=np.random.Generator(np.random.PCG64(SEED)).integers(0,n,size=(DRAWS,n))
        np.savez_compressed(EV/f'{analysis}_bootstrap_indices.npz',indices=idx,family_ids=pred.family_id.to_numpy(dtype=str))
        draws=pd.DataFrame({'draw':np.arange(DRAWS),'mean_D':d[idx].mean(axis=1)})
        for model in ps:
            draws[f'MAE_{model}']=errors[model][idx].mean(axis=1)
            draws[f'Spearman_{model}']=rho(ps[model][idx],y[idx],axis=1)
        with np.errstate(divide='ignore',invalid='ignore'):
            draws['relative_improvement']=np.where(draws.MAE_B0>0,1-draws.MAE_B2/draws.MAE_B0,np.nan)
    for model in ['B0','B1','B2']:
        rec=dict(analysis=analysis,model=model,N=n,MAE=errors[model].mean(),RMSE=np.sqrt(np.mean((y-ps[model])**2)),Spearman=float(rho(ps[model],y)),baseline_relative_CV_R2=1-np.sum((y-ps[model])**2)/den if den>0 else np.nan)
        if draws is not None:
            for metric in ['MAE','Spearman']:
                low,high,valid=interval(draws[f'{metric}_{model}'])
                rec.update({f'{metric}_CI_lower':low,f'{metric}_CI_upper':high,f'{metric}_valid_draws':valid})
        metrics.append(rec)
    summ=dict(analysis=analysis,N=n,primary_MAE=errors['B2'].mean(),baseline_MAE=bmae,mean_improvement=d.mean(),median_improvement=np.median(d),relative_improvement=1-errors['B2'].mean()/bmae if bmae>0 else np.nan,improved=int((d>0).sum()),worsened=int((d<0).sum()),tied=int((d==0).sum()),direction='POSITIVE' if d.mean()>0 else 'NONPOSITIVE')
    if draws is not None:
        for key,col in [('improvement','mean_D'),('relative_improvement','relative_improvement')]:
            low,high,valid=interval(draws[col]); summ.update({key+'_CI_lower':low,key+'_CI_upper':high,key+'_valid_draws':valid})
    return pd.DataFrame(metrics),summ,draws

def main():
    assert not (OUT/'M04B_LOFO_PREDICTIONS.csv').exists(), 'Existing analysis: do not overwrite/re-execute'
    data, hashes=preflight()
    registry=read('13_M03_Design_Freeze/M03_PRIMARY_POPULATION.csv').set_index('family_id')
    pops=read('13_M03_Design_Freeze/M03_ROBUSTNESS_POPULATIONS.csv')
    available=set(EXPECTED); coverage=[]; members={}
    for pop,g in pops.groupby('population',sort=True):
        eligible=set(g.loc[truth(g.E_design_eligible),'family_id']); missing=eligible-available
        members[pop]=eligible
        status='EVALUABLE_FROM_M04A' if not missing else ('PARTIALLY_EVALUABLE' if eligible&available else 'NOT_EVALUABLE_WITHOUT_NEW_BASE_OUTCOMES')
        coverage.append(dict(population=pop,registry_N=len(g),eligible_N=len(eligible),available_N=len(eligible&available),missing_family_ids=';'.join(sorted(missing)),design_excluded_ids=';'.join(sorted(set(g.family_id)-eligible)),coverage_status=status,analysis_status='EVALUABLE' if not missing else 'NOT EVALUABLE UNDER CURRENT M04A AUTHORIZATION',required_for_success=pop.startswith('R1') or pop.startswith('R5'),notes='No incomplete-population LOFO substitution; eligibility exclusions precede coverage.'))
    save(coverage,'M04B_ROBUSTNESS_COVERAGE_AUDIT.csv')
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)
    # Coverage and implementation are persisted before the first meta-model fit.
    primary=predict(data,'PRIMARY')
    metrics,comparison,draws=evaluate(primary,'PRIMARY')
    save(primary.drop(columns='analysis'),'M04B_LOFO_PREDICTIONS.csv')
    save(metrics,'M04B_PRIMARY_METRICS.csv')
    save([comparison],'M04B_BASELINE_COMPARISON.csv')
    save(metrics[metrics.model=='B1'].assign(role='Prespecified x1-only comparator; never replaces B2',B1_MAE_minus_B2=float(metrics.loc[metrics.model=='B1','MAE'].iloc[0]-metrics.loc[metrics.model=='B2','MAE'].iloc[0])),'M04B_SECONDARY_BASELINE_RESULTS.csv')
    save(draws,'M04B_PAIRED_IMPROVEMENT_BOOTSTRAP.csv')
    save(metrics[['analysis','model','N','Spearman','Spearman_CI_lower','Spearman_CI_upper','Spearman_valid_draws']].assign(draws=DRAWS,seed=SEED,interval='95% percentile; conditional family tuple bootstrap'),'M04B_RANK_ASSOCIATION_UNCERTAINTY.csv')
    d=primary.improvement_d.to_numpy(); influence=[]
    for i,f in enumerate(primary.family_id):
        val=np.delete(d,i).mean()
        influence.append(dict(removed_family=f,N_remaining=23,original_mean_D=d.mean(),removed_family_D=d[i],remaining_mean_D=val,change_from_original=val-d.mean(),remaining_positive=val>0,sign_change=bool((val>0)!=(d.mean()>0))))
    influence=pd.DataFrame(influence); save(influence,'M04B_SINGLE_FAMILY_INFLUENCE.csv')
    cache={tuple(EXPECTED):('PRIMARY',comparison)}; quality=[]; robustness_metrics=[metrics]
    def subset(ids,label):
        ids=tuple(sorted(ids))
        if ids in cache:
            orig,result=cache[ids]
            return dict(result,analysis=label,reused_analysis=orig,interpretable=len(ids)>=10,status='EVALUABLE_FROM_M04A',notes='Identical eligible population; duplicated evidence, no new fit.')
        sub=data[data.family_id.isin(ids)].copy()
        assert len(sub)==len(ids)
        pr=predict(sub,label); met,su,dr=evaluate(pr,label)
        robustness_metrics.append(met)
        save(dr,f'{label}_bootstrap.csv',EV)
        cache[ids]=(label,su)
        return dict(su,reused_analysis='',interpretable=len(ids)>=10,status='EVALUABLE_FROM_M04A' if len(ids)>=10 else 'TOO_SMALL_FOR_INTERPRETABLE_ROBUSTNESS',notes='Same frozen LOFO pipeline; conditional paired-family bootstrap.')
    for c in coverage:
        pop=c['population']
        if pop.startswith('R5'): continue
        if c['coverage_status']=='EVALUABLE_FROM_M04A': quality.append(subset(members[pop],pop))
        else: quality.append(dict(analysis=pop,N=c['eligible_N'],available_N=c['available_N'],status=c['analysis_status'],missing_family_ids=c['missing_family_ids'],interpretable=False,notes='Full frozen expansion not fitted; no missing base outcomes generated.'))
    # R4 nested HIGH/MEDIUM and calibration-only contrasts equal R3/R2 by identity.
    for label,mask in [('R4_HIGH_MEDIUM',pops.quality.isin(['HIGH','MEDIUM'])),('R4_CALIBRATION_ONLY',pops.calibration_regime.eq('CALIBRATION-AVAILABLE'))]:
        g=pops[pops.population.eq('R4_COMPLETE') & mask & truth(pops.E_design_eligible)]
        ids=set(g.family_id)
        if ids<=available: quality.append(subset(ids,label))
        else: quality.append(dict(analysis=label,N=len(ids),available_N=len(ids&available),status='NOT EVALUABLE UNDER CURRENT M04A AUTHORIZATION',missing_family_ids=';'.join(sorted(ids-available)),interpretable=False,notes='Nested R4 contrast; no available-only substitution.'))
    save(quality,'M04B_QUALITY_ROBUSTNESS.csv')
    logo=predict(data,'DOMAIN_LOGO',mode='LOGO'); lm,ls,ld=evaluate(logo,'DOMAIN_LOGO')
    robustness_metrics.append(lm); save(ld,'DOMAIN_LOGO_bootstrap.csv',EV)
    domains=[dict(ls,interpretable=True,status='EVALUABLE_FROM_M04A',notes='Equal-family aggregate; conditional family bootstrap does not measure domain-sampling uncertainty.')]
    for domain,g in logo.groupby('domain_group',sort=True):
        _,ds,_=evaluate(g,'LOGO_HELDOUT_'+domain,bootstrap=False)
        domains.append(dict(ds,domain_group=domain,interpretable=False,status='DESCRIPTIVE_DOMAIN_STRATUM',notes='No within-domain interval; singleton groups uninformative about within-domain variability. Frozen subset floor applies.'))
    counts=data.domain_group.value_counts()
    largest=sorted(counts[counts==counts.max()].index)[0]
    removed=subset(set(data.loc[data.domain_group.ne(largest),'family_id']),'LARGEST_DOMAIN_REMOVED')
    domains.append(dict(removed,removed_domain=largest)); save(domains,'M04B_DOMAIN_ROBUSTNESS.csv')
    uci=set(registry.loc[truth(registry.is_uci_source)].index)
    repo=subset(available-uci,'UCI_EXCLUDED'); repo['excluded_family_ids']=';'.join(sorted(available&uci))
    save([repo],'M04B_REPOSITORY_ROBUSTNESS.csv')
    descriptors=[]
    idx=np.load(EV/'PRIMARY_bootstrap_indices.npz')['indices']; y=data.S_E.to_numpy()
    for col in FEATURES:
        x=data[col].to_numpy(); vals=rho(x[idx],y[idx],axis=1); low,high,valid=interval(vals)
        descriptors.append(dict(descriptor=col,N=24,Spearman=float(rho(x,y)),CI_lower=low,CI_upper=high,valid_draws=valid,draws=DRAWS,seed=SEED,interpretation='Descriptive association only; no causal or multiplicity-free significance claim'))
    save(descriptors,'M04B_DESCRIPTOR_DIAGNOSTICS.csv')
    coef=pd.DataFrame(COEFS); diag=[]
    for (model,descriptor),g in coef[coef.analysis.eq('PRIMARY')].groupby(['model','descriptor']):
        b=g.coefficient
        diag.append(dict(model=model,descriptor=descriptor,folds=len(g),coefficient_min=b.min(),coefficient_median=b.median(),coefficient_max=b.max(),positive_folds=int((b>0).sum()),negative_folds=int((b<0).sum()),zero_folds=int((b==0).sum()),intercept_min=g.intercept.min(),intercept_max=g.intercept.max(),clipped_predictions=int((primary['primary_unclipped_prediction' if model=='B2' else 'secondary_unclipped_prediction']<0).sum()),interpretation='Standardized coefficients; overlapping training sets, not independent uncertainty samples.'))
    save(diag,'M04B_MODEL_DIAGNOSTICS.csv')
    save(coef,'M04B_ALL_FOLD_COEFFICIENTS.csv',EV)
    save(SCALING,'M04B_FOLD_SCALING_PARAMETERS.csv')
    save(pd.concat(ALLPREDS,ignore_index=True),'M04B_ALL_PREDICTIONS.csv',EV)
    save(pd.concat(robustness_metrics,ignore_index=True),'M04B_ALL_METRICS.csv',EV)
    save(CHECKS,'M04B_NORMAL_EQUATION_QA.csv',EV)
    write_reports(data,metrics,comparison,influence,quality,domains,repo,coverage,hashes)

def write_reports(data,metrics,c,inf,quality,domains,repo,coverage,hashes):
    b2=metrics.set_index('model').loc['B2']; b0=metrics.set_index('model').loc['B0']; b1=metrics.set_index('model').loc['B1']
    high=next(x for x in quality if x['analysis']=='R1_HIGH_ONLY')
    logo=domains[0]; removed=next(x for x in domains if x['analysis']=='LARGEST_DOMAIN_REMOVED')
    required=[high,logo,removed,repo]
    unavailable=any(not r.get('interpretable',False) or not np.isfinite(r.get('mean_improvement',np.nan)) for r in required)
    gate=[]
    def criterion(cid,req,observed,state,evidence,notes=''):
        gate.append(dict(criterion_id=cid,frozen_requirement=req,observed_result=observed,PASS=state=='PASS',FAIL=state=='FAIL',INCONCLUSIVE=state=='INCONCLUSIVE',evidence_file=evidence,notes=notes))
    criterion('1a','B2 LOFO MAE < B0',f'{b2.MAE:.12g} vs {b0.MAE:.12g}','PASS' if c['mean_improvement']>0 else 'FAIL','M04B_PRIMARY_METRICS.csv')
    criterion('1b','95% paired mean-D lower bound > 0',str(c['improvement_CI_lower']),'PASS' if c['improvement_CI_lower']>0 else 'INCONCLUSIVE','M04B_BASELINE_COMPARISON.csv','Conditional on cross-fitted predictions; shared training not fully accounted for.')
    criterion('2','Spearman > 0 and 95% lower bound > 0',f'rho={b2.Spearman:.12g}; lower={b2.Spearman_CI_lower:.12g}','PASS' if b2.Spearman>0 and b2.Spearman_CI_lower>0 else 'INCONCLUSIVE','M04B_RANK_ASSOCIATION_UNCERTAINTY.csv')
    for i,r in enumerate(required,1):
        state='INCONCLUSIVE' if not r.get('interpretable',False) else ('PASS' if r['mean_improvement']>0 else 'FAIL')
        criterion('3.'+str(i),'Positive interpretable point improvement: '+r['analysis'],f"N={r['N']}; mean D={r.get('mean_improvement')}",state,{'R1_HIGH_ONLY':'M04B_QUALITY_ROBUSTNESS.csv','UCI_EXCLUDED':'M04B_REPOSITORY_ROBUSTNESS.csv'}.get(r['analysis'],'M04B_DOMAIN_ROBUSTNESS.csv'))
    criterion('4','Every single-tuple deletion retains mean D > 0',f'range [{inf.remaining_mean_D.min():.12g}, {inf.remaining_mean_D.max():.12g}]','PASS' if inf.remaining_positive.all() else 'FAIL','M04B_SINGLE_FAMILY_INFLUENCE.csv','No refitting or primary exclusions.')
    passed=all(r['PASS'] for r in gate)
    status='INCONCLUSIVE' if unavailable else ('FAIL' if c['mean_improvement']<=0 else ('PASS' if passed else 'INCONCLUSIVE'))
    final={'PASS':'STAGE 1 PASS — PREDICTIVE UTILITY SUPPORTED','FAIL':'STAGE 1 FAIL — NO FROZEN PREDICTIVE UTILITY','INCONCLUSIVE':'STAGE 1 INCONCLUSIVE'}[status]
    limitation='N=24 with concentrated domains and potentially influential sensitivity magnitudes; the family-tuple intervals condition on overlapping cross-fitted predictions and do not cover full training or domain-sampling uncertainty. No deployment, causal or universal predictive claim follows.'
    missing=[r for r in coverage if r['coverage_status']!='EVALUABLE_FROM_M04A']
    missing_text='; '.join(r['population']+': '+r['missing_family_ids'] for r in missing)
    scope='Frozen criterion 3 explicitly requires HIGH-only, domain-held-out aggregate, largest-domain removal and UCI exclusion. These are all evaluable here. R2/R4 are other prescribed expansions; their missing outcomes block expanded-population evidence, not an otherwise supported primary gate. No missing requirement was waived.' if not unavailable else 'INCONCLUSIVE — REQUIRED ROBUSTNESS NOT YET AUTHORIZED or too small/undefined; no required test waived.'
    save(gate,'M04B_SUCCESS_GATE_AUDIT.csv',EV)
    header='| criterion_id | frozen_requirement | observed_result | PASS | FAIL | INCONCLUSIVE | evidence_file | notes |\n|---|---|---|---|---|---|---|---|\n'
    table=header+'\n'.join('| '+' | '.join(str(r[k]).replace('|','/') for k in ['criterion_id','frozen_requirement','observed_result','PASS','FAIL','INCONCLUSIVE','evidence_file','notes'])+' |' for r in gate)
    (DEC/'M04B_FROZEN_SUCCESS_GATE_AUDIT.md').write_text('# Frozen Stage-1 success gate\n\n'+table+'\n\n'+scope+'\n\nAll four original criteria remain unchanged; M03.1 supersedes only the Stage-1 sample-floor prerequisite. Evidence files are in ../19_M04B_Prediction/. Criterion 1a failure establishes no demonstrated predictive utility even if some secondary diagnostics improve. Interval failure alone is inconclusive. No substitute primary model.\n\n### '+final+'\n',encoding='utf-8')
    def result(r): return f"N={r['N']}; B2 MAE={r.get('primary_MAE',np.nan):.10g}; B0 MAE={r.get('baseline_MAE',np.nan):.10g}; mean D={r.get('mean_improvement',np.nan):.10g} ({r.get('direction','UNAVAILABLE')})."
    biggest=inf.loc[inf.change_from_original.abs().idxmax()]
    answers=[
        ('Primary family N', '24; exactly the M03.1 identities.'),
        ('All 24 LOFO predictions generated','YES; one held-out prediction per family per model, each trained on the other 23.'),
        ('Missing/invalid prediction','NONE; all B0/B1/B2 predictions finite.'),
        ('Primary LOFO MAE',f'{b2.MAE:.12g}'),('Mean-baseline LOFO MAE',f'{b0.MAE:.12g}'),
        ('Absolute MAE improvement',f"{c['mean_improvement']:.12g}; positive favors B2."),
        ('Relative MAE improvement',f"{c['relative_improvement']:.12g} ({100*c['relative_improvement']:.6g}%)."),
        ('Families where primary beats baseline',str(c['improved'])),('Families where baseline wins',f"{c['worsened']}; ties={c['tied']}."),
        ('Primary RMSE',f'{b2.RMSE:.12g}'),('Baseline RMSE',f'{b0.RMSE:.12g}'),
        ('Predicted-versus-observed Spearman',f'{b2.Spearman:.12g}'),
        ('Spearman conditional 95% interval',f'[{b2.Spearman_CI_lower:.12g}, {b2.Spearman_CI_upper:.12g}]; {int(b2.Spearman_valid_draws)}/{DRAWS} valid draws.'),
        ('Baseline-relative CV R²',f'{b2.baseline_relative_CV_R2:.12g}'),
        ('Paired-improvement conditional 95% interval',f"[{c['improvement_CI_lower']:.12g}, {c['improvement_CI_upper']:.12g}]"),
        ('Lower improvement bound positive',str(c['improvement_CI_lower']>0)),('Lower rank-association bound positive',str(b2.Spearman_CI_lower>0)),
        ('Single-family influence',f"No-single-family-only-gain criterion: {'PASS' if inf.remaining_positive.all() else 'FAIL'}. Remaining mean D ranges [{inf.remaining_mean_D.min():.12g}, {inf.remaining_mean_D.max():.12g}]; sign changes={int(inf.sign_change.sum())}; largest absolute deletion effect={biggest.removed_family} ({biggest.change_from_original:.12g}). " + ('There is no positive aggregate gain to attribute to a single family.' if c['mean_improvement']<=0 else 'No primary family was removed.')),
        ('HIGH-only',result(high)),('Largest-domain-removed',result(removed)),('Leave-one-domain-group-out',result(logo)),('UCI-exclusion',result(repo)),
        ('Unavailable frozen robustness sets',missing_text+'. NOT EVALUABLE UNDER CURRENT M04A AUTHORIZATION. '+scope),
        ('Scientific protocol change','NO.'),('New feature','NO; only descriptor_1/2/3.'),('Meta-model tuning','NO; alpha=n_train, no inner CV.'),('Family removed after outcomes','NO; all 24 retained; only frozen robustness subsets and tuple-deletion diagnostics.'),
        ('Exact frozen success gate PASS',str(passed)),('Result classification',status),('Strongest limitation',limitation)]
    report='# M04B frozen predictive results\n\n'+final+'\n\n'+limitation+'\n\n'
    report+='\n\n'.join(f'{i}. **{q}?** {a}' for i,(q,a) in enumerate(answers,1))
    report+=f'\n\n## Prespecified secondary comparator\n\nB1 x1-only MAE={b1.MAE:.12g}, RMSE={b1.RMSE:.12g}, Spearman={b1.Spearman:.12g}. B1 '+('matches or beats' if b1.MAE<=b2.MAE else 'does not beat')+' B2 on MAE. This does not replace the primary model or establish a multivariable advantage.\n\n'
    report+='## Reproducibility and scope\n\nSaved S_E and descriptors are unchanged; no M-only, metadata, model-specific contrast or future-derived predictor entered fitting. B1/B2 final predictions are clipped at zero as frozen; unclipped values and all fold scaling/coefficients are retained. Residual means observed minus predicted. Population SD uses ddof=0. Constant columns map to zero for both train/test. All fits agree with an independent normal-equation calculation.\n\nWhole-family paired bootstrap: 10,000 draws, seed 20261006, PCG64; average-rank Spearman and linear percentile endpoints. Bootstrap indices are saved. Reused identical populations provide no independent evidence; R3 and R4 HIGH/MEDIUM add no eligible artificial families. Per-domain strata are descriptive; singleton domains have no within-domain uncertainty. No p-values, feature selection, M prediction, ranking or recommendation analysis. M04A model/source limitations remain inherited.\n\nSTOP for author review.\n'
    (DEC/'M04B_PREDICTIVE_RESULTS_REPORT.md').write_text(report,encoding='utf-8')
    (DEC/'M04B_STAGE1_DECISION.md').write_text(f'# Stage-1 decision\n\n{final}\n\nB2 MAE={b2.MAE:.12g}; B0 MAE={b0.MAE:.12g}; paired mean D={c["mean_improvement"]:.12g}; conditional 95% interval [{c["improvement_CI_lower"]:.12g}, {c["improvement_CI_upper"]:.12g}]. Spearman={b2.Spearman:.12g}, conditional interval [{b2.Spearman_CI_lower:.12g}, {b2.Spearman_CI_upper:.12g}].\n\n'+scope+'\n\nThe criterion-by-criterion audit controls this decision. No redesign, model switch, post-outcome primary exclusion, expanded family-outcome generation, or alternative uncertainty analysis is authorized. A negative result remains the frozen result.\n\n'+limitation+'\n\nSTOP for author review.\n',encoding='utf-8')
    (DEC/'M04B_NEXT_STAGE_STATUS.md').write_text(f'# Next-stage status\n\n- Stage 1: {status}.\n- Ranking gate: NOT EVALUATED.\n- Recommendation gate: NOT EVALUATED.\n- A separate Outcome Gate Audit is not warranted as an automatic continuation or rescue of this result. If the author independently wishes to assess those distinct questions, a separate bounded gate-only audit may be considered; this analysis supplies no authorization or evidence that those gates pass.\n- Any Stage-2/3 gate audit requires a separate author-approved task. No Stage-2/3 activation.\n',encoding='utf-8')
    runtime=f'Start UTC: {START}\nPython: {sys.version}\nExecutable: {sys.executable}\nPlatform: {platform.platform()}\nNumPy: {np.__version__}\npandas: {pd.__version__}\nSciPy: {scipy.__version__}\nscikit-learn: {sklearn.__version__}\nBootstrap seed: {SEED}\nDraws: {DRAWS}\nRNG: numpy.random.Generator(PCG64)\nQuantiles: linear\nSolver: deterministic SVD\nCommand: & "{sys.executable}" "{Path(__file__)}"\n'
    (OUT/'M04B_RUNTIME_ENVIRONMENT.txt').write_text(runtime,encoding='utf-8')
    log=f'# M04B analysis log\n\nStarted {START}.\n\n1. Recorded implementation choices before fitting.\n2. Verified {len(hashes)} prior result/frozen-input hash entries, all matched. Canonical target/descriptors exactly matched their separate M04A source CSVs.\n3. Audited all frozen eligible robustness memberships before fitting; missing expansion outcomes not generated.\n4. Generated exactly 24 primary folds for B0/B1/B2. No tuning/inner CV/full-data descriptive fit.\n5. Ran only supported, distinct frozen robustness populations; duplicate memberships reused.\n6. Computed prescribed paired-family uncertainty and tuple-deletion influence.\n7. Recorded descriptive associations and fold coefficient variability; no causal interpretation.\n8. Applied unchanged success gate: {status}.\n9. No M04A base fit, outcome recomputation, Stage-2/3 gate evaluation or manuscript drafting.\n\nSee 21_M04B_Evidence for implementation lock, input checks, draw indices, full robustness predictions, coefficients and independent numerical verification. Final integrity and output verification are recorded separately after execution.\n'
    (OUT/'M04B_ANALYSIS_LOG.md').write_text(log,encoding='utf-8')
    (EV/'RESULT_SUMMARY.json').write_text(json.dumps(dict(status=status,final_gate=final,primary=c,primary_metrics=b2.to_dict(),all_required_robustness_evaluable=not unavailable,all_gate_criteria_pass=passed),indent=2),encoding='utf-8')
    print(report.encode('ascii','backslashreplace').decode('ascii'),flush=True)

if __name__=='__main__': main()
