"""Fail-closed family-order runner; refuses incomplete QA/changed code/cohort."""
from pathlib import Path
import sys,json,csv,subprocess,os
import numpy as np
from provenance import sha,write_json,commit,verify,now
from decision import CLASSES,SEEDS,aggregate,select
from metrics import mae,regret
from runtime import bounded,ResourceFailure
import guards
from execution_context import BASE,OUTPUT,VERSION,require_authorization,planned_fits,verify_runtime
O=OUTPUT;CODE=Path(__file__).parent
BUNDLE=__import__('sys').executable
def append(path,row):
    exists=path.exists()
    with path.open('a',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if not exists:w.writeheader()
        w.writerow(row)
def main(context=None):
    # Explicit dependency injection permits synthetic fixtures without global mutation.
    if context is None:
        from continuation_control import ProductionContext
        context=ProductionContext()
    BASE=context.authority_root;O=context.output;lock=context.lock
    adapter=context.adapter;bounded=context.worker
    specs=json.loads((BASE/'00_Authority/task_specification_lock.json').read_text(encoding='utf-8'));families=sorted(specs)
    with (BASE/'00_Authority/Structural_Eligibility/development_family_eligibility.csv').open(encoding='utf8') as f:
        structural={r['SOURCE_FAMILY_ID']:r for r in csv.DictReader(f)}
    guards.population(families,lock['families'])
    context.validate(families)
    for directory in ['07_Development_Execution','10_Reproducibility','11_Decision']:(O/directory).mkdir(parents=True,exist_ok=True)
    assert len(planned_fits(families))==1248
    for fid in families:
        root=O/'07_Development_Execution'/fid
        if context.reuse_family(fid):continue
        if root.exists():raise RuntimeError('PARTIAL_FAMILY_RESTART_REQUIRES_INCIDENT_REVIEW')
        adapter([BUNDLE,'-B',str(CODE/'prepare_family.py'),fid,'views'],check=True)
        vals={};selection=None;counter=0
        for phase in ['R','C','P','H']:
            if phase=='H':
                matrix=np.array([vals[v]['means'] for v in ['R','C','P']]).T
                guards.class_matrix({v:vals[v]['seed_losses'] for v in ['R','C','P']},matrix)
                selection=select(matrix)
                write_json(root/'selection.json',{'family_id':fid,'validation':vals,'decision':selection,'C_P_COINCIDENT':structural[fid]['C_P_COINCIDENT']=='True','structural_provenance':structural[fid]})
                commit(root/'selection_commit.json',[root/'selection.json'],{'phase':'BEFORE_ALL_H_REFITS'})
            records={m:{} for m in CLASSES};fitpaths=[]
            for m in CLASSES:
                for seed in SEEDS[m]:
                    counter+=1;fitid=f'{VERSION}_{fid}_{phase}_{m}_{seed}';dest=root/phase/f'{m}_{seed}';jobfile=root/(fitid+'.json')
                    job=dict(mode='fit',model=m,seed=seed,stage=str(root/phase),output=str(dest));write_json(jobfile,job)
                    started=now();attempt=0
                    while True:
                        attempt+=1
                        write_json(O/'07_Development_Execution/progress.json',dict(family=fid,phase=phase,model=m,seed=seed,fit_in_family=counter,total_fits_per_family=52,started=started))
                        try:r=bounded([sys.executable,'-B',str(CODE/'worker.py'),str(jobfile)])
                        except ResourceFailure as e:
                            append(O/'10_Reproducibility/failure_log.csv',dict(fit_id=fitid,type='RESOURCE',error=str(e),timestamp=now()));raise
                        status=json.loads((dest/'status.json').read_text()) if (dest/'status.json').exists() else {'status':'FAIL','failure_type':'UNCLASSIFIED_PROCESS_FAILURE','error':r['stderr'][-2000:]}
                        append(O/'10_Reproducibility/fit_attempts.csv',dict(fit_id=fitid,family=fid,phase=phase,model=m,seed=seed,attempt=attempt,status=status['status'],seconds=r['seconds'],peak_rss_bytes=r['peak_rss_bytes'],job_hash=sha(jobfile)))
                        if r['returncode']==0 and status['status']=='PASS':break
                        if attempt==1 and status.get('failure_type')=='TECHNICAL':
                            append(O/'10_Reproducibility/retry_log.csv',dict(fit_id=fitid,seed=seed,job_hash=sha(jobfile),reason=status.get('error',''),timestamp=now()));continue
                        append(O/'10_Reproducibility/failure_log.csv',dict(fit_id=fitid,type=status.get('failure_type','UNKNOWN'),error=status.get('error',''),timestamp=now()));raise RuntimeError('FIT_FAILURE_STOP')
                    fitpaths.append(dest/'model.pkl')
                    if phase!='H':records[m][seed]=mae(np.load(root/phase/'y_valid.npy'),np.load(dest/'predictions.npy'))
                    print(f'{fitid} COMPLETE',flush=True)
            if phase!='H':
                means,sd=aggregate(records);vals[phase]=dict(seed_losses=records,means=means.tolist(),seed_sd_population=sd.tolist())
            else:commit(root/'refit_commit.json',fitpaths+[root/'H/preprocessing.json'],{'selection_commit':sha(root/'selection_commit.json')})
        adapter([BUNDLE,'-B',str(CODE/'prepare_family.py'),fid,'future_predictors'],check=True)
        pp=json.loads((root/'H/preprocessing.json').read_text())['target'];predpaths=[]
        for m in CLASSES:
            for seed in SEEDS[m]:
                dest=root/'future'/f'{m}_{seed}';mp=root/'H'/f'{m}_{seed}'/'model.pkl';jf=root/f'predict_{m}_{seed}.json'
                write_json(jf,dict(mode='predict',model_path=str(mp),model_hash=sha(mp),predictors_path=str(root/'F_predictors.npy'),target_transform=pp,output=str(dest)))
                run=bounded([sys.executable,'-B',str(CODE/'worker.py'),str(jf)])
                if run['returncode']:raise RuntimeError('FUTURE_PREDICTION_FAILURE')
                predpaths.append(dest/'predictions.npy')
        aliases={s:{'class':m,'seeds':SEEDS[m],'paths':[str(root/'future'/f'{m}_{seed}'/'predictions.npy') for seed in SEEDS[m]]} for s,m in selection['selections'].items()}
        # Required prediction artifact, diagnostic only: losses below remain mean
        # of seed-specific MAEs, never MAE of this averaged prediction vector.
        for m in CLASSES:
            mean_prediction=np.mean([np.load(root/'future'/f'{m}_{s}'/'predictions.npy') for s in SEEDS[m]],axis=0)
            path=root/'future'/f'{m}_seed_mean_predictions_DIAGNOSTIC_ONLY.npy'
            np.save(path,mean_prediction);predpaths.append(path)
        write_json(root/'strategy_aliases.json',aliases)
        commit(root/'prediction_commit.json',predpaths+[root/'strategy_aliases.json',BASE/'09_Implementation_Lock/M15A1_IMPLEMENTATION_LOCK.json'],{'refit_commit':sha(root/'refit_commit.json'),'diagnostic_mean_predictions_not_scored':True})
        adapter([BUNDLE,'-B',str(CODE/'prepare_family.py'),fid,'future_labels'],check=True)
        target=np.load(root/'F_scoring_labels.npy');future={m:{seed:mae(target,np.load(root/'future'/f'{m}_{seed}'/'predictions.npy')) for seed in SEEDS[m]} for m in CLASSES}
        means,sd=aggregate(future);q=lock['calibration_q'][fid]
        guards.oracle(future,float(means.min()))
        result=dict(family_id=fid,status='DEVELOPMENT_EVIDENCE_ONLY',seed_future_losses=future,class_losses=means.tolist(),seed_sd_population=sd.tolist(),regret=regret(means,q),selections=selection['selections'])
        for model,event in zip(CLASSES,result['regret']['numerical_events']):
            append(O/'10_Reproducibility/numerical_events.csv',dict(family=fid,model=model,**event))
        write_json(root/'result.json',result);commit(root/'result_commit.json',[root/'result.json',root/'selection_commit.json',root/'prediction_commit.json'])
        write_json(root/'complete.json',{'completed':now(),'fits':counter});print(fid+' FAMILY COMPLETE; no scientific interpretation during run',flush=True)
    write_json(O/'11_Decision/execution_status.json',{'status':'COMPLETE','families':24,'planned_fits':1248})
if __name__=='__main__':
    require_authorization()
    try:main()
    except Exception as e:
        if hasattr(e,'row'):
            write_json(O/'11_Decision/numerical_failure.json',e.row)
        write_json(O/'11_Decision/execution_status.json',{'status':'HOLD','type':type(e).__name__,'error':str(e),'time':now()});raise
