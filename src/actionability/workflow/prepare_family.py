"""Trusted development adapter. Separate future labels; no model imports."""
from pathlib import Path
import sys,json
import pandas as pd,numpy as np
from preprocessing import transform_history,transform_predictors
from provenance import sha,write_json,verify
from execution_context import BASE,OUTPUT,SOURCE_ROOT,require_preparation_authorization
O=OUTPUT;P=SOURCE_ROOT
def prepare(fid,phase):
    require_preparation_authorization(fid,phase)
    specs=json.loads((BASE/'00_Authority/task_specification_lock.json').read_text(encoding='utf-8'));c=specs[fid]
    if c['target'] in c['predictors']:raise ValueError('TARGET_AS_PREDICTOR')
    expected=pd.read_csv(BASE/'00_Authority/Structural_Eligibility/development_family_eligibility.csv').set_index('SOURCE_FAMILY_ID').loc[fid]
    path=P/'15_M03_Evidence/task_views'/f'{fid}.pkl'
    if sha(path)!=expected.TASK_VIEW_SHA256:raise ValueError('TASK_INPUT_CHANGED')
    frame=pd.read_pickle(path);ids=np.load(BASE/'00_Authority/Structural_Eligibility'/f'{fid}_structural_indices.npz')
    root=O/'07_Development_Execution'/fid;root.mkdir(exist_ok=True)
    start=int(expected.H_START);cut=int(expected.F_START)
    if phase=='views':
        # Future values never enter train/transform interface; only historical slice.
        h=frame.iloc[:cut];y=h[c['target']].to_numpy(float)
        num={col:h[col].to_numpy(float) for col in c['numeric_predictors']}
        cat={col:h[col].astype(str).to_numpy() for col in c['predictors'] if col not in c['numeric_predictors']}
        for view in ['R','C','P','H']:
            train=ids['H'] if view=='H' else ids[view+'_train'];valid=train if view=='H' else ids[view+'_valid']
            xtr,ytr,xv,params=transform_history(num,cat,y,train,valid,np.arange(start,cut))
            dest=root/view;dest.mkdir(exist_ok=True)
            np.save(dest/'X_train.npy',xtr);np.save(dest/'y_train.npy',ytr)
            if view!='H':np.save(dest/'X_valid.npy',xv);np.save(dest/'y_valid.npy',y[valid])
            write_json(dest/'preprocessing.json',params)
        write_json(root/'input_provenance.json',{'source_sha256':sha(path),'adapter':'bundle; data preparation only','model_workers_receive':'H fitting targets only','F_target_access':'not exported in view preparation'})
    elif phase=='future_predictors':
        verify(root/'selection_commit.json');verify(root/'refit_commit.json')
        f=frame.iloc[cut:];params=json.loads((root/'H/preprocessing.json').read_text())
        num={col:f[col].to_numpy(float) for col in c['numeric_predictors']};cat={col:f[col].astype(str).to_numpy() for col in c['predictors'] if col not in c['numeric_predictors']}
        xx=transform_predictors(num,cat,params,ids['F']-cut)
        np.save(root/'F_predictors.npy',xx)
        write_json(root/'future_predictor_release.json',{'refit_commit':sha(root/'refit_commit.json'),'predictor_hash':sha(root/'F_predictors.npy'),'target_values_exported':False})
    elif phase=='future_labels':
        verify(root/'prediction_commit.json');verify(root/'selection_commit.json');verify(root/'refit_commit.json')
        np.save(root/'F_scoring_labels.npy',frame[c['target']].iloc[ids['F']].to_numpy(float))
        write_json(root/'development_unlock.json',{'prediction_commit':sha(root/'prediction_commit.json'),'scope':'DEVELOPMENT ONLY','labels_sha256':sha(root/'F_scoring_labels.npy')})
    else:raise ValueError('UNKNOWN_PHASE')
if __name__=='__main__':prepare(sys.argv[1],sys.argv[2])
