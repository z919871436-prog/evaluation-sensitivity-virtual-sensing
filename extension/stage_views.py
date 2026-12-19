"""Optional bridge for trusted, hash-registered pandas task views.

No model imports. Audit is for post-score verification, never a selection input.
"""
from pathlib import Path
import json, hashlib, argparse, csv
import numpy as np
import pandas as pd
from eligibility import construct
from diagnostics import raw
from design.protocol_rules import nested,check_nested

ROOT = Path(__file__).resolve().parent
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def check(c,df,t,ref):
    nums=c['numeric_predictors']
    y=df[c['target']].to_numpy(float)
    mask=df[c['predictors']].notna().all(axis=1).to_numpy(copy=True)
    for k in nums:
        mask &= np.isfinite(df[k].to_numpy(float))
    r,z=construct(t,mask,np.isfinite(y),lambda ids:y[ids],c['cadence_seconds'])
    assert r['ARTICLE_DEVELOPMENT_ELIGIBLE']
    assert r['H_START']==c['H_START'] and r['F_START']==c['F_START']
    np.testing.assert_allclose(r['CALIBRATION_Q'],c['Q'],rtol=1e-14,atol=0)
    for k,expected in dict(c['endpoint_hashes'],F=c['F_hash']).items():
        ids=z[k+'_train' if k in ('R','C','P') else k]
        assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==expected,(c['family'],k)
        if k in ('R','C','P','H'):
            for origin in (80,100):
                check_nested(ids,*nested(ids,origin))
    got=raw(c['family'],c,df,z)
    for k,v in got.items():
        np.testing.assert_allclose(v,float(ref[k]),rtol=1e-12,atol=1e-14)
    return dict(family=c['family'],endpoints=8,inner_splits=8,future_count=len(z['F']),
                exact_q=r['CALIBRATION_Q']==c['Q'],**got)

def one(src,c,out,ref):
    fid=c['family']
    path=src/(fid+'.pkl')
    if hash_file(path)!=c['source_sha256']:
        raise ValueError('Unregistered task view '+fid)
    df=pd.read_pickle(path)
    t=(df.time-df.time.iloc[0]).dt.total_seconds().to_numpy()
    if out is not None:
        cols=c['predictors']+[c['target']]
        target=out/(fid+'.csv')
        df.assign(time_s=t).to_csv(target,index=False,columns=['time_s']+cols,mode='x',chunksize=8192)
        return dict(family=fid,source=c['source_sha256'],csv=hash_file(target))
    return check(c,df,t,ref[fid])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Disable optimized mode')
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',required=True,type=Path)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--output',type=Path)
    group.add_argument('--audit',type=Path)
    args=ap.parse_args()
    ref={}
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
    else:
        with (ROOT/'inputs/diagnostics.csv').open(encoding='utf-8-sig') as f:
            ref={r['family']:r for r in csv.DictReader(f)}
    contracts=json.loads((ROOT/'design/families.json').read_text(encoding='utf-8'))
    records=[]
    for c in contracts:
        records.append(one(args.data_root,c,args.output,ref))
        print(c['family'],'OK',flush=True)
    assert len(records)==24
    target=args.output/'identity.json' if args.output else args.audit
    with target.open('x',encoding='utf-8') as f:
        json.dump(records,f,indent=2,allow_nan=False)

