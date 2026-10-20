"""Fit/predict worker has no scoring-label read path."""
from pathlib import Path
import sys,json,pickle
import numpy as np
from models import fit,predict
from provenance import sha,write_json
job=json.loads(Path(sys.argv[1]).read_text());out=Path(job['output']);out.mkdir(exist_ok=True,parents=True)
try:
    if job['mode']=='fit':
        stage=Path(job['stage']);x=np.load(stage/'X_train.npy',mmap_mode='r');y=np.load(stage/'y_train.npy',mmap_mode='r')
        m=fit(job['model'],job['seed'],x,y)
        with (out/'model.pkl').open('wb') as f:pickle.dump(m,f,protocol=5)
        if (stage/'X_valid.npy').exists():
            z=predict(m,np.load(stage/'X_valid.npy',mmap_mode='r'));p=json.loads((stage/'preprocessing.json').read_text())['target'];np.save(out/'predictions.npy',z*p['sd']+p['mean'])
    else:
        with Path(job['model_path']).open('rb') as f:m=pickle.load(f)
        p=job['target_transform'];z=predict(m,np.load(job['predictors_path'],mmap_mode='r'));np.save(out/'predictions.npy',z*p['sd']+p['mean'])
    write_json(out/'status.json',{'status':'PASS','model_hash':sha(out/'model.pkl') if (out/'model.pkl').exists() else job.get('model_hash')})
except Exception as e:
    write_json(out/'status.json',{'status':'FAIL','failure_type':'TECHNICAL' if isinstance(e,(OSError,EOFError)) else 'MODEL_OR_IMPLEMENTATION','exception_type':type(e).__name__,'error':str(e)})
    raise
