from pathlib import Path
import hashlib,json,os
from datetime import datetime,timezone
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(1048576),b''):h.update(c)
    return h.hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write_json(path,obj):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def commit(path,files,metadata=None):
    p=Path(path)
    if p.exists():raise RuntimeError('COMMIT_ALREADY_EXISTS')
    obj={'timestamp':now(),'files':{str(Path(f).resolve()):sha(f) for f in files},'metadata':metadata or {}}
    write_json(p,obj);return sha(p)
def verify(path):
    obj=json.loads(Path(path).read_text())
    for f,h in obj['files'].items():
        if sha(f)!=h:raise RuntimeError('COMMIT_HASH_MISMATCH')
    return obj
