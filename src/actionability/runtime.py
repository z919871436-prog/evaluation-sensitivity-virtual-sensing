import subprocess,time,os
from pathlib import Path
import psutil
class ResourceFailure(RuntimeError):pass
def bounded(command,seconds=3600,memory=16*1024**3):
    start=time.monotonic();p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
    peak=0
    while p.poll() is None:
        try:
            proc=psutil.Process(p.pid);rss=proc.memory_info().rss+sum(c.memory_info().rss for c in proc.children(recursive=True));peak=max(peak,rss)
            if rss>memory or time.monotonic()-start>seconds:
                for child in proc.children(recursive=True):child.kill()
                p.kill();p.communicate();raise ResourceFailure('MEMORY_CAP' if rss>memory else 'TIME_CAP')
        except psutil.NoSuchProcess:pass
        time.sleep(.05)
    out,err=p.communicate()
    return dict(returncode=p.returncode,stdout=out,stderr=err,seconds=time.monotonic()-start,peak_rss_bytes=peak)
def retry_identical(function,technical_exception):
    try:return function(),dict(RETRY_USED=False,FIRST_ATTEMPT_STATUS='PASS',RETRY_STATUS='NOT_USED')
    except technical_exception:
        return function(),dict(RETRY_USED=True,FIRST_ATTEMPT_STATUS='TECHNICAL_FAILURE',RETRY_STATUS='PASS')
