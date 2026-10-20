from common import *
import subprocess,time,sys
if __name__=='__main__':
 verify_frozen()
 for stage in ['E','C','factorial','guard']:
  processes=[];logs=[]
  for kind in (['cpu','gpu'] if stage in ['E','C'] else ['cpu']):
   f=(E/'logs'/f'{stage}_{kind}_worker.log').open('a',encoding='utf8');logs.append(f)
   p=subprocess.Popen([sys.executable,'-X','utf8',str(E/'code/run.py'),stage,kind],stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);processes.append(p)
  while any(p.poll() is None for p in processes):
   if any(p.poll() not in [None,0] for p in processes):
    for p in processes:
     if p.poll() is None:p.terminate()
    raise RuntimeError(f'{stage} worker failed; failure recorded, inspect logs before identical-config retry')
   time.sleep(10)
  assert all(p.returncode==0 for p in processes)
  for f in logs:f.close()
  print('STAGE_COMPLETE',stage,flush=True)
 print('ALL_FITTING_COMPLETE',flush=True)
