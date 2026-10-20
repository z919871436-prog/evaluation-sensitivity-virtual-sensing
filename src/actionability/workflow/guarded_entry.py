"""Child-process write confinement; no launch approval generated here."""
from pathlib import Path
import sys,runpy,os
from continuation_control import load_roots,authorize_launch,install_write_guard,need,route_runtime_temp
c=load_roots();target=Path(sys.argv[1]).resolve()
need(target.parent==Path(__file__).resolve().parent,'UNKNOWN_CHILD_SCRIPT')
if os.environ.get('M15AR3_MODE')=='preparation_qa':
 need(target.name=='prepare_family.py' and len(sys.argv)==4 and sys.argv[-1]=='views','QA_FITTING_OR_FUTURE_ACCESS_FORBIDDEN')
 install_write_guard([c['PREPARATION_QA_ROOT']])
 route_runtime_temp(c['PREPARATION_QA_ROOT'])
else:
 need(target.name in ['prepare_family.py','worker.py','orchestrator.py'],'UNKNOWN_EXECUTION_CHILD')
 authorize_launch(c)
 route_runtime_temp(c['NEW_CONTINUATION_OUTPUT_ROOT'])
sys.argv=sys.argv[1:]
runpy.run_path(str(target),run_name='__main__')
