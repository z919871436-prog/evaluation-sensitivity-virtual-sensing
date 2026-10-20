"""Clean destination and an explicit future launch authorization barrier."""
from pathlib import Path
import json
import os
from continuation_control import load_roots, authorize_launch, authorize_preparation
ROOTS=load_roots()
BASE=Path(ROOTS['AUTHORITY_ROOT'])
SOURCE_ROOT=Path(ROOTS['SOURCE_ROOT'])
OUTPUT=Path(ROOTS['PREPARATION_QA_ROOT'] if os.environ.get('M15AR3_MODE')=='preparation_qa' else ROOTS['NEW_CONTINUATION_OUTPUT_ROOT'])
IMPLEMENTATION_VERSION='M15AR4_IMPLEMENTATION_v5'
VERSION='M15A1_IMPLEMENTATION_v2'
def runtime_versions():
 import sys,importlib.metadata as md
 return {'Python':'.'.join(map(str,sys.version_info[:3])),**{p:md.version(p) for p in ['numpy','pandas','scipy','scikit-learn','torch']}}
def verify_runtime(expected):
 if runtime_versions()!=expected:raise RuntimeError('FROZEN_RUNTIME_VERSION_MISMATCH')
def require_authorization():
 return authorize_launch(ROOTS)

def require_preparation_authorization(fid,phase):
 return authorize_preparation(ROOTS,fid,phase)

def planned_fits(families):
 from decision import CLASSES,SEEDS
 return [dict(fit_id=f'{VERSION}_{f}_{v}_{m}_{s}',family=f,phase=v,model=m,seed=s,status='NOT_STARTED',completed=False,reused=False)
  for f in sorted(families) for v in ['R','C','P','H'] for m in CLASSES for s in SEEDS[m]]
