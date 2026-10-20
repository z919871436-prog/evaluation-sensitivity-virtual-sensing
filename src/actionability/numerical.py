"""One authoritative float64 metric; direct form is diagnostic only.

No Decimal/high-precision arithmetic is used in real scoring. Synthetic
reference certification is mandatory before real execution via the lock.
"""
import numpy as np
EPS=np.finfo(np.float64).eps
RTOL=np.float64(1e-12)
ATOL=np.float64(64*EPS)
FLOOR=np.float64(1e-6)
STATUSES=('PASS_BOTH_SAFE','PASS_EXACT_ZERO','PASS_FLOOR_ACTIVE',
 'DIRECT_CHECK_NOT_APPLICABLE_NUMERIC_RANGE','FAIL_STABLE_NONFINITE',
 'FAIL_INVALID_Q','FAIL_BOTH_SAFE_DISAGREE','FAIL_REFERENCE_DISAGREE',
 'FAIL_UNKNOWN_NUMERIC_STATE')
class NumericalFailure(ValueError):
 def __init__(self,row):
  self.row=row
  super().__init__(row['status'])
def consistency(a,b):
 a=np.float64(a);b=np.float64(b)
 if not np.isfinite(a) or not np.isfinite(b):raise ValueError('UNSAFE_CONSISTENCY_INPUT')
 delta=abs(a-b);tolerance=max(ATOL,RTOL*max(abs(a),abs(b)))
 scale=max(abs(a),abs(b))
 return bool(delta<=tolerance),float(delta),float(delta/scale) if scale else 0.,float(tolerance)
def _range_reference(excess,q):
 """Independent float64 exponent/mantissa check for floor-active range cases.

Direct floor underflow can matter only at extremely small Q. For a
floor-active case, including zero or tiny positive oracle, compare the ratio
formed from exponent/mantissa decomposition with the stable path. This
float64 reference branch is certified against Decimal in QA; it is not
high-precision real scoring.
 """
 if excess==0:return np.float64(0)
 em,ee=np.frexp(excess);qm,qe=np.frexp(q)
 with np.errstate(all='raise'):
  return np.float64(np.ldexp(em/qm,int(ee-qe))/FLOOR)
def evaluate(loss,oracle,q):
 loss=np.float64(loss);oracle=np.float64(oracle);q=np.float64(q)
 row=dict(Q=float(q),L_class=float(loss),L_oracle=float(oracle),oracle_over_Q=None,
  floor_active=None,stable_regret=None,direct_regret_if_applicable=None,
  direct_check_status=None,absolute_difference=None,relative_difference=None,
  tolerance=None,consistency_pass=False,status=None,stable_reference_check=None)
 def fail(code):
  row['status']=code
  if code=='FAIL_STABLE_NONFINITE':row['direct_check_status']='STABLE_PATH_INVALID'
  for key,value in row.items():
   if isinstance(value,float) and not np.isfinite(value):row[key]=str(value)
  raise NumericalFailure(row)
 if not np.isfinite(q) or q<=0:fail('FAIL_INVALID_Q')
 if not np.isfinite(loss) or not np.isfinite(oracle) or oracle<0 or loss<oracle:
  fail('FAIL_UNKNOWN_NUMERIC_STATE')
 try:
  with np.errstate(all='raise'):
   excess=loss-oracle;oq=oracle/q;scaled_excess=excess/q
   stable=np.float64(scaled_excess/max(oq,FLOOR))
  if not np.isfinite(stable) or stable<0:fail('FAIL_STABLE_NONFINITE')
  if excess==0 and stable!=0:fail('FAIL_UNKNOWN_NUMERIC_STATE')
 except FloatingPointError:fail('FAIL_STABLE_NONFINITE')
 row.update(oracle_over_Q=float(oq),floor_active=bool(oq<FLOOR),stable_regret=float(stable))
 unsafe=False;direct=None
 try:
  with np.errstate(all='raise'):
   floor=FLOOR*q;den=max(oracle,floor)
   direct=np.float64(excess/den)
  if den<=0 or not np.isfinite(direct):unsafe=True
 except FloatingPointError:
  # If only the inactive floor product is unsafe, oracle can still safely
  # determine the direct denominator. This is not a direct-path failure.
  if oracle>0 and oq>=FLOOR:
   try:
    with np.errstate(all='raise'):direct=np.float64(excess/oracle)
    unsafe=not np.isfinite(direct)
   except FloatingPointError:unsafe=True
  else:unsafe=True
 if unsafe:
  row['direct_check_status']='DIRECT_NUMERIC_RANGE_NOT_APPLICABLE'
  # Admissible finite nonnegative inputs rule out direct subtraction/floor
  # overflow; safe stable / unsafe direct is the floor-active underflow
  # branch. Unknown range states must not be accepted.
  if oq>=FLOOR:fail('FAIL_UNKNOWN_NUMERIC_STATE')
  try:
   ref=_range_reference(excess,q)
   passed,delta,relative,tol=consistency(stable,ref)
  except (FloatingPointError,ValueError):fail('FAIL_REFERENCE_DISAGREE')
  row['stable_reference_check']=dict(kind='float64_frexp_ldexp; Decimal-certified synthetic branch',passed=passed,absolute_difference=delta,tolerance=tol)
  if not passed:fail('FAIL_REFERENCE_DISAGREE')
  row.update(status='DIRECT_CHECK_NOT_APPLICABLE_NUMERIC_RANGE',consistency_pass=True)
  return row
 passed,delta,relative,tol=consistency(stable,direct)
 row.update(direct_regret_if_applicable=float(direct),direct_check_status='BOTH_SAFE_FINITE',
  absolute_difference=delta,relative_difference=relative,tolerance=tol,consistency_pass=passed)
 if not passed:
  row['direct_check_status']='BOTH_SAFE_BUT_DISAGREE';fail('FAIL_BOTH_SAFE_DISAGREE')
 if excess==0:
  if direct!=0:fail('FAIL_UNKNOWN_NUMERIC_STATE')
  row['status']='PASS_EXACT_ZERO'
 else:row['status']='PASS_FLOOR_ACTIVE' if oq<FLOOR else 'PASS_BOTH_SAFE'
 return row
