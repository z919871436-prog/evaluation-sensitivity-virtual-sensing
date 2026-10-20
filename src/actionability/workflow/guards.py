import numpy as np
from decision import aggregate
def class_matrix(records_by_view,claimed):
    expected=np.array([aggregate(records_by_view[v])[0] for v in ['R','C','P']]).T
    if not np.array_equal(expected,np.asarray(claimed)):raise ValueError('CLASS_MEAN_PROVENANCE_MISMATCH')
    return expected
def oracle(records,claimed):
    expected=float(aggregate(records)[0].min())
    if claimed!=expected:raise ValueError('BEST_SEED_ORACLE_FORBIDDEN')
    return expected
def task(candidate,frozen):
    if candidate!=frozen or candidate['target'] in candidate['predictors']:raise ValueError('TASK_CHANGE_OR_TARGET_LEAKAGE')
def population(current,frozen):
    if current!=frozen or len(current)!=24:raise ValueError('POST_HOC_POPULATION_CHANGE')
