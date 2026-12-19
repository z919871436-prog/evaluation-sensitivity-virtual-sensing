"""Frozen Article structural eligibility. No model imports or outcome computation."""
import numpy as np

def support(endpoints):
    e=np.asarray(endpoints,dtype=np.int64)
    return np.unique((e[:,None]+np.arange(-3,1)).ravel())

def construct(time_seconds, predictor_valid, target_valid, prefix_targets, delta):
    """prefix_targets callback may retrieve calibration rows only; no F values used."""
    t=np.asarray(time_seconds,dtype=float)
    x=np.asarray(predictor_valid,dtype=bool); y=np.asarray(target_valid,dtype=bool)
    if not (len(t)==len(x)==len(y)) or len(t)<4: raise ValueError('INVALID_SCHEMA')
    if not np.isfinite(t).all() or not np.all(np.diff(t)>0): raise ValueError('INVALID_TIMESTAMPS')
    if not np.isfinite(delta) or delta<=0: raise ValueError('INVALID_CADENCE')
    pairs=np.flatnonzero(x & y)
    if len(pairs)<128: raise ValueError('INSUFFICIENT_CALIBRATION_PAIRS')
    start=int(pairs[0]); ends=pairs[(pairs>=pairs[127]) & (t[pairs]-t[start]>=127*delta)]
    if not len(ends): raise ValueError('INSUFFICIENT_CALIBRATION_SPAN')
    end=int(ends[0]); qrows=pairs[pairs<=end]
    qvalues=np.asarray(prefix_targets(qrows),dtype=float)
    if not np.isfinite(qvalues).all(): raise ValueError('INVALID_CALIBRATION_TARGET')
    quartiles=np.quantile(qvalues,[.25,.75],method='linear'); q=float(quartiles[1]-quartiles[0])
    hstart=end+1; cut=hstart+(4*(len(t)-hstart))//5
    session=np.r_[0,np.cumsum(np.diff(t)>1.5*delta)]
    idx=np.arange(3,len(t)); all_x=np.convolve(x.astype(np.int64),np.ones(4,dtype=np.int64),'valid')==4
    valid=idx[all_x & y[idx] & (session[idx]==session[idx-3])]
    h=valid[(valid-3>=hstart)&(valid<cut)]
    f=valid[valid-3>=cut]
    k=len(h)//5
    cv=h[-k:] if k else np.array([],dtype=np.int64)
    ct=h[:-k] if k else h.copy()
    forbidden=np.zeros(len(t),dtype=bool); forbidden[support(cv)]=True
    pt=ct[~forbidden[ct[:,None]+np.arange(-3,1)].any(axis=1)]
    rng=np.random.Generator(np.random.PCG64(11))
    rv=np.sort(rng.choice(h,k,replace=False)) if k else np.array([],dtype=np.int64)
    rt=h[~np.isin(h,rv)]
    span=float((t[f[-1]]-t[f[0]])/delta) if len(f) else 0.
    disjoint=len(np.intersect1d(support(h),support(f)))==0
    chrono=bool(len(h) and len(f) and t[support(h)[-1]]<t[support(f)[0]])
    reasons=[]
    if not np.isfinite(q) or q<=0: reasons.append('CALIBRATION_Q_NOT_POSITIVE')
    if min(len(ct),len(pt),len(rt))<100: reasons.append('VIEW_TRAIN_BELOW_100')
    if k<40: reasons.append('VIEW_VALIDATION_BELOW_40')
    if len(f)<64: reasons.append('F_VALID_ENDPOINTS_BELOW_64')
    if span<63: reasons.append('F_ENDPOINT_SPAN_BELOW_63_NATIVE_INTERVALS')
    if not disjoint: reasons.append('F_SUPPORT_INTERSECTS_H')
    if not chrono: reasons.append('F_NOT_STRICTLY_LATER')
    result=dict(CALIBRATION_ELIGIBLE=bool(np.isfinite(q) and q>0),Q_POSITIVE=bool(q>0),CALIBRATION_Q=q,
        CALIBRATION_START=start,CALIBRATION_END=end,CALIBRATION_N=len(qrows),H_START=hstart,F_START=cut,RAW_ROWS=len(t),
        H_VALID=bool(min(len(ct),len(pt),len(rt))>=100 and k>=40),H_VALID_ENDPOINTS=len(h),R_TRAIN=len(rt),C_TRAIN=len(ct),P_TRAIN=len(pt),VIEW_VALIDATION_ENDPOINTS=k,
        F_VALID_ENDPOINTS=len(f),F_SPAN_NATIVE_INTERVALS=span,SUPPORT_DISJOINT_F=disjoint,F_STRICTLY_LATER=chrono,
        F_VALID_SESSIONS=len(np.unique(session[f])),C_P_COINCIDENT=bool(np.array_equal(ct,pt)),
        ARTICLE_DEVELOPMENT_ELIGIBLE=not reasons,EXCLUSION_REASON_IF_ANY=';'.join(reasons))
    arrays=dict(calibration_rows=qrows,H=h,F=f,R_train=rt,R_valid=rv,C_train=ct,C_valid=cv,P_train=pt,P_valid=cv)
    return result,arrays
