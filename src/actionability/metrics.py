import numpy as np
from numerical import evaluate
def mae(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    if y.shape!=p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError('INVALID_PREDICTIONS')
    v=float(np.mean(np.abs(y-p)))
    if not np.isfinite(v):raise ValueError('NONFINITE_MAE')
    return v
def regret(class_losses,q):
    a=np.asarray(class_losses,dtype=np.float64)
    if a.shape!=(5,) or not np.isfinite(a).all() or (a<0).any() or not np.isfinite(q) or q<=0:raise ValueError('INVALID_REGRET_INPUT')
    oracle=float(a.min());events=[evaluate(v,oracle,q) for v in a]
    with np.errstate(all='ignore'):
        floor=float(np.float64(1e-6)*np.float64(q));den=max(oracle,floor)
        ordinary=(a-oracle)/oracle if oracle>0 else None
        norm=a/q
    # Ordinary regret is undefined at zero oracle; overflow is never clipped.
    if ordinary is not None and not np.isfinite(ordinary).all():raise ValueError('ORDINARY_REGRET_NUMERIC_RANGE_HOLD')
    if ordinary is not None and np.any(((a-oracle)>0)&(ordinary==0)):raise ValueError('ORDINARY_REGRET_UNDERFLOW_HOLD')
    if not np.isfinite(norm).all():raise ValueError('NORMALIZED_MAE_NUMERIC_RANGE_HOLD')
    return dict(oracle=oracle,floor=floor,denominator=den,
      normalized_floor=1e-6,normalized_denominator=max(events[0]['oracle_over_Q'],1e-6),
      direct_denominator_representable=bool(den>0 and np.isfinite(den)),
      floor_active=events[0]['floor_active'],stabilized=[e['stable_regret'] for e in events],
      ordinary=ordinary.tolist() if ordinary is not None else [None]*5,
      normalized_mae=norm.tolist(),normalized_excess=((a-oracle)/q).tolist(),
      native_excess=(a-oracle).tolist(),numerical_events=events)
def tail(v):
    z=np.sort(np.asarray(v,dtype=float))[::-1]
    if not len(z) or not np.isfinite(z).all():raise ValueError('INVALID_TAIL')
    h=len(z)/4;k=int(np.floor(h));a=h-k
    return float((z[:k].sum()+(a*z[k] if a else 0))/h)
def summary(b,p):
    b=np.asarray(b,dtype=float);p=np.asarray(p,dtype=float);d=b-p
    if b.shape!=p.shape or not len(d) or not np.isfinite(d).all():raise ValueError('INVALID_PAIRS')
    return dict(mean_b2=float(b.mean()),mean_prr=float(p.mean()),mean_difference=float(d.mean()),median_b2=float(np.median(b)),median_prr=float(np.median(p)),median_difference=float(np.median(d)),tail_b2=tail(b),tail_prr=tail(p),tail_difference=tail(b)-tail(p),max_b2=float(b.max()),max_prr=float(p.max()),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))
def influence(b,p):
    b=np.asarray(b);p=np.asarray(p);out=[]
    for i in range(len(b)):
        keep=np.arange(len(b))!=i;s=summary(b[keep],p[keep]);out.append(dict(removed_index=i,mean_difference=s['mean_difference'],tail_difference=s['tail_difference']))
    return out
