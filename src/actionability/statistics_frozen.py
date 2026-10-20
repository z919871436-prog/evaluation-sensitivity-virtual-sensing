"""Frozen paired family bootstrap; never fits models."""
import numpy as np
from metrics import summary
def bootstrap(b,p,domains=None):
    b=np.asarray(b);p=np.asarray(p);n=len(b)
    rng=np.random.Generator(np.random.PCG64(20261014 if domains is None else 20261015))
    draws=[]
    for _ in range(10000):
        if domains is None:ix=rng.integers(0,n,n)
        else:
            dom=np.asarray(domains)
            ix=np.concatenate([rng.choice(np.flatnonzero(dom==d),sum(dom==d),replace=True) for d in sorted(set(dom))])
        s=summary(b[ix],p[ix]);draws.append([s['mean_difference'],s['median_difference'],s['tail_difference']])
    return np.array(draws),{key:np.quantile(np.array(draws)[:,j],[.025,.975],method='linear').tolist() for j,key in enumerate(['mean_difference','median_difference','tail_difference'])}
