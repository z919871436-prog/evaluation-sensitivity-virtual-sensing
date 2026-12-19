"""Post-score computations from the selector-ablation implementation."""
import numpy as np,itertools
def rankpairs(a,b):
    records=[]
    for i,j in itertools.combinations(range(5),2):
        x=np.sign(a[i]-a[j]);y=np.sign(b[i]-b[j]);d=0. if x==y else (.5 if x==0 or y==0 else 1.)
        records.append({'class_a':CLASSES[i],'class_b':CLASSES[j],'first_sign':float(x),'second_sign':float(y),'discordance':d})
    return float(np.mean([r['discordance'] for r in records])),records
def support(ids):
    # Union of short intervals using one byte per raw row; no n-by-W tensor.
    mask=np.zeros(int(ids[-1])+1,dtype=bool)
    for offset in range(4):mask[ids-offset]=True
    return np.flatnonzero(mask)
def ks(a,b):
    a=np.sort(np.asarray(a,dtype=float));b=np.sort(np.asarray(b,dtype=float));assert np.isfinite(a).all() and np.isfinite(b).all()
    value=0.
    for z in (a,b):
        for start in range(0,len(z),8192):
            x=z[start:start+8192];d=np.abs(np.searchsorted(a,x,side='right')/len(a)-np.searchsorted(b,x,side='right')/len(b));value=max(value,float(d.max()))
    return value

def raw(fid,c,df,z):
    # The caller supplies post-score data only.
    h=z['H'];f=z['F'];hr=support(h);fr=support(f);channels=[];overlaps=[]
    for name in c['predictors']:
        if name in c['numeric_predictors']:distance=ks(df[name].iloc[hr].to_numpy(float),df[name].iloc[fr].to_numpy(float));kind='KS'
        else:
            av=df[name].iloc[hr].astype(str).value_counts(normalize=True);bv=df[name].iloc[fr].astype(str).value_counts(normalize=True);keys=av.index.union(bv.index);distance=float(abs(av.reindex(keys,fill_value=0)-bv.reindex(keys,fill_value=0)).sum()/2);kind='TV'
        channels.append({'family':fid,'channel':name,'category':'B','distance_type':kind,'distance':distance,'H_unique_support_rows':len(hr),'F_unique_support_rows':len(fr)})
    hy=df[c['target']].iloc[h].to_numpy(float);fy=df[c['target']].iloc[f].to_numpy(float)
    ydist=ks(hy,fy);yshift=float((np.median(fy)-np.median(hy))/c['Q'])
    for view in ['R','C','P']:
        tr=support(z[view+'_train']);va=support(z[view+'_valid']);count=int(np.intersect1d(tr,va,assume_unique=True).size)
        overlaps.append({'family':fid,'view':view,'category':'A','intersecting_support_rows':count,'validation_support_rows':len(va),'fraction':count/len(va)})
    return dict(mean_X_distance=float(np.mean([r['distance'] for r in channels])),Y_KS=ydist,R_support_overlap=overlaps[0]['fraction'])
from design.protocol_rules import CLASSES,SEEDS
def errors(a,l,q):
    vd=[rankpairs(a[:,j],a[:,k])[0] for j,k in [(0,1),(0,2),(1,2)]]
    return dict(mean_error_change_over_Q=float(np.mean((l-a[:,1])/q)),
                C_F_rank_discordance=rankpairs(a[:,1],l)[0],
                view_rank_discordance=float(np.mean(vd)))

def saved():
    import csv
    from pathlib import Path
    from matched import aggregate,readcsv
    root=Path(__file__).resolve().parent
    t=root/'inputs'
    rows=lambda n:readcsv(t/(n+'.csv'))
    m=aggregate(rows('matched'),readcsv(root/'design/matched_jobs.csv'))
    effects={r['family']:r['delta'] for r in m}
    assert len(effects)==24
    val={(r['family'],r['model'],r['view']):float(r['fixed_native_mae']) for r in rows('views') if r['experiment']=='E1'}
    future={(r['family'],r['model'],int(r['seed'])):float(r['native_mae']) for r in rows('fixed')}
    assert len(val)==360 and len(future)==312
    overlaps={r['family']:r for r in rows('overlap') if r['view']=='R'}
    distances=rows('distances')
    reference={r['family']:r for r in rows('diagnostics')}
    result=[]
    for d in rows('design'):
        f=d['family']
        a=np.array([[val[f,m,v] for v in 'RCP'] for m in CLASSES])
        l=np.array([np.mean([future[f,m,s] for s in SEEDS[m]]) for m in CLASSES])
        o=overlaps[f]
        rec=errors(a,l,float(d['Q']))
        rec.update(M33_older_minus_recent=effects[f],
                   R_support_overlap=int(o['intersecting_support_rows'])/int(o['validation_support_rows']),
                   mean_X_distance=np.mean([float(r['distance']) for r in distances if r['family']==f]))
        for k,x in rec.items():
            np.testing.assert_allclose(x,float(reference[f][k]),rtol=1e-12,atol=1e-14)
        result.append(dict(family=f,**rec,Y_KS_saved=reference[f]['Y_KS']))
    assert len(result)==24
    dest=root/'rebuilt'
    dest.mkdir(exist_ok=True)
    with (dest/'diagnostic_checks.csv').open('w',newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print('24 families x 6 derived diagnostic checks. Y KS supplied, not reconstructed here.')

if __name__=='__main__':
    saved()
