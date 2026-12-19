"""Independent aggregate and identity checks. Run after reproduce.py."""
from pathlib import Path
import csv, json
import numpy as np
from diagnostics import rankpairs
from design.protocol_rules import CLASSES,SEEDS,selector,window,GRID
from numerical import evaluate

base=Path(__file__).resolve().parent
def read(name):
    with (base/(name+'.csv')).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
def same(x,y):
    np.testing.assert_allclose(float(x),float(y),rtol=1e-12,atol=1e-14)
def write(name,rows):
    with (base/'rebuilt'/(name+'.csv')).open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if not __debug__:
    raise RuntimeError('Disable optimized mode')
spec={v['family']:v for v in json.loads((base/'design/families.json').read_text(encoding='utf-8'))}
assert len(spec)==24
jobs=read('design/jobs')
assert len(set(r['run_id'] for r in jobs))==len(jobs)==12480
for g in read('design/grid'):
    m=g['model']
    assert json.loads(g['parameters_json'])==GRID[m][int(g['candidate_id'][1:])-1]
    assert json.loads(g['seeds'])==SEEDS[m]
for r in read('inputs/endpoints'):
    c=spec[r['family']]
    w=window(c['cadence_seconds']) if r['experiment']=='E2' else 4
    assert r['F_sha256']==c['F_hash'] and w==int(r['W'])
    assert r['original_F_count']==r['common_F_count']==r['evaluated_F_count']
    assert float(r['coverage'])==1
views={(r['experiment'],r['family'],r['model'],r['view']):r for r in read('inputs/views')}
assert len(views)==720
fixed={}
choices={}
disagreements=[]
ranks=[]
domains=[]
for e in ['E3','E1','E2']:
    loss=read('inputs/'+('fixed' if e=='E3' else e))
    future={(r['family'],r['model'],int(r['seed'])):float(r['native_mae']) for r in loss}
    assert len(future)==len(loss)==312
    for r in loss:
        if e=='E3':continue
        reuse=e=='E2' and spec[r['family']]['W_E2']==4
        assert r['reused']==str(reuse)
        if reuse:assert float(r['native_mae'])==fixed_seeds[r['family'],r['model'],int(r['seed'])]
    if e=='E3':fixed_seeds=future
    for f,c in spec.items():
        a=np.array([[float(views['E1' if e=='E3' else e,f,m,v]['fixed_native_mae' if e=='E3' else 'new_native_mae']) for v in 'RCP'] for m in CLASSES])
        l=np.array([np.mean([future[f,m,s] for s in SEEDS[m]]) for m in CLASSES])
        sel=dict(PRR=selector(a)[0],B2=int(a[:,1].argmin()),B3=int(a[:,2].argmin()))
        if e=='E3':
            fixed[f]=np.column_stack((a,l))
            choices[f]=sel
            continue
        matrix=np.column_stack((a,l))
        if e=='E2' and c['W_E2']==4:
            assert np.array_equal(matrix,fixed[f])
        for rule,idx in sel.items():
            before=choices[f][rule]
            status=evaluate(l[idx],l.min(),c['Q'])
            assert status['consistency_pass']
            disagreements.append(dict(experiment=e,family=f,rule=rule,fixed_choice=CLASSES[before],
                new_choice=CLASSES[idx],changed=before!=idx,floor_active=status['floor_active']))
        for j,v in enumerate('RCPF'):
            ranks.append(dict(experiment=e,family=f,comparison=v+'_fixed_vs_new',
                discordance=rankpairs(fixed[f][:,j],matrix[:,j])[0]))
    for tag in ([e,'E2_short'] if e=='E2' else [e]):
        records=read('inputs/'+e+'_family_results')
        if tag=='E2_short':
            records=[r for r in records if spec[r['family']]['W_E2']<4]
        for r in read('inputs/'+tag+'_domains'):
            k=r['contrast']
            xs=np.array([float(v[k]) for v in records])
            ids=[i for i,v in enumerate(records) if v['domain']==r['domain']]
            y=xs[ids]
            assert len(y)==int(r['N'])
            vals=dict(mean=y.mean(),median=np.median(y),minimum=y.min(),maximum=y.max(),leave_domain_out_mean=np.delete(xs,ids).mean())
            for key,val in vals.items():
                same(val,r[key] if key in r else r[key[:3]])
            domains.append(dict(population=tag,contrast=k,domain=r['domain'],N=len(y),**vals))
for name,rr in [('rank_changes',ranks),('disagreements',disagreements)]:
    ref=read('inputs/'+name)
    assert len(rr)==len(ref)
    for got,old in zip(rr,ref):
        for k,v in got.items():
            if k=='discordance':same(v,old[k])
            else:assert str(v)==old[k],(name,k,v,old[k])
    write(name,rr)
write('domains',domains)
for f in (base/'reference').glob('*.csv'):
    a=read('rebuilt/'+f.stem)
    b=read('reference/'+f.stem)
    assert len(a)==len(b) and set(a[0])==set(b[0])
    for x,y in zip(a,b):
        for k in x:
            if x[k]==y[k]:continue
            if k in ('N','positive','zero','negative','valid'):raise ValueError(k)
            same(x[k],y[k])
print(len(domains),'domain summaries,',len(ranks),'rank comparisons,',len(disagreements),'selector comparisons checked')

validation=read('inputs/E1_validation')
assert len(validation)==936
for (e,f,m,v),r in views.items():
    if e!='E1':
        continue
    selected=[x for x in validation if (x['family'],x['model'],x['view'])==(f,m,v)]
    assert sorted(int(x['seed']) for x in selected)==SEEDS[m]
    for field,target in [('fixed_native','fixed_native_mae'),('tuned_native','new_native_mae')]:
        same(np.mean([float(x[field]) for x in selected]),r[target])
span=read('inputs/E2_span')
assert len(span)==192
for r in span:
    c=spec[r['family']]
    key=r['split'].replace('_train','')
    assert r['endpoints_sha256']==(c['F_hash'] if key=='F' else c['endpoint_hashes'][key])
    w=c['W_E2']
    assert w==int(r['W_policy'])
    same((w-1)*c['cadence_seconds'],r['policy_nominal_s'])
    if w==1:
        same(r['policy_max_s'],0)
print(len(validation),'validation seed rows and',len(span),'window support records checked')

