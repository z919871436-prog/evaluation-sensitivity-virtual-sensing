"""Frozen outcome-only audit. No estimator fitting or descriptor analysis."""
from pathlib import Path
from itertools import combinations, product
import hashlib, json, re, sys, platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1]; O=R/'21_M05_Outcome_Gates'; D=R/'22_M05_Decision'; E=R/'23_M05_Evidence'
for p in [O,D,E]: p.mkdir(exist_ok=True)
MODELS=['Ridge','RF','LSTM']; PAIRS=list(combinations(MODELS,2)); PN=[a+'_vs_'+b for a,b in PAIRS]; PARTS=[11,23,37]
IDS='F001 F002 F003 F006 F007 F010 F019 F021 F023 F024 F025 F031 F037 F040 F049 F058 F059 N001 N003 N004 N005 N006 N007 N008'.split()
START=datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def read(p): return pd.read_csv(R/p,float_precision='round_trip')
def save(x,name,folder=O):
    (x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)).to_csv(folder/name,index=False,float_format='%.17g')
def mdtable(frame):
    cols=frame.columns.tolist()
    return '| '+' | '.join(cols)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'+'\n'.join('| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in row)+' |' for row in frame.itertuples(index=False,name=None))
def signs(v,tol): return np.array([0 if abs(v[i]-v[j])<=tol else int(np.sign(v[i]-v[j])) for i,j in combinations(range(3),2)])
def info(v,tol):
    order=np.argsort(v,kind='stable'); co=[MODELS[i] for i in range(3) if v[i]-min(v)<=tol]
    unique=co[0] if len(co)==1 else ''
    runners=[MODELS[i] for i in range(3) if MODELS[i] not in co and v[i]-min(v[j] for j in range(3) if MODELS[j] not in co)<=tol] if len(co)<3 else []
    return dict(ordered_model_list=';'.join(MODELS[i] for i in order),co_best_set=';'.join(co),unique_winner=unique,runner_up_set=';'.join(runners),winner_margin=float(v[order[1]]-v[order[0]]),tie_tolerance=tol,**{m+'_MAE':v[i] for i,m in enumerate(MODELS)},**{name+'_difference':v[MODELS.index(a)]-v[MODELS.index(b)] for name,(a,b) in zip(PN,PAIRS)},**{name+'_order':int(s) for name,s in zip(PN,signs(v,tol))})
def rankgate(dist,domains):
    changed=dist>0; counts=pd.Series(domains[changed]).value_counts(); n=len(dist)
    return dict(N=n,zero=int((~changed).sum()),nonzero=int(changed.sum()),changed_domains=len(counts),domains_with_3=int((counts>=3).sum()),largest_changed_domain_share=float(counts.max()/changed.sum()) if changed.any() else np.nan,count_pass=n>=25,zero_pass=int((~changed).sum())>=8,nonzero_pass=int(changed.sum())>=8,domain_pass=int((counts>=3).sum())>=2,concentration_pass=bool(changed.any() and counts.max()/changed.sum()<=.75))
def noncount(g): return all(g[k] for k in ['zero_pass','nonzero_pass','domain_pass','concentration_pass'])
def main():
    assert not (O/'M05_FAMILY_RANKING_INSTABILITY.csv').exists(), 'Do not overwrite prior outcome audit'
    
    hrows=[]
    for manifest in ['17_M04A_Outcomes/M04A_RESULT_HASH_MANIFEST.txt','19_M04B_Prediction/M04B_RESULT_HASH_MANIFEST.txt']:
        for line in (R/manifest).read_text(encoding='utf-8-sig').splitlines():
            m=re.match(r'^([a-f0-9]{64})  (.+)$',line)
            if m:
                expected,rel=m.groups(); actual=sha(R/rel)
                hrows.append(dict(path=rel,expected=expected,actual=actual,match=expected==actual,authority=manifest))
    for row in read('19_M04A_Execution/frozen_input_hashes.csv').itertuples():
        actual=sha(R/row.path); hrows.append(dict(path=row.path,expected=row.sha256,actual=actual,match=actual==row.sha256,authority='M04A frozen inputs'))
    save(hrows,'M05_INPUT_HASH_AUDIT.csv',E); assert all(x['match'] for x in hrows)
    meta=read('17_M04A_Outcomes/M04A_STAGE1_META_DATASET.csv').set_index('family_id').loc[IDS]
    assert meta.index.is_unique and len(meta)==24
    fits=read('17_M04A_Outcomes/M04A_FIT_LEVEL_METRICS.csv'); fits=fits[fits.protocol.eq('E')]
    expected=set((f,a,p,m,s) for f,a,p,m in product(IDS,['random','chronological'],PARTS,MODELS) for s in ([0] if m=='Ridge' else [101,203,307]))
    actual=list(fits[['family_id','arm','partition_seed','model','fitting_seed']].itertuples(index=False,name=None))
    assert set(actual)==expected and len(actual)==len(expected)==1008
    assert fits.fit_status.eq('FIT_SUCCESS').all() and np.isfinite(fits.MAE).all()
    part=fits.groupby(['family_id','arm','partition_seed','model'],sort=True).MAE.mean().rename('seed_mean_MAE').reset_index()
    fam=part.groupby(['family_id','arm','model'],sort=True).seed_mean_MAE.mean().rename('MAE').reset_index()
    save(part,'M05_SEED_AGGREGATED_MAE.csv',E); save(fam,'M05_FAMILY_ARM_MAE.csv',E)
    old=read('17_M04A_Outcomes/M04A_E_MODEL_CONTRASTS.csv').set_index(['family_id','model'])
    for f,m in product(IDS,MODELS):
        g=fam[fam.family_id.eq(f)&fam.model.eq(m)].set_index('arm').MAE
        assert np.allclose([g['random'],g['chronological']],[old.loc[(f,m),'mean_MAE_arm0'],old.loc[(f,m),'mean_MAE_arm1']],rtol=1e-12,atol=1e-12)
    pre=dict(timestamp=START,hash_entries=len(hrows),all_match=True,E_fit_rows=1008,population=IDS,script_sha256=sha(Path(__file__)),lock_sha256=sha(E/'IMPLEMENTATION_NOTES.md'))
    (E/'M05_PREFLIGHT.json').write_text(json.dumps(pre,indent=2),encoding='utf-8')
    def values(table,f,a,p=None):
        g=table[table.family_id.eq(f)&table.arm.eq(a)]
        if p is not None: g=g[g.partition_seed.eq(p)]
        col='seed_mean_MAE' if p is not None else 'MAE'
        return g.set_index('model').loc[MODELS,col].to_numpy()
    rankings=[]; instability=[]; winners=[]; stability=[]; change_part=[]
    for f in IDS:
        q=float(meta.loc[f,'prefix_IQR']); tol=1e-6*q; assert q>0
        rand=values(fam,f,'random'); chron=values(fam,f,'chronological')
        pairdist=abs(signs(rand,tol)-signs(chron,tol))/2
        dist=pairdist.mean(); wi=info(chron,tol); pr=[]; sets=[]; pw=[]
        for p in PARTS:
            rv=values(part,f,'random',p); cv=values(part,f,'chronological',p)
            pdist=abs(signs(rv,tol)-signs(cv,tol))/2
            pr.append(bool(pdist.mean()>0)); sets.append(';'.join(PN[j] for j in range(3) if pdist[j]>0)); pw.append(info(cv,tol)['unique_winner'])
            for arm,v in [('random',rv),('chronological',cv)]: rankings.append(dict(family_id=f,partition_seed=p,arm=arm,domain_group=meta.loc[f,'domain_group'],quality_tier=meta.loc[f,'quality_tier'],**info(v,tol)))
            change_part.append(dict(family_id=f,partition_seed=p,distance=pdist.mean(),changed=bool(pdist.mean()>0),changed_pairs=sets[-1],chronological_unique_winner=pw[-1],**{name+'_distance':pdist[j] for j,name in enumerate(PN)}))
        matches=sum(bool(wi['unique_winner']) and w==wi['unique_winner'] for w in pw)
        modal=max([pw.count(m) for m in MODELS]); stable=matches>=2
        instability.append(dict(family_id=f,domain_group=meta.loc[f,'domain_group'],quality_tier=meta.loc[f,'quality_tier'],normalized_Kendall_distance=dist,change_category='unchanged' if dist==0 else ('full reversal' if dist==1 else 'partial change'),nonzero=bool(dist>0),partitions_with_change=sum(pr),change_p11=pr[0],change_p23=pr[1],change_p37=pr[2],same_changed_pair_set_all_partitions=len(set(sets))==1,same_unique_chronological_winner_all_partitions=len(set(pw))==1 and bool(pw[0]),**{name+'_distance':pairdist[j] for j,name in enumerate(PN)},random_co_best=info(rand,tol)['co_best_set'],chronological_co_best=wi['co_best_set']))
        winners.append(dict(family_id=f,domain_group=meta.loc[f,'domain_group'],quality_tier=meta.loc[f,'quality_tier'],prefix_IQR=q,oracle_MAE=min(chron),**wi))
        stability.append(dict(family_id=f,family_unique_winner=wi['unique_winner'],partition_11_winner=pw[0],partition_23_winner=pw[1],partition_37_winner=pw[2],matching_family_winner_partitions=matches,modal_unique_winner_partition_count=modal,stable_unique_winner=stable,three_of_three=matches==3,two_of_three=matches==2,unstable_or_tied=not stable))
    rank=pd.DataFrame(instability); win=pd.DataFrame(winners); stab=pd.DataFrame(stability)
    save(rankings,'M05_E_PARTITION_RANKINGS.csv'); save(rank,'M05_FAMILY_RANKING_INSTABILITY.csv'); save(win,'M05_CHRONOLOGICAL_WINNERS.csv'); save(stab,'M05_WINNER_PARTITION_STABILITY.csv'); save(change_part,'M05_PARTITION_CHANGE_DETAIL.csv',E)
    domainrows=[]
    for domain,g in rank.groupby('domain_group'):
        x=g.normalized_Kendall_distance
        domainrows.append(dict(domain_group=domain,N=len(g),zero=int((x==0).sum()),nonzero=int((x>0).sum()),proportion_nonzero=float((x>0).mean()),full_reversals=int((x==1).sum()),partial_changes=int(((x>0)&(x<1)).sum()),median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75),minimum=x.min(),maximum=x.max()))
    save(domainrows,'M05_RANKING_DOMAIN_DISTRIBUTION.csv')
    distance=rank.normalized_Kendall_distance.to_numpy(); domains=rank.domain_group.to_numpy(); base=rankgate(distance,domains)
    infl=[]
    for i,f in enumerate(IDS):
        g=rankgate(np.delete(distance,i),np.delete(domains,i)); infl.append(dict(removed_family=f,**g,noncount_pass=noncount(g),full_gate_pass=g['count_pass'] and noncount(g)))
    save(infl,'M05_RANKING_FAMILY_INFLUENCE.csv')
    pairrows=[]; pairmat=rank[[p+'_distance' for p in PN]].to_numpy(); crossed=[]
    for j,p in enumerate(PN):
        reduced=np.delete(pairmat,j,axis=1).mean(axis=1); g=rankgate(reduced,domains)
        pairrows.append(dict(removed_pair=p,pair_changed_families=int((pairmat[:,j]>0).sum()),pair_distance_sum=pairmat[:,j].sum(),fraction_total_pair_distance=pairmat[:,j].sum()/pairmat.sum() if pairmat.sum()>0 else np.nan,changed_family_ids=';'.join(rank.loc[pairmat[:,j]>0,'family_id']),**g,noncount_pass=noncount(g),full_gate_pass=g['count_pass'] and noncount(g)))
        for i,f in enumerate(IDS):
            cg=rankgate(np.delete(reduced,i),np.delete(domains,i)); crossed.append(dict(removed_pair=p,removed_family=f,**cg,noncount_pass=noncount(cg)))
    save(pairrows,'M05_RANKING_MODEL_PAIR_AUDIT.csv'); save(crossed,'M05_RANKING_CROSSED_DELETIONS.csv',E)
    overlap=[]
    for a,b in combinations(range(3),2): overlap.append(dict(pair_a=PN[a],pair_b=PN[b],families_both_changed=int(((pairmat[:,a]>0)&(pairmat[:,b]>0)).sum())))
    save(overlap,'M05_PAIR_CHANGE_OVERLAP.csv',E)
    def classgate(frame):
        unique=frame[frame.unique_winner.ne('')]; counts=unique.unique_winner.value_counts(); ds=unique.groupby('unique_winner').domain_group.nunique()
        return dict(N=len(frame),unique_N=len(unique),classes=len(counts),classes_at_least_6=int((counts>=6).sum()),two_classes_supported=int((counts>=6).sum())>=2,all_observed_classes_supported=bool(len(counts)>0 and (counts>=6).all() and (ds>=2).all()),maximum_share=counts.max()/len(unique) if len(unique) else np.nan,not_dominant=bool(len(unique)>0 and counts.max()/len(unique)<=.75))
    cl=classgate(win); distr=[]; support=[]
    for scope,column in [('ALL',None),('DOMAIN','domain_group'),('QUALITY','quality_tier')]:
        groups=[('ALL',win)] if column is None else list(win.groupby(column))
        for label,g in groups:
            n_unique=int(g.unique_winner.ne('').sum())
            for m in MODELS:
                count=int(g.unique_winner.eq(m).sum()); distr.append(dict(scope=scope,group=label,model=m,winner_count=count,total_family_N=len(g),unique_winner_N=n_unique,percent_all_families=100*count/len(g),percent_unique_winners=100*count/n_unique if n_unique else np.nan))
            distr.append(dict(scope=scope,group=label,model='CO_BEST_TIE_NO_UNIQUE_LABEL',winner_count=len(g)-n_unique,total_family_N=len(g),unique_winner_N=n_unique,percent_all_families=100*(len(g)-n_unique)/len(g),percent_unique_winners=np.nan))
    for m in MODELS:
        g=win[win.unique_winner.eq(m)]; support.append(dict(model=m,unique_families=len(g),domains=g.domain_group.nunique(),domain_labels=';'.join(sorted(g.domain_group.unique())),family_ids=';'.join(g.family_id),class_eligible=len(g)>=6 and g.domain_group.nunique()>=2))
    save(distr,'M05_WINNER_DISTRIBUTION.csv'); save(support,'M05_WINNER_DOMAIN_SUPPORT.csv')
    wi_infl=[]
    for f in IDS: wi_infl.append(dict(removed_family=f,**classgate(win[win.family_id.ne(f)])))
    save(wi_infl,'M05_WINNER_CLASS_FAMILY_INFLUENCE.csv',E)
    allclasses=all(r['class_eligible'] for r in support)
    baselines=[]; regrets=[]
    w=win.set_index('family_id'); mat=w[[m+'_MAE' for m in MODELS]].to_numpy(); q=w.prefix_IQR.to_numpy()
    for i,f in enumerate(IDS):
        train=np.arange(24)!=i; trainw=win.loc[train,'unique_winner']
        counts=np.array([sum(trainw==m) for m in MODELS]); norm=(mat[train]/q[train,None]).mean(axis=0)
        for method,j,scores in [('MODE_UNIQUE_WINNER',int(np.argmax(counts)),counts),('MIN_MEAN_NORMALIZED_MAE',int(np.argmin(norm)),norm),('UNIFORM_RANDOM',None,np.repeat(1/3,3))]:
            eligible=method!='UNIFORM_RANDOM' or allclasses
            selected=MODELS[j] if j is not None else 'UNIFORM_EXPECTATION'
            loss=mat[i,j] if j is not None else mat[i].mean()
            oracle=mat[i].min(); excess=loss-oracle; defined=oracle>1e-6*q[i]
            baselines.append(dict(family_id=f,baseline=method,eligible=eligible,status='EVALUATED' if eligible else 'NOT EVALUATED — ALL THREE CLASSES NOT ELIGIBLE',selected_model=selected if eligible else '',training_family_ids=';'.join(np.array(IDS)[train]),training_N=23,**{m+'_training_score':scores[k] if eligible else np.nan for k,m in enumerate(MODELS)},heldout_default_MAE=loss if eligible else np.nan,oracle_MAE=oracle))
            if eligible: regrets.append(dict(family_id=f,baseline=method,selected_model=selected,domain_group=w.loc[f,'domain_group'],default_MAE=loss,oracle_MAE=oracle,oracle_zero_guard=1e-6*q[i],regret_defined=defined,regret=excess/oracle if defined else np.nan,normalized_excess_MAE=excess/q[i],native_excess_MAE=excess,positive_excess=excess>0))
    save(baselines,'M05_DEFAULT_MODEL_BASELINES.csv'); reg=pd.DataFrame(regrets); save(reg,'M05_DEFAULT_REGRET.csv')
    idx=np.random.Generator(np.random.PCG64(20261006)).integers(0,24,size=(10000,24)); np.savez_compressed(E/'M05_BOOTSTRAP_INDICES.npz',indices=idx,family_ids=np.array(IDS))
    un=[]; draws=[]; regdomain=[]
    for method,g in reg.groupby('baseline',sort=True):
        g=g.set_index('family_id').loc[IDS].reset_index(); x=g.regret.to_numpy(); complete=np.isfinite(x).all()
        means=x[idx].mean(axis=1); valid=means[np.isfinite(means)]; low,hi=np.quantile(valid,[.025,.975]) if len(valid) else [np.nan,np.nan]
        mean=x.mean() if complete else np.nan; med=np.median(x) if complete else np.nan
        nd=g.loc[g.positive_excess,'domain_group'].nunique()
        un.append(dict(baseline=method,N=24,defined_regrets=int(np.isfinite(x).sum()),mean_regret=mean,median_regret=med,CI_lower=low,CI_upper=hi,valid_bootstrap_draws=len(valid),bootstrap_draws=10000,seed=20261006,proportion_positive=float((x>0).sum()/24),proportion_zero=float((x==0).sum()/24),maximum_regret=np.max(x) if complete else np.nan,positive_excess_domains=nd,mean_lower_positive=bool(complete and low>0),median_at_least_5_percent=bool(complete and med>=.05),two_domains_positive_excess=nd>=2,opportunity_pass=bool(complete and low>0 and med>=.05 and nd>=2),uncertainty='Conditional fixed cross-fitted losses; family tuples paired; no default reselection.'))
        draws.extend(dict(baseline=method,draw=k,mean_regret=v) for k,v in enumerate(means))
        for domain,h in g.groupby('domain_group'): regdomain.append(dict(baseline=method,domain_group=domain,N=len(h),mean_regret=h.regret.mean() if h.regret.notna().all() else np.nan,median_regret=h.regret.median() if h.regret.notna().all() else np.nan,positive_excess_families=int(h.positive_excess.sum()),zero_excess_families=int((h.native_excess_MAE==0).sum())))
    save(un,'M05_REGRET_UNCERTAINTY.csv'); save(draws,'M05_REGRET_BOOTSTRAP_DRAWS.csv',E); save(regdomain,'M05_REGRET_DOMAIN_DISTRIBUTION.csv',E)
    report(rank,win,stab,base,infl,pairrows,cl,support,un,baselines,hrows,pre)

def report(rank,win,stab,base,infl,pairrows,cl,support,un,baselines,hrows,pre):
    gates2=[]; gates3=[]
    def add(target,cid,requirement,result,passed,file,count=False,notes='',unknown=False):
        target.append(dict(criterion_id=cid,frozen_requirement=requirement,observed_result=str(result),PASS=bool(passed and not unknown),FAIL=bool(not passed and not unknown),INCONCLUSIVE=unknown,count_related=count,evidence_file=file,notes=notes))
    add(gates2,'S2.1','At least 25 complete families',24,False,'M05_FAMILY_RANKING_INSTABILITY.csv',True)
    for cid,req,key,passkey in [('S2.2','At least 8 zero-distance families','zero','zero_pass'),('S2.3','At least 8 nonzero-distance families','nonzero','nonzero_pass'),('S2.4','At least two domains with >=3 changed families','domains_with_3','domain_pass'),('S2.5','No domain >75% of changed families','largest_changed_domain_share','concentration_pass')]: add(gates2,cid,req,base[key],base[passkey],'M05_RANKING_DOMAIN_DISTRIBUTION.csv')
    for cid,label,rows,file in [('S2.6','single-family',infl,'M05_RANKING_FAMILY_INFLUENCE.csv'),('S2.7','single-model-pair',pairrows,'M05_RANKING_MODEL_PAIR_AUDIT.csv')]:
        add(gates2,cid+'a','Full gate survives every '+label+' deletion',f"{sum(r['full_gate_pass'] for r in rows)}/{len(rows)} pass",all(r['full_gate_pass'] for r in rows),file,True,'Includes unchanged >=25 requirement; separate non-count check below.')
        add(gates2,cid+'b','Non-count gate survives every '+label+' deletion',f"{sum(r['noncount_pass'] for r in rows)}/{len(rows)} pass",all(r['noncount_pass'] for r in rows),file)
    add(gates3,'S3.1','At least 25 complete families',24,False,'M05_CHRONOLOGICAL_WINNERS.csv',True)
    add(gates3,'S3.2','At least two unique-winner classes with >=6 families',cl['classes_at_least_6'],cl['two_classes_supported'],'M05_WINNER_DOMAIN_SUPPORT.csv')
    add(gates3,'S3.3','Every modeled winner class >=6 families and >=2 domains','; '.join(f"{r['model']}: {r['unique_families']} families/{r['domains']} domains" for r in support),cl['all_observed_classes_supported'],'M05_WINNER_DOMAIN_SUPPORT.csv',notes='All observed unique classes retained; no post-outcome minority exclusion.')
    add(gates3,'S3.4','No class >75% of unique winners',cl['maximum_share'],cl['not_dominant'],'M05_WINNER_DISTRIBUTION.csv')
    stable=stab.stable_unique_winner.mean()
    add(gates3,'S3.5','At least 80% stable unique winners in >=2/3 partitions',f'{int(stab.stable_unique_winner.sum())}/24 = {stable:.12g}',stable>=.8,'M05_WINNER_PARTITION_STABILITY.csv',notes='Count unique partition wins matching seed/partition-averaged family winner; modal support also saved.')
    for r in un:
        b=r['baseline']
        add(gates3,'S3.6_'+b,'Mean cross-fitted default regret lower 95% conditional bound >0',r['CI_lower'],r['mean_lower_positive'],'M05_REGRET_UNCERTAINTY.csv',unknown=r['defined_regrets']!=24)
        add(gates3,'S3.7_'+b,'Median default regret >=5%',r['median_regret'],r['median_at_least_5_percent'],'M05_REGRET_UNCERTAINTY.csv',unknown=r['defined_regrets']!=24)
        add(gates3,'S3.8_'+b,'Nonzero excess loss in >=2 domains',r['positive_excess_domains'],r['two_domains_positive_excess'],'M05_REGRET_UNCERTAINTY.csv')
    non2=all(r['PASS'] for r in gates2 if not r['count_related']); hard2=any(r['FAIL'] for r in gates2 if not r['count_related'])
    non3=all(r['PASS'] for r in gates3 if not r['count_related']); hard3=any(r['FAIL'] for r in gates3 if not r['count_related'])
    s2='STRUCTURALLY PROMISING — COUNT GATE ONLY BLOCKER' if non2 else ('NOT SUPPORTED — OUTCOME STRUCTURE INSUFFICIENT' if hard2 else 'STRUCTURALLY PROMISING BUT MULTIPLE GATES UNRESOLVED')
    s3='STRUCTURALLY PROMISING — COUNT GATE ONLY BLOCKER' if non3 else ('NOT SUPPORTED — RECOMMENDATION TARGET TOO WEAK' if hard3 else 'STRUCTURALLY PROMISING BUT MULTIPLE GATES UNRESOLVED')
    if non2 and non3: decision='A'; final='RANKING + RECOMMENDATION PROMISING — EXPANDED STAGE WARRANTED'
    elif non2 and hard3: decision='B'; final='RANKING ONLY PROMISING — EXPANDED STAGE WARRANTED'
    elif non3 and hard2: decision='C'; final='RECOMMENDATION ONLY PROMISING — EXPANDED STAGE WARRANTED'
    elif hard2 and hard3: decision='E'; final='ORIGINAL FULL-VISION EXPANSION NOT SUPPORTED'
    else: decision='D'; final='OUTCOME STRUCTURE MIXED — NO EXPANSION YET'
    for stage,rows,status,file in [('2',gates2,s2,'M05_STAGE2_RANKING_GATE_AUDIT.md'),('3',gates3,s3,'M05_STAGE3_RECOMMENDATION_GATE_AUDIT.md')]:
        frame=pd.DataFrame(rows); save(frame,f'M05_STAGE{stage}_GATE_AUDIT.csv',E)
        (D/file).write_text(f'# Stage-{stage} frozen gate audit\n\nFormal status: CLOSED. N=24 fails unchanged >=25 requirement.\n\nOutcome structure: {status}.\n\n'+mdtable(frame)+'\n\nFiles named in evidence_file are in ../21_M05_Outcome_Gates/. Descriptive cross-deletion and class-removal evidence is under ../23_M05_Evidence/. All thresholds are planning criteria, not significance or power guarantees.\n\n'+('Default regret is reported separately for each frozen deterministic rule; no favorable rule is selected. Uniform random is conditional on all three class-support eligibility requirements. If ineligible it is not treated as a failed mandatory opportunity requirement. No recommender is trained. The freeze does not choose a single headline default; no combined threshold is invented.\n' if stage=='3' else 'Full deletion checks fail the family-count floor; non-count support is assessed separately rather than silently exempting the count criterion. Family outcome is distance after averaging MAEs, not mean partition distance.\n'),encoding='utf-8')
    d=rank.normalized_Kendall_distance; counts=win.unique_winner.value_counts(); dom=rank.loc[rank.nonzero,'domain_group'].value_counts()
    pairtext='; '.join(f"{r['removed_pair']}: changes in {r['pair_changed_families']} families, {r['fraction_total_pair_distance']:.3%} of summed pair distance, removal non-count pass={r['noncount_pass']}" for r in pairrows)
    def regtext(key): return '; '.join(f"{r['baseline']}: {r[key]:.12g}" for r in un)
    defaulttext='; '.join(f"{b}: "+str(pd.Series([r['selected_model'] for r in baselines if r['baseline']==b and r['eligible']]).value_counts().to_dict()) for b in ['MODE_UNIQUE_WINNER','MIN_MEAN_NORMALIZED_MAE'])
    questions=[('N families','24'),('N zero instability',str(base['zero'])),('N nonzero instability',str(base['nonzero'])),('Proportion nonzero',str(base['nonzero']/24)),('Full reversals',str(int((d==1).sum()))),('Partial changes',str(int(((d>0)&(d<1)).sum()))),('Median Kendall distance',f'{d.median():.12g}; IQR [{d.quantile(.25):.12g}, {d.quantile(.75):.12g}], range [{d.min():.12g}, {d.max():.12g}].'),('Changes span how many domains',str(base['changed_domains'])),('At least two domains with >=3 changed families',str(base['domain_pass'])+'; '+str(dom.to_dict())),('Largest domain share of changes',str(base['largest_changed_domain_share'])),('Dominant model-pair contribution',pairtext),('Single-family sensitivity',f"Non-count gate survives {sum(r['noncount_pass'] for r in infl)}/24 deletions. Full gate survives 0/24 because N becomes 23."),('All non-count Stage-2 gates pass',str(non2)),('N=24 the only Stage-2 blocker',str(non2)),('Future ranking-prediction study worth expanding',s2),('Ridge winner count',str(counts.get('Ridge',0))),('RF winner count',str(counts.get('RF',0))),('LSTM winner count',str(counts.get('LSTM',0))),('Largest winner share',str(cl['maximum_share'])),('Winner classes with >=6 families',str(cl['classes_at_least_6'])),('Domain support per class','; '.join(f"{r['model']}: {r['unique_families']} families in {r['domains']} domains ({r['domain_labels']})" for r in support)),('Stable winner proportion',f"{int(stab.stable_unique_winner.sum())}/24 = {stable:.12g}; 3/3={int(stab.three_of_three.sum())}, 2/3={int(stab.two_of_three.sum())}; unstable/tied families: {';'.join(stab.loc[stab.unstable_or_tied,'family_id']) or 'NONE'}."),('Global default model',defaulttext+'. These are cross-fitted selections, not a full-population fitted default.'),('Mean default regret',regtext('mean_regret')),('Median default regret',regtext('median_regret')),('Conditional regret interval','; '.join(f"{r['baseline']}: [{r['CI_lower']:.12g}, {r['CI_upper']:.12g}]" for r in un)),('Median regret >=5%','; '.join(f"{r['baseline']}: {r['median_at_least_5_percent']}" for r in un)),('Regret spread across domains','; '.join(f"{r['baseline']}: {r['positive_excess_domains']} domains" for r in un)),('All non-count Stage-3 gates pass',str(non3)),('N=24 the only Stage-3 blocker',str(non3)),('Future recommendation study worth expanding',s3),('Stage-1 failure stands unchanged','YES. No M04B results used in ranking/winner/default definitions.'),('Stage 2 scientifically promising',s2),('Stage 3 scientifically promising',s3),('Either receives new expanded design stage',final),('Original full vision stops here','YES under this frozen evidence; no automatic expansion or rescue.' if decision=='E' else 'No predictive expansion now; any recommended new design requires separate approval and cannot replace Stage 1.')]
    caveat='This is an outcome-structure audit, not a prediction study. Positive observed headroom does not establish predictability or attainable recommender gains. Defaults use only the other 23 families; held-out oracle losses serve scoring only. Conditional intervals resample paired realized family losses (10,000 draws, seed 20261006), do not reselect defaults, and do not fully represent shared-training or domain uncertainty. Native MAEs are never averaged across families for default selection; MAE/Q is used. No statistical p-values or causal claims.'
    text='# M05 outcome gate report\n\n'+final+'\n\nFormal Stage 2: CLOSED. Formal Stage 3: CLOSED.\n\n'+caveat+'\n\n'+'\n\n'.join(f'{i}. **{q}?** {a}' for i,(q,a) in enumerate(questions,1))
    text+='\n\n## Additional required audit detail\n\nUnchanged families='+str(int((d==0).sum()))+'. The distance distribution is '+str(d.value_counts().sort_index().to_dict())+'. All 144 partition/arm rankings preserve their three seed-mean MAEs and pair differences. Exact pairwise tie handling controls order relations; co-best labels are never arbitrarily resolved. Family and partition labels remain separate.\n\n'+('Uniform-random baseline evaluated under class eligibility.' if any(r['baseline']=='UNIFORM_RANDOM' for r in un) else 'Uniform-random baseline NOT EVALUATED: the frozen condition that all three classes are eligible is not satisfied. Eligibility evidence is M05_WINNER_DOMAIN_SUPPORT.csv.')+'\n\nSee the paired uncertainty table for positive/zero proportions, maximum regret and undefined-denominator counts; domain losses, pair overlaps and winner-class deletion diagnostics are retained in 23_M05_Evidence. These descriptive checks do not add new gate thresholds.\n\nSTOP for author review.\n'
    (D/'M05_OUTCOME_GATE_REPORT.md').write_text(text,encoding='utf-8')
    (D/'M05_FUTURE_RESEARCH_DECISION.md').write_text(f'# Future research decision\n\nChoice {decision}: {final}.\n\nStage 2: {s2}.\n\nStage 3: {s3}.\n\nBoth formal gates remain CLOSED. Count is the only blocker only where every non-count criterion passes; the detailed audit tables identify the additional blockers here. Stage-1 failure stands unchanged. No new features, models, families or tasks were added.\n\n'+('The frozen evidence does not justify expanding the original ranking/recommendation vision. This does not prove that ranking or recommendation is impossible in a different study; any outcome-aware reformulation would be a new separately approved design, not a rescue of the frozen stages.\n' if decision=='E' else 'Any recommended expansion is an outcome-aware NEW stage, separately versioned and frozen before predictive training; no families are proposed or added automatically.\n')+'\nNo manuscript claim or deployment recommendation follows. STOP for author review.\n\n### '+final+'\n',encoding='utf-8')
    (O/'M05_RUNTIME_ENVIRONMENT.txt').write_text(f'UTC start: {START}\nPython: {sys.version}\nExecutable: {sys.executable}\nPlatform: {platform.platform()}\nNumPy: {np.__version__}\npandas: {pd.__version__}\nBootstrap: Generator(PCG64(20261006)), 10000 paired-family draws; percentile linear 95% interval\nCommand: & "{sys.executable}" "{Path(__file__)}"\nNo estimator training library imported.\n',encoding='utf-8')
    (O/'M05_ANALYSIS_LOG.md').write_text(f'# M05 audit log\n\nStarted {START}.\n\n1. Recorded implementation notes and read exact frozen sources.\n2. Verified {len(hrows)} prior hash entries before deriving labels.\n3. Confirmed all 1008 E fits and exact fixed seed/arm/model/partition coverage; aggregate arm MAEs matched M04A within floating-point arithmetic tolerance.\n4. Derived partition/family tie-aware rankings and chronological winner sets.\n5. Applied unchanged class/domain/count and single-deletion checks.\n6. Selected deterministic defaults on 23 training families per fold and scored held-out oracle regret. No statistical predictive models fitted.\n7. Applied frozen conditional paired-family bootstrap; uniform random only if all classes eligible.\n8. Wrote all gate criteria and 36 required answers. Stage 1 unchanged; Stage 2/3 CLOSED.\n9. Final numerical/integrity verification recorded separately.\n\nNo new base outcomes, predictors, feature associations, classifier, recommender or population expansion.\n',encoding='utf-8')
    result=dict(stage2_structure=s2,stage3_structure=s3,stage2_noncount_pass=non2,stage3_noncount_pass=non3,stage2_formal='CLOSED',stage3_formal='CLOSED',future_choice=decision,final_gate=final,ranking=base,class_support=cl,regret=un,stable_winner_count=int(stab.stable_unique_winner.sum()))
    (E/'M05_RESULT_SUMMARY.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2,ensure_ascii=True),flush=True)

if __name__=='__main__': main()
