"""Post-validation fixed analyses. Never used to adapt fitting decisions."""
from common import *
import itertools
from scipy.stats import kendalltau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
def table(d):
 d=d.copy();
 for col in d.select_dtypes('number'):d[col]=d[col].map(lambda x:f'{x:.6g}' if pd.notna(x) else 'undefined')
 return '| '+' | '.join(d.columns)+' |\n|'+'|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(str(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))
def contrasts(d,clean,over,keys):
 a=d.loc[d.arm==clean];b=d.loc[d.arm==over];q=a.merge(b,on=keys,suffixes=('_clean','_over'),validate='one_to_one')
 for metric in ['MAE','RMSE','R2']:q[metric+'_clean']=pd.to_numeric(q[metric+'_clean']);q[metric+'_over']=pd.to_numeric(q[metric+'_over'])
 q['delta_MAE']=q.MAE_clean-q.MAE_over;q['relative_pct']=np.where(q.MAE_clean!=0,100*q.delta_MAE/q.MAE_clean,np.nan);q['delta_R2']=q.R2_over-q.R2_clean;q['normalized_delta']=q.apply(lambda r:r.delta_MAE/preprocessing(r.dataset)['reference_iqr'] if preprocessing(r.dataset)['reference_iqr'] else np.nan,axis=1);return q
def report(name,title,body):
 (E/name).write_text('# '+title+'\n\n'+body+'\n',encoding='utf8')
def saved_errors(row):
 p=pd.read_csv(E/'predictions'/f'{row.experiment_id}.csv.gz');return p,np.abs(p.y_true.to_numpy()-p.y_pred.to_numpy())
def block_boot(times,errors,days,seed=901):
 # Fixed calendar-day moving blocks preserve empty days and paired columns.
 dates=pd.to_datetime(times,utc=True);bins=np.asarray((dates-dates.min().floor('D')).total_seconds()//86400,dtype=int);D=int(bins.max()+1);width=errors.shape[1]
 sums=np.zeros((D,width));counts=np.zeros(D);np.add.at(sums,bins,errors);np.add.at(counts,bins,1)
 if D<2*days or (counts>0).sum()<2:return None,D
 rng=np.random.default_rng(seed);out=[]
 for _ in range(2000):
  starts=rng.integers(0,D-days+1,size=int(np.ceil(D/days)));idx=(starts[:,None]+np.arange(days)[None,:]).ravel()[:D];n=counts[idx].sum()
  out.append(sums[idx].sum(0)/n if n else np.full(width,np.nan))
 return np.asarray(out),D
def savefig(name):
 plt.savefig(E/'plots'/f'{name}.png',dpi=220,bbox_inches='tight');plt.savefig(E/'plots'/f'{name}.pdf',bbox_inches='tight');plt.close()
def main():
 assert json.loads((E/'validation/final_integrity.json').read_text())['status']=='PASS'
 d=pd.read_csv(E/'tables/validated_runs.csv');primary=d[d.stage.isin(['E','C'])].copy();keys=['stage','dataset','arm','partition_seed','model'];means=primary.groupby(keys)[['MAE','RMSE','R2']].mean().reset_index();fitspread=primary.groupby(keys).agg(MAE_fit_mean=('MAE','mean'),MAE_fit_sd=('MAE','std'),MAE_fit_min=('MAE','min'),MAE_fit_max=('MAE','max'),fits=('MAE','size')).reset_index();fitspread.to_csv(E/'tables/fitting_seed_variation.csv',index=False)
 effects=[]
 for exp,a,b in [('E','S4','S1'),('C','C0','C1')]:
  q=contrasts(means[means.stage==exp],a,b,['dataset','partition_seed','model']);q['estimand']=exp;effects.append(q)
 effects=pd.concat(effects);effects.to_csv(E/'tables/partition_contrasts.csv',index=False)
 mcols=['MAE_clean','MAE_over','RMSE_clean','RMSE_over','R2_clean','R2_over','delta_MAE','relative_pct','delta_R2','normalized_delta'];summary=effects.groupby(['estimand','dataset','model'])[mcols].mean().reset_index();summary.to_csv(E/'tables/primary_summary.csv',index=False)
 effects.groupby(['estimand','dataset','model']).agg(delta_partition_mean=('delta_MAE','mean'),delta_partition_sd=('delta_MAE','std'),delta_partition_min=('delta_MAE','min'),delta_partition_max=('delta_MAE','max')).reset_index().to_csv(E/'tables/partition_variation.csv',index=False)
 # Fit-seed matched contrasts remain separate from partition averages.
 for exp,a,b in [('E','S4','S1'),('C','C0','C1')]:contrasts(primary[primary.stage==exp],a,b,['dataset','partition_seed','model','fitting_seed']).to_csv(E/'tables'/f'{exp}_fit_seed_contrasts.csv',index=False)
 w=contrasts(d[(d.model=='Ridge')&d.stage.isin(['E','factorial'])],'S4','S1',['dataset','partition_seed','L','stride']);w.to_csv(E/'tables/window_stride_contrasts.csv',index=False)
 geo=pd.read_csv(E/'geometry/all_splits.csv');w=w.merge(geo[['split_id','test_shared_pct','shared_row_fraction']],left_on='split_id_over',right_on='split_id');w['adjacent_overlap_pct']=100*(1-w.stride/w.L);w['duration_minutes']=w.apply(lambda r:r.L*SCHEMAS[r.dataset]['seconds']/60,axis=1);w['target_acf_lag1']=w.dataset.map({k:v['autocorrelation']['y']['1'] for k,v in json.loads((R/'evidence/dataset_profiles.json').read_text()).items()});w.to_csv(E/'tables/window_geometry_effects.csv',index=False)
 guards=d[(d.model=='Ridge')&((d.stage=='guard')|((d.stage=='E')&(d.arm=='S4')))].copy();guards['G_over_L']=guards.guard/guards.L;guards.to_csv(E/'tables/guard_runs.csv',index=False)
 rankings=[];pairwise=[]
 for (exp,ds,seed),q in means.groupby(['stage','dataset','partition_seed']):
  ca,oa=('S4','S1') if exp=='E' else ('C0','C1');a=q[q.arm==ca].set_index('model').MAE;b=q[q.arm==oa].set_index('model').MAE;order_a=list(a.sort_values().index);order_b=list(b.sort_values().index);count=0
  for x,y in itertools.combinations(['Ridge','RF','LSTM'],2):
   v1=float(a[x]-a[y]);v2=float(b[x]-b[y]);rev=v1*v2<0;count+=rev;pairwise.append(dict(estimand=exp,dataset=ds,partition_seed=seed,model_a=x,model_b=y,D_clean=v1,D_overlap=v2,interaction=v1-v2,point_reversal=rev))
  kind='full reversal' if count==3 else 'partial reversal' if count else 'invariant (or tied)';rankings.append(dict(estimand=exp,dataset=ds,partition_seed=seed,overlap_order=' < '.join(order_b),clean_order=' < '.join(order_a),classification=kind,pair_reversals=count,kendall_tau=float(kendalltau(a.reindex(['Ridge','RF','LSTM']),b.reindex(['Ridge','RF','LSTM'])).statistic)))
 ranks=pd.DataFrame(rankings);ranks.to_csv(E/'tables/rankings.csv',index=False);pd.DataFrame(pairwise).to_csv(E/'tables/ranking_pairwise.csv',index=False)
 # Paired C bootstrap, preserving all models/arms under the same resample.
 cis=[];rankci=[];individual=[]
 for ds in DATASETS:
  blocks=[1,7] if ds=='A' else [7,1,14]
  for seed in SEEDS:
   q=primary[(primary.dataset==ds)&(primary.partition_seed==seed)&(primary.stage=='C')];columns=[];labels=[];times=None;endpoints_ref=None
   for arm in ['C0','C1']:
    for model in ['Ridge','RF','LSTM']:
     errors=[]
     for row in q[(q.arm==arm)&(q.model==model)].itertuples():
      p,err=saved_errors(row)
      if endpoints_ref is None:endpoints_ref=p.endpoint.to_numpy();times=p.timestamp
      assert np.array_equal(endpoints_ref,p.endpoint);errors.append(err)
     columns.append(np.mean(errors,0));labels.append((arm,model))
   arr=np.column_stack(columns)
   for B in blocks:
    boot,D=block_boot(times,arr,B)
    for j,model in enumerate(['Ridge','RF','LSTM']):
     vals=None if boot is None else boot[:,j]-boot[:,j+3];bounds=[np.nan,np.nan] if vals is None else np.nanquantile(vals,[.025,.975]);cis.append(dict(dataset=ds,partition_seed=seed,model=model,block_days=B,primary_block=B==blocks[0],calendar_days=D,delta=float(np.mean(arr[:,j]-arr[:,j+3])),lo=bounds[0],hi=bounds[1],status='insufficient_blocks' if boot is None else 'conditional_paired_block_CI'))
    for j,k in itertools.combinations(range(3),2):
     vals=[] if boot is None else [boot[:,j]-boot[:,k],boot[:,j+3]-boot[:,k+3],(boot[:,j]-boot[:,k])-(boot[:,j+3]-boot[:,k+3])]
     bounds=[[np.nan,np.nan]]*3 if not len(vals) else [np.nanquantile(v,[.025,.975]) for v in vals];robust=(bounds[0][1]<0 and bounds[1][0]>0) or (bounds[0][0]>0 and bounds[1][1]<0)
     rankci.append(dict(dataset=ds,partition_seed=seed,model_a=['Ridge','RF','LSTM'][j],model_b=['Ridge','RF','LSTM'][k],block_days=B,clean_lo=bounds[0][0],clean_hi=bounds[0][1],overlap_lo=bounds[1][0],overlap_hi=bounds[1][1],interaction_lo=bounds[2][0],interaction_hi=bounds[2][1],opposite_conditional_CIs=bool(robust)))
   # E separate-arm temporal error uncertainty, no fake endpoint pairing.
   q=primary[(primary.dataset==ds)&(primary.partition_seed==seed)&(primary.stage=='E')]
   for arm in ['S1','S4']:
    arr=[];times=None
    for model in ['Ridge','RF','LSTM']:
     errors=[]
     for row in q[(q.arm==arm)&(q.model==model)].itertuples():p,err=saved_errors(row);times=p.timestamp;errors.append(err)
     arr.append(np.mean(errors,0))
    for B in blocks:
     boot,D=block_boot(times,np.column_stack(arr),B)
     for j,model in enumerate(['Ridge','RF','LSTM']):
      bounds=[np.nan,np.nan] if boot is None else np.nanquantile(boot[:,j],[.025,.975]);individual.append(dict(dataset=ds,partition_seed=seed,arm=arm,model=model,block_days=B,calendar_days=D,MAE=float(np.mean(arr[j])),lo=bounds[0],hi=bounds[1],status='insufficient_blocks' if boot is None else 'conditional_arm_only_CI'))
 ci=pd.DataFrame(cis);ci.to_csv(E/'tables/C_block_uncertainty.csv',index=False);pd.DataFrame(rankci).to_csv(E/'tables/C_ranking_uncertainty.csv',index=False);pd.DataFrame(individual).to_csv(E/'tables/E_separate_arm_uncertainty.csv',index=False)
 # Independently derive key reported contrasts from validated per-fit errors.
 for r in effects.itertuples():
  q=primary[(primary.stage==r.estimand)&(primary.dataset==r.dataset)&(primary.partition_seed==r.partition_seed)&(primary.model==r.model)];ca,oa=('S4','S1') if r.estimand=='E' else ('C0','C1');mc=q[q.arm==ca].MAE.mean();mo=q[q.arm==oa].MAE.mean();assert np.isclose(mc-mo,r.delta_MAE);assert np.isclose(100*(mc-mo)/mc,r.relative_pct) if mc else pd.isna(r.relative_pct)
 # Plots: native units separated by dataset; no pooled native-unit axis.
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
 colors={'Ridge':'#245681','RF':'#b47b25','LSTM':'#7c4778'}
 for exp,filename in [('E','01_E_protocol_contrast'),('C','02_C_separation_contrast')]:
  fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
  for ds,ax in zip(DATASETS,axs.ravel()):
   q=effects[(effects.estimand==exp)&(effects.dataset==ds)]
   for j,m in enumerate(['Ridge','RF','LSTM']):
    z=q[q.model==m].delta_MAE;ax.scatter(np.full(len(z),j)+np.linspace(-.07,.07,len(z)),z,color=colors[m],s=26);ax.plot([j-.2,j+.2],[z.mean()]*2,color=colors[m],lw=3)
   ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(3),['Ridge','RF','LSTM']);ax.set_title(ds);ax.set_ylabel('ΔMAE ('+SCHEMAS[ds]['unit']+')')
  fig.suptitle(('Ecological protocol contrast' if exp=='E' else 'Matched-test separation contrast')+'\nDots: three partition means; bars: mean. Not confidence intervals.');savefig(filename)
 fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
 for ds,ax in zip(DATASETS,axs.ravel()):
  q=w[w.dataset==ds].groupby(['L','adjacent_overlap_pct']).delta_MAE.mean();mat=np.array([[w[(w.dataset==ds)&(w.L==L)&(w.stride==st)].delta_MAE.mean() for st in [L,L//2,1]] for L in SCHEMAS[ds]['lengths']]);limit=max(abs(mat).max(),1e-12);im=ax.imshow(mat,cmap='PuOr_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit));ax.set_xticks(range(3),['No overlap','50%','Stride 1']);ax.set_yticks(range(3),SCHEMAS[ds]['lengths']);ax.set_ylabel('L (samples)');ax.set_title(ds+' — native ΔMAE');fig.colorbar(im,ax=ax,shrink=.8)
  for i in range(3):
   for j in range(3):ax.text(j,i,f'{mat[i,j]:.3g}',ha='center',va='center',color='white' if abs(mat[i,j])>.65*limit else 'black')
 fig.suptitle('Ridge window/stride protocol contrast — mean of three partitions');savefig('03_window_stride')
 fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
 for ds,ax in zip(DATASETS,axs.ravel()):
  q=guards[guards.dataset==ds]
  for seed in SEEDS:
   z=q[q.partition_seed==seed].sort_values('G_over_L');ax.plot(z.G_over_L,z.MAE,marker='o',label=str(seed))
  ax.set_title(ds);ax.set_xticks([0,1,4]);ax.set_xlabel('Guard / L (common test)');ax.set_ylabel('MAE ('+SCHEMAS[ds]['unit']+')');ax.set_ylim(bottom=0)
 axs[0,0].legend(title='Partition seed');fig.suptitle('Ridge guard sensitivity — matched training counts');savefig('04_guard_sensitivity')
 fig,axs=plt.subplots(2,4,figsize=(14,7),layout='constrained')
 for ii,exp in enumerate(['E','C']):
  for jj,ds in enumerate(DATASETS):
   ax=axs[ii,jj];q=means[(means.stage==exp)&(means.dataset==ds)];ca,oa=('S4','S1') if exp=='E' else ('C0','C1')
   # Ranks calculated per partition, then displayed as mean ranks; raw orders in table.
   z=q.copy();z['rank']=z.groupby('arm').MAE.transform(lambda a:a) if False else z.groupby(['arm','partition_seed']).MAE.rank(method='average')
   for m in ['Ridge','RF','LSTM']:ax.plot([0,1],[z[(z.model==m)&(z.arm==a)]['rank'].mean() for a in [oa,ca]],marker='o',label=m,color=colors[m])
   ax.set_xticks([0,1],[oa,ca]);ax.set_ylim(3.2,.8);ax.set_yticks([1,2,3]);ax.set_title(exp+' / '+ds)
 axs[0,0].legend();fig.suptitle('Mean per-partition model ranks (1 = lowest MAE); not significance');savefig('05_rank_comparison')
 fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
 for ds,marker,color in zip(DATASETS,['o','s','^','D'],['#245681','#b47b25','#7c4778','#517349']):
  q=w[w.dataset==ds];ax.scatter(q.test_shared_pct,q.normalized_delta,s=25,alpha=.65,marker=marker,color=color,label=ds)
 ax.axhline(0,color='black',lw=.8);ax.set_xlabel('S1 test windows sharing training support (%)');ax.set_ylabel('Protocol ΔMAE / fixed reference IQR');ax.set_xlim(-3,103);ax.legend();ax.set_title('Descriptive geometry–protocol association\nRidge factorial cells; repeated within four families, not causal replication');savefig('06_overlap_scatter')
 # Reports are generated only from independently validated numbers.
 total=len(d);unique=d.physical_fit_id.nunique();negative=int((effects.delta_MAE<0).sum());positive=int((effects.delta_MAE>0).sum());zero=int((effects.delta_MAE==0).sum());integrity=json.loads((E/'validation/final_integrity.json').read_text())
 report('00_Execution_Summary.md','Execution summary',f'''The frozen campaign completed **{total} logical fits / {unique} unique fitted models** across four primary families. All saved prediction metrics and split support passed independent validation. No B fits were included. The neutral working title is **Reassessing Window-Based Virtual Sensing: Quantifying Evaluation Protocol Sensitivity**.

Among {len(effects)} dataset/model/partition primary contrasts, ΔMAE was positive in {positive}, negative in {negative}, and exactly zero in {zero}. These are correlated experimental cells, not independent deployment votes. E and C remain separate estimands. See the tables below for family/model means; partition and fitting variation remain in separate CSVs.

'''+table(summary[['estimand','dataset','model','delta_MAE','relative_pct','delta_R2','normalized_delta']])+'''

The study supports a bounded Level 2 empirical account if its measured patterns withstand the reported sensitivities. It does not identify a universal causal effect of shared rows. All 11 reports, six PNG/PDF figures, prediction files, model files, split manifests and validation receipts are retained here. No original source or prior audit was changed.
''')
 report('01_Freeze_and_Protocol_Verification.md','Freeze and protocol verification',f'''The complete package is in `../Execution_Freeze/`. Its seal hashes data arrays, selected-channel schemas, preprocessing parameters, all split manifests, all fit configs and execution code. The independent gate passed before the development-only smoke test; no scored fit preceded the gates.

Stage accounting: E 168, C 168, additional factorial 192, additional guards 24 = 552 logical cells. There are {unique} physical models; identical-support cells retain their own predictions and point to a shared model owner. Exact correspondence is in `08_Fit_Accounting.csv`.

The primary S4 uses test input starts T=b+4L and train endpoints t<T−G, G=L. This is the moving-training-boundary common-test construction required by audit 04/09. G=0,L,4L share identical test endpoints and training counts. Nonprimary factorial cells use their own natural G=L chronological split. The LSTM executes 2,000 updates, not an epoch-selected stopping rule. Explicit solver/default/row-rounding conventions were written before scoring in the frozen protocol.

Engineering smoke outputs are marked ENGINEERING TEST — NOT SCIENTIFIC RESULT and use development-only examples. Scientific results were not used for changes. Failures and identical-config retries, if any, are listed in 10_Open_Issues.md.
''')
 caveat='Means are equal-weight means of three partition/subsampling means, each averaging the fixed fitting seeds for RF/LSTM. RMSE and R² are averages of individual-fit metrics, not recomputed metrics of an averaged prediction. Relative optimism is averaged after computing each partition contrast; it need not equal the ratio of displayed grand means.'
 for exp,name,title,interpret in [('E','02_E_Protocol_Contrast_Results.md','E: evaluation protocol contrast','S1 and S4 test populations differ. Shared support, temporal coverage, proximity and chronological shift are confounded; this is not a causal overlap estimate.'),('C','03_C_Controlled_Separation_Results.md','C: matched-test separation contrast','C1 and C0 share test endpoints, training counts, coarse temporal strata, reference preprocessing and fitting budget. Purging removes nearby correlated examples as well as shared rows; the contrast is a training-separation policy effect.')]:
  report(name,title,interpret+'\n\n'+caveat+'\n\n'+table(summary[summary.estimand==exp][['dataset','model']+mcols])+f'\n\n![{title}](plots/'+('01_E_protocol_contrast.png' if exp=='E' else '02_C_separation_contrast.png')+')\n\nFull seed contrasts: `tables/partition_contrasts.csv`, `tables/fitting_seed_variation.csv`, `tables/partition_variation.csv`. Conditional temporal uncertainty is reported separately in 07; plotted dots are not confidence intervals.')
 wt=w.groupby(['dataset','L','stride'])[['delta_MAE','delta_R2','test_shared_pct','normalized_delta']].mean().reset_index();report('04_Window_Stride_Results.md','Window and stride sensitivity','Ridge-only ecological protocol contrasts, all 36 regimes retained. Differences across L/stride also change eligibility and sample count, especially in A; no mechanistic claim about pure L effects is made.\n\n'+table(wt)+'\n\n![Factorial](plots/03_window_stride.png)\n\n![Geometry association](plots/06_overlap_scatter.png)\n\n`tables/window_geometry_effects.csv` retains per-partition training/test counts, ACF, physical duration and observed support reuse. A correlation across these repeated cells is not a four-family severity prediction model.')
 gt=guards.groupby(['dataset','G_over_L'])[['MAE','RMSE','R2']].mean().reset_index();report('05_Guard_Sensitivity_Results.md','Guard sensitivity','All G=0,L,4L comparisons use common G=4L-admissible test endpoints, matched training counts and the same reference preprocessing. G=L reuses the primary S4 Ridge fit. Larger gaps also change selected training examples; seed variation matters.\n\n'+table(gt)+'\n\n![Guard](plots/04_guard_sensitivity.png)\n\nA flat curve or reversal is retained. These guards are short relative to some daily correlations, so even a stable result does not establish universally sufficient separation.')
 report('06_Model_Ranking_Results.md','Model-ranking stability','Order is lowest to highest MAE after averaging fitting-seed errors within each partition. Point reversals are not automatically practically important or statistically established. No application-specific near-tie threshold was supplied; pairwise magnitudes, fitting spread and conditional C intervals accompany rankings.\n\n'+table(ranks)+'\n\n![Ranks](plots/05_rank_comparison.png)\n\n`tables/ranking_pairwise.csv` records all three pairwise differences and interactions; `tables/C_ranking_uncertainty.csv` checks opposite conditional intervals at every predeclared block length. These are unadjusted descriptive intervals; no family of formal significance tests was run, so no multiplicity-adjusted significance claim is made.')
 report('07_Statistical_Interpretation.md','Statistical interpretation','Fitting seeds describe algorithmic variation; partition/anchor seeds describe conditional split/subsampling variation; the four families provide heterogeneous but convenience-selected replication. None is interchangeable with independent deployments.\n\nC paired calendar-time moving-block percentile intervals use 2,000 draws, seed 901, and identical resamples for all models/arms. Empty days remain on the calendar; interval means are weighted by sampled eligible endpoint counts. A uses one-day primary and seven-day sensitivity; others seven-day primary with one/fourteen-day sensitivity. A block scale with fewer than two possible nonoverlapping temporal blocks is marked insufficient. These intervals condition on fitted models; they do not include retraining or new-deployment uncertainty.\n\n'+table(ci[ci.primary_block][['dataset','partition_seed','model','block_days','delta','lo','hi','status']])+'\n\nE has different test populations: separate-arm intervals are in `tables/E_separate_arm_uncertainty.csv`; no endpoint pairing or subtraction of CI bounds is used. Fitting SD and partition SD appear in separate tables. Do not average CI bounds across partitions. There are only four primary families; cross-family summaries are descriptive. No pooled-window significance test, universal population law or fitted multivariable severity model is warranted.')
 report('08_Final_Integrity_Audit.md','Final integrity audit',f'''PASS within the executed scope: {total} logical result files, {unique} physical models, {integrity['split_checks']} independent split-support checks, prediction count/endpoint/timestamp/ground-truth checks, independently recomputed MAE/RMSE/R² and paired contrast checks. {integrity['protected_files']} protected source/prior artifact hashes remained unchanged. Freeze seal checked throughout execution.

`validation/final_integrity.json` and `validation/analysis_validation.json` contain machine-readable receipts. `tables/validated_runs.csv` is the sole numerical source for reported summary tables; individual prediction files retain endpoint truths and estimates. Config and split hashes are included per fit. All logical cells are retained even where a physical model is shared.

Limits: authentic channel provenance does not establish instrument calibration; bootstrap assumptions do not create independent deployments; model outcomes do not isolate exact row-sharing causality. Publication novelty has not been independently established by these computations. Scientific claims remain bounded accordingly.
''')
 report('09_Publication_Assessment.md','Publication assessment',f'''**Level 2 — bounded multi-dataset empirical study.** The completed four-family matrix includes ecological contrasts, matched-test separation comparisons, a fixed window/stride factorial, guard sensitivity and model rankings. There are {negative} counter-directional partition/model contrasts and {positive} positive ones among the two primary estimands; the evidence should be presented neutrally rather than as a universal inflation rule.

Breadth comes from four different collection families and continuous measured targets. Validity is strengthened by common-test C, explicit raw support, fixed preprocessing/model budgets, prediction-based validation and retained unfavorable cells. Limits include convenience selection, one-office Bristol coverage, sparse A windows, missing Air Quality references, limited guard scales and the inability to separate exact overlap from neighbor dependence.

Level 3 is not established: four families cannot validate a general severity predictor or universal rule, and point ranking changes alone do not supply a new methodological theory. A mere S1/S4 score difference would be Level 1 evidence; the matched-test and factorial results provide the more informative Level 2 structure, with their uncertainty retained. Do not infer a stronger venue from favorable signs.

No journal is selected. A dedicated current-literature novelty review and comparison to existing evaluation-leakage methodology remains necessary before submission positioning. The evidence supports developing an empirical manuscript, not claiming novelty or likely acceptance from computation alone. Paper 4 scores are not quantitative evidence in this study.
''')
 failures=list((E/'logs').glob('*failure*.json'));report('10_Open_Issues.md','Open issues and failure ledger',f'''Execution failure records: {len(failures)}. Each record retains cell identity, stage, model, error/traceback and whether scientific configuration changed. Files: {', '.join(p.name for p in failures) if failures else 'none'}.

Remaining scientific limits: no new deployment replication; calibration uncertainty for self-collected sensors; source-metadata/local coverage discrepancies preserved; sparse/unequal window eligibility; no causal identification of exact shared-row effects; conditional bootstrap uncertainty; no externally grounded practical near-tie tolerance; no dedicated novelty review. These do not erase valid negative/null outcomes.

The protocol uses a fixed update budget instead of epochs, explicit half-open boundaries and the audit's common-test moving-training-boundary construction. These conventions were recorded before scoring. No switch to 564 fits, no B primary inclusion and no model/target/window/seed replacement occurred. Optional broader device holdout, new datasets and common-endpoint-across-L analyses were not run; they require a separately documented extension.
''')
 dump(E/'validation/analysis_validation.json',dict(status='PASS',primary_partition_contrasts=len(effects),factorial_cells=len(w),guard_cells=len(guards),ranking_cells=len(ranks),block_CI_rows=len(ci),negative_primary_contrasts=negative,positive_primary_contrasts=positive,zero_primary_contrasts=zero,figures=6,report_count=11))
 print('ANALYSIS_COMPLETE',flush=True)
if __name__=='__main__':main()
