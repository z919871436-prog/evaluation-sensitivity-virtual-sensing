"""Deterministic presentation only. Reads publication Source Data; no estimators."""
from pathlib import Path
import csv,json,datetime,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker,font_manager
from PIL import Image,ImageOps,ImageDraw
R=Path(__file__).resolve().parents[1];D=R/'source_data/Source_Data_CSV'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'axes.labelsize':7,'axes.titlesize':7,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':6,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'M19_frozen','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'lines.linewidth':.7,'savefig.facecolor':'white','figure.facecolor':'white','axes.unicode_minus':True})
BLUE='#0072B2';GRAY='#424242';TEAL='#007D63';PURPLE='#8B577A'
COL={'Ridge':GRAY,'RF':TEAL,'LSTM':PURPLE};MARK={'Ridge':'o','RF':'s','LSTM':'^'}
plt.rcParams['font.sans-serif']=['DejaVu Sans']
exports=[];bounds=[]
def read(n):return list(csv.DictReader((D/(n+'.csv')).open(encoding='utf-8')))
def f(r,k):return float(r[k])
def summary(n):return {r['metric']:float(r['value']) for r in read(n)}
registry=read('Family_Registry');ids=[r['family_id'] for r in registry]
def canvas(h=150):return plt.figure(figsize=(183/25.4,h/25.4))
def panel(ax,letter,title=''):
 ax.text(-.10,1.035,letter,transform=ax.transAxes,weight='bold',fontsize=8,va='bottom')
 if title:ax.set_title(title,loc='left',pad=10)
 ax.tick_params(width=.6,length=2)
def zero(ax):ax.axvline(0,color='0.45',lw=.6,zorder=0)
def save(fig,name,folder):
 dest=R/folder;dest.mkdir(exist_ok=True)
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 for t in fig.findobj(matplotlib.text.Text):
  if t.get_visible() and t.get_text():
   b=t.get_window_extent(renderer);fb=fig.bbox
   if b.x0 < -1 or b.y0 < -1 or b.x1>fb.width+1 or b.y1>fb.height+1:bounds.append({'figure':name,'text':t.get_text(),'bbox':list(b.bounds)})
 for ext in ['pdf','svg']:
  meta={'CreationDate':datetime.datetime(2026,10,16,tzinfo=datetime.timezone.utc),'ModDate':datetime.datetime(2026,10,16,tzinfo=datetime.timezone.utc)} if ext=='pdf' else {'Date':'2026-10-16'}
  p=dest/(name+'_FINAL.'+ext);fig.savefig(p,metadata=meta);exports.append(dict(figure=name,file=str(p.relative_to(R)),width_mm=round(fig.get_figwidth()*25.4,3),height_mm=round(fig.get_figheight()*25.4,3),format=ext))
 p=dest/(name+'_REVIEW.png');fig.savefig(p,dpi=300);exports.append(dict(figure=name,file=str(p.relative_to(R)),width_mm=round(fig.get_figwidth()*25.4,3),height_mm=round(fig.get_figheight()*25.4,3),format='png',dpi=300))
 im=Image.open(p).convert('RGB');im.resize((1000,round(im.height*1000/im.width)),Image.Resampling.LANCZOS).save(R/'previews'/(name+'_REDUCED.png'))
 ImageOps.grayscale(im).resize((1000,round(im.height*1000/im.width)),Image.Resampling.LANCZOS).save(R/'previews'/(name+'_GRAYSCALE.png'))
 plt.close(fig)
def fig1():
 d={r['element']:r['text'] for r in read('SourceData_Fig1')};fig=canvas(130)
 a=fig.add_axes([.04,.55,.92,.37]);a.set_axis_off();a.text(0,1,'a',weight='bold',fontsize=8);a.text(.04,1,'Original comparative evidence',weight='bold')
 a.text(.04,.86,'24 source families · fixed contemporaneous reconstruction tasks')
 a.text(.04,.73,d['models'].replace('Five classes:','Actionability classes:')) if False else None
 a.text(.04,.73,'Original comparisons: Ridge, RF and LSTM')
 for x,key,title in [(0.04,'comparison','Evaluation sensitivity'),(.37,'prediction','Held-out predictability'),(.70,'opportunity','Retrospective opportunity')]:
  a.plot([x,x+.26],[.60,.60],color='0.35',lw=.7,transform=a.transAxes)
  a.text(x,.50,title,weight='bold',transform=a.transAxes)
  text={'comparison':'E: S1 versus S4 · n = 24\nM: C1 versus C0 · n = 23','prediction':'Early-record descriptors\n24 held-out families','opportunity':'Ordering and cross-fitted defaults\nObserved three-model oracle'}[key]
  a.text(x,.36,text,va='top',linespacing=1.7,transform=a.transAxes)
 a.text(.04,.05,'Distinct assessments; conceptual links do not denote causal effects',fontsize=6.5,transform=a.transAxes)
 b=fig.add_axes([.04,.10,.92,.40]);b.set_axis_off();b.text(0,1,'b',weight='bold',fontsize=8);b.text(.04,1,'Separately frozen future-choice experiment',weight='bold')
 b.text(.04,.87,d['scope']);b.text(.04,.76,d['models'])
 xs=[.04,.29,.54,.79]
 for x,key in zip(xs,['views','choice','refit','future']):b.text(x,.59,d[key],va='top',linespacing=1.6)
 for x in [.23,.48,.73]:b.annotate('',xy=(x+.045,.38),xytext=(x,.38),arrowprops=dict(arrowstyle='->',lw=.7))
 b.text(.79,.29,'Future oracle:\nreporting only',fontsize=6.5)
 b.plot([.04,.70],[.18,.18],color=GRAY,lw=.7);b.text(.04,.08,'Pre-outcome specification and choice',fontsize=6.5)
 b.plot([.75,.98],[.18,.18],color=GRAY,lw=.7,ls='--');b.text(.75,.08,'Post-outcome synthesis',fontsize=6.5)
 fig.text(.077,.035,'Same development lineages; reserved outcomes are not an independent external cohort.',fontsize=6.5)
 a.set(xlim=(0,1),ylim=(0,1.1));b.set(xlim=(0,1),ylim=(0,1.1))
 save(fig,'FIG1','figures/Fig1')
def sensitivity(name,mag,field,output,folder):
 data=read(name);m={r['family_id']:r[field] for r in read(mag)};used=[r for r in registry if r['family_id'] in m]
 fig=canvas(165);axes=fig.subplots(1,4,sharey=True);fig.subplots_adjust(left=.30,right=.975,bottom=.13,top=.91,wspace=.22)
 if output=='EDFIG1':fig.set_size_inches(180/25.4,165/25.4)
 for j,ax in enumerate(axes):
  model=['Ridge','RF','LSTM',field][j];panel(ax,'abcd'[j],model.replace('S_E','S$_E$').replace('S_M','S$_M$'))
  vals=[float(next(r for r in data if r['family_id']==u['family_id'] and r['model']==model)['normalized_contrast']) if j<3 else float(m[u['family_id']]) for u in used]
  ax.scatter(vals,range(len(used)),s=17,marker=MARK.get(model,'D'),color=COL.get(model,BLUE),linewidths=.5,zorder=3)
  ax.set_xscale('symlog',linthresh=.1);zero(ax)
  ax.set_xlim((-35,12) if j<3 and output=='FIG2' else (-1.3,1.3) if j<3 else (-.008,12) if output=='FIG2' else (-.008,1.3))
  ticks=([-10,-.1,0,.1,10] if output=='FIG2' else [-1,-.1,0,.1,1]) if j<3 else ([0,.1,1,10] if output=='FIG2' else [0,.1,1])
  ax.set_xticks(ticks);ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,p:f'{x:g}'));ax.xaxis.set_minor_locator(ticker.NullLocator());ax.tick_params(axis='x',rotation=90)
  ax.set_ylim(len(used)-.4,-.6);ax.set_yticks(range(len(used)))
  ax.set_yticklabels([u['family_id']+'  '+u['display_name'] for u in used]);ax.tick_params(axis='y',length=0)
  for i in range(1,len(used)):
   if used[i]['domain_group']!=used[i-1]['domain_group']:ax.axhline(i-.5,color='0.85',lw=.35,zorder=0)
 fig.text(.32,.035,'Signed contrast (a–c); family magnitude (d), calibration-IQR units',fontsize=7)
 fig.text(.32,.01,'Symmetric-log axes; linear within ±0.1. Positive contrast favours '+('S1.' if output=='FIG2' else 'C1.'),fontsize=6)
 save(fig,output,folder)
def fig3():
 data=read('SourceData_Fig3');s=read('SourceData_Fig3_summary')[0];cor=next(r for r in read('SourceData_Fig3_correlation') if abs(float(r['Spearman'])+.3391)<.001)
 fig=canvas(115);a,b=fig.subplots(1,2);fig.subplots_adjust(left=.09,right=.97,bottom=.30,top=.87,wspace=.32)
 for r in data:
  a.plot([f(r,'true_S_E')]*2,[f(r,'primary_prediction'),f(r,'mean_baseline_prediction')],color='0.75',lw=.5)
 a.scatter([f(r,'true_S_E') for r in data],[f(r,'primary_prediction') for r in data],s=20,marker='o',facecolors='none',edgecolors=BLUE,label='Three-descriptor predictor')
 a.scatter([f(r,'true_S_E') for r in data],[f(r,'mean_baseline_prediction') for r in data],s=12,marker='x',color=GRAY,label='Training-family mean')
 b.scatter([f(r,'baseline_absolute_error') for r in data],[f(r,'primary_absolute_error') for r in data],s=20,facecolors='none',edgecolors=BLUE)
 for ax,lim in [(a,8),(b,6.6)]:
  ax.plot([0,lim],[0,lim],ls='--',color='0.55',lw=.7,label='Identity reference');ax.set(xlim=(-.15,lim),ylim=(-.15,lim),aspect='equal')
 panel(a,'a','Held-out predictions · n = 24');panel(b,'b','Paired absolute errors · n = 24')
 a.set(xlabel='Observed S_E',ylabel='Predicted S_E');b.set(xlabel='Baseline absolute error',ylabel='Predictor absolute error')
 a.legend(loc='upper left',fontsize=5.8)
 fig.text(.09,.18,f"Predictor Spearman = {f(cor,'Spearman'):.4f}\nConditional 95% interval [{f(cor,'Spearman_CI_lower'):.4f}, {f(cor,'Spearman_CI_upper'):.4f}]",linespacing=1.7)
 fig.text(.56,.12,f"LOFO MAE: predictor {f(s,'primary_MAE'):.4f}; baseline {f(s,'baseline_MAE'):.4f}\nMean error improvement {f(s,'mean_improvement'):.4f}\nConditional 95% interval [{f(s,'improvement_CI_lower'):.4f}, {f(s,'improvement_CI_upper'):.4f}]",linespacing=1.7,fontsize=6.5)
 fig.text(.09,.04,'All 24 folds; identity lines are not regression fits. Units: sensitivity in calibration-IQR units.',fontsize=6.5)
 save(fig,'FIG3','figures/Fig3')
def fig4():
 fig=canvas(155);gs=fig.add_gridspec(2,2,left=.09,right=.975,bottom=.15,top=.91,hspace=.65,wspace=.25,height_ratios=[.75,1.25]);a,b,c,d=[fig.add_subplot(gs[i,j]) for i,j in [(0,0),(0,1),(1,0),(1,1)]]
 cats=read('SourceData_Fig4_counts');ranks=read('SourceData_Fig4')
 for j,row in enumerate(cats):
  rr=[r for r in ranks if r['change_category']==row['category']]
  a.scatter([j]*len(rr),range(1,len(rr)+1),s=13,color=GRAY,marker=['o','s','^'][j]);a.text(j,float(row['count'])+.9,row['count'],ha='center')
 a.set(xticks=range(3),xticklabels=['Unchanged','Partial','Full reversal'],ylim=(0,18),ylabel='Families');panel(a,'a','Point-order changes')
 wins=[r for r in read('SourceData_Fig4_winners') if r['model'] in MARK]
 for j,r in enumerate(wins):b.scatter(j,f(r,'winner_count'),marker=MARK[r['model']],color=COL[r['model']],s=30);b.text(j,f(r,'winner_count')+.65,r['winner_count'],ha='center')
 b.set(xticks=range(3),xticklabels=[r['model'] for r in wins],ylim=(0,13),xlim=(-.5,2.5),ylabel='Families');panel(b,'b','Chronological winners')
 vals=read('SourceData_Fig4_regrets');summ=read('SourceData_Fig4_summary')
 for ax,base,letter,title in [(c,'MODE_UNIQUE_WINNER','c','Modal-winner default'),(d,'MIN_MEAN_NORMALIZED_MAE','d','Minimum normalized-MAE default')]:
  rows={r['family_id']:r for r in vals if r['baseline']==base};s=next(r for r in summ if r['baseline']==base)
  ax.scatter(range(24),[100*f(rows[i],'regret') for i in ids],s=15,facecolors='none',edgecolors=BLUE,zorder=3)
  ax.axhline(100*f(s,'median_regret'),color=GRAY,lw=.7,label='Median');ax.axhline(100*f(s,'mean_regret'),color=GRAY,lw=.7,ls='--',label='Mean')
  ax.set(ylim=(-3,105),xlim=(-.7,23.7),ylabel='Retrospective regret (%)',xticks=range(24),xticklabels=ids);ax.tick_params(axis='x',rotation=90,labelsize=5)
  panel(ax,letter,title)
  ax.text(.46,.94,f"Median {100*f(s,'median_regret'):.2f}%\nMean {100*f(s,'mean_regret'):.2f}%\nMaximum {100*f(s,'maximum_regret'):.2f}%",transform=ax.transAxes,va='top',fontsize=6,linespacing=1.5)
 fig.text(.09,.035,'All 24 families per default. Solid line: median; dashed line: mean. Observed opportunity, not selector gain.',fontsize=6.2)
 save(fig,'FIG4','figures/Fig4')
def fig5():
 rows=read('SourceData_Fig5');s=summary('SourceData_Fig5_summary');fig=canvas(170)
 a=fig.add_axes([.10,.19,.37,.70]);b=fig.add_axes([.65,.60,.29,.29]);c=fig.add_axes([.65,.32,.29,.13]);d=fig.add_axes([.65,.13,.29,.10])
 a.hlines(range(24),0,[f(r,'B2_minus_PRR') for r in rows],color='0.70',lw=.7);a.scatter([f(r,'B2_minus_PRR') for r in rows],range(24),s=18,facecolors='white',edgecolors=BLUE,zorder=3)
 a.set(yticks=range(24),yticklabels=[r['family'] for r in rows],ylim=(23.7,-.7),xlim=(-.25,.47),xlabel='Paired regret difference, B2 − PRR');zero(a);panel(a,'a','All paired families · n = 24')
 a.text(.5,-.11,'Negative favours B2  |  Positive favours PRR',ha='center',transform=a.transAxes,fontsize=6)
 b.scatter([f(r,'B2') for r in rows],[f(r,'PRR') for r in rows],s=20,facecolors='none',edgecolors=BLUE);b.plot([0,.67],[0,.67],color='0.55',ls='--',lw=.6)
 b.set(xlim=(-.02,.67),ylim=(-.02,.67),aspect='equal',xlabel='B2 future regret',ylabel='PRR future regret');panel(b,'b','Paired regret levels')
 b.text(0,-.33,f"Marginal medians: B2 {s['median_b2']:.4f}; PRR {s['median_prr']:.4f}",transform=b.transAxes,fontsize=6)
 c.hlines(1,s['CI_low'],s['CI_high'],color=BLUE,lw=1);c.plot(s['mean_difference'],1,'o',color=BLUE,ms=4);c.plot(s['median_difference'],0,'D',color=GRAY,ms=3)
 c.set(yticks=[0,1],yticklabels=['Paired median','Mean (95% CI)'],ylim=(-.6,1.7),xlim=(-.06,.06),xlabel='B2 − PRR');zero(c);panel(c,'c','Primary contrast')
 c.text(.5,1.55,f"{s['mean_difference']:.4f} [{s['CI_low']:.4f}, {s['CI_high']:.4f}]",transform=c.transAxes,ha='center',fontsize=6)
 d.scatter([0,1,2],[s['wins'],s['ties'],s['losses']],color=GRAY,s=18);d.set(xticks=[0,1,2],xticklabels=['PRR wins','Ties','PRR losses'],ylim=(0,12),xlim=(-.4,2.4),yticks=[0,6,12],ylabel='Families');panel(d,'d','Outcome counts')
 for x,k in enumerate(['wins','ties','losses']):d.text(x,s[k]+.7,str(int(s[k])),ha='center',fontsize=6)
 fig.text(.65,.045,f"Different class choices: {int(s['choice_disagreement'])}/24\nDisagreement is not a win count.",fontsize=6,linespacing=1.6)
 fig.text(.10,.035,f"Mean regret: B2 {s['mean_b2']:.4f}; PRR {s['mean_prr']:.4f}\nRegret fractions; paired median = {s['median_difference']:g}. Eight ties remain at zero.",fontsize=6,linespacing=1.6)
 save(fig,'FIG5','figures/Fig5')
def fig6():
 s=summary('SourceData_Fig6_summary');rows=read('SourceData_Fig6');domains=read('SourceData_Fig6_domains');f25=read('SourceData_Fig6_F025')[0];omit=next(r for r in rows if r['removed_family']=='F025');water=next(r for r in read('SourceData_Fig6_domain_omissions') if r['removed_domain']=='Water')
 fig=canvas(170);a=fig.add_axes([.10,.76,.32,.12]);ad=fig.add_axes([.10,.54,.32,.10]);b=fig.add_axes([.66,.17,.29,.71]);c=fig.add_axes([.30,.19,.17,.19])
 a.scatter([s['tail_b2'],s['tail_prr']],[1,0],marker='o',color=GRAY,s=22);a.set(yticks=[0,1],yticklabels=['PRR','B2'],ylim=(-.5,1.6),xlim=(0,.4),xlabel='Upper-quarter mean regret');panel(a,'a','Strategy-specific tails')
 for y,k in [(1,'tail_b2'),(0,'tail_prr')]:a.text(s[k]+.012,y,f'{s[k]:.4f}',va='center',fontsize=6)
 ad.hlines(0,s['CI_low'],s['CI_high'],color=BLUE,lw=1);ad.plot(s['tail_difference'],0,'o',color=BLUE,ms=4);zero(ad);ad.set(xlim=(-.14,.23),ylim=(-1,1),yticks=[],xlabel='Tail contrast, B2 − PRR')
 ad.text(0,1.17,f"{s['tail_difference']:.4f} [{s['CI_low']:.4f}, {s['CI_high']:.4f}]",transform=ad.transAxes,fontsize=6)
 ad.text(0,-.80,'Own largest six of 24 per strategy;\npointwise secondary 95% interval.',transform=ad.transAxes,fontsize=6,linespacing=1.5)
 b.scatter([f(r,'mean_difference') for r in rows],range(24),s=17,facecolors='white',edgecolors=GRAY);i=next(i for i,r in enumerate(rows) if r['removed_family']=='F025');b.scatter(f(omit,'mean_difference'),i,s=55,facecolors='none',edgecolors=BLUE,linewidths=1)
 b.set(yticks=range(24),yticklabels=[r['removed_family'] for r in rows],ylim=(23.7,-.7),xlim=(-.020,.012),xlabel='Mean contrast after omission');zero(b);b.axvline(s['mean_difference'],color=BLUE,ls='--',lw=.7);panel(b,'b','Each family omitted in turn')
 b.text(.5,-.12,'Solid: zero; dashed: full-cohort mean\n23 retained families per omission',transform=b.transAxes,ha='center',fontsize=6,linespacing=1.4)
 order=['Built environment / energy','Environment / agriculture','Industrial / process','Water','Transportation / infrastructure'];dd=[next(r for r in domains if r['domain']==x) for x in order]
 labels=['Built environment / energy','Environment / agriculture','Industrial / process','Water','Transportation / infrastructure']
 c.scatter([f(r,'mean_difference') for r in dd],range(5),color=GRAY,s=20);zero(c);c.set(yticks=range(5),yticklabels=[x+' (n = '+r['families']+')' for x,r in zip(labels,dd)],ylim=(4.6,-.6),xlim=(-.045,.12),xlabel='Domain mean contrast');panel(c,'c','Descriptive domains')
 c.tick_params(axis='y',labelsize=5.5)
 fig.text(.10,.075,f"F025 retained in primary cohort: benefit {f(f25,'paired_difference'):.4f}; absolute share {100*f(f25,'absolute_share'):.2f}%\nWithout F025: mean {f(omit,'mean_difference'):.4f}, tail {f(omit,'tail_difference'):.4f}. Diagnostic only.\nWithout water: mean {f(water,'mean_difference'):.4f}, tail {f(water,'tail_difference'):.4f}. No domain inference.",fontsize=6,linespacing=1.6)
 save(fig,'FIG6','figures/Fig6')
def supplementary():
 sensitivity('SourceData_ExtendedDataFig1','SourceData_ExtendedDataFig1_magnitude','S_M','EDFIG1','figures/Supplementary')
 rows=read('SourceData_SupplementaryFig1');keys=sorted(set(r['dataset'] for r in rows));names={'A':'Indoor humidity','AirQuality':'Air Quality CO','Bristol_D':'Bristol temperature','Tetouan':'Tetouan demand'}
 fig=canvas(135);axs=fig.subplots(2,2);fig.subplots_adjust(left=.10,right=.96,top=.91,bottom=.16,hspace=.65,wspace=.27)
 for j,(ax,key) in enumerate(zip(axs.flat,keys)):
  rr=[r for r in rows if r['dataset']==key];conditions=sorted(set((int(r['L']),int(r['stride'])) for r in rr))
  for k,(length,stride) in enumerate(conditions):
   vals=[f(r,'normalized_delta') for r in rr if int(r['L'])==length and int(r['stride'])==stride];marker='o' if stride==1 else '^' if stride==length else 's'
   ax.scatter([k]*len(vals),vals,s=19,marker=marker,facecolors='none',edgecolors=BLUE)
  ax.axhline(0,color='0.4',lw=.6);ax.set(xticks=range(len(conditions)),xticklabels=[f'{l}\n{s}' for l,s in conditions],ylabel='Normalized MAE contrast');panel(ax,'abcd'[j],names.get(key,key))
 fig.text(.10,.055,'Each condition: three partition records; x labels give length (top) and stride (bottom), in grid observations.',fontsize=6)
 fig.text(.10,.025,'Circles: stride 1; squares: L/2; triangles: L. Focused legacy diagnostics; no causal overlap estimate.',fontsize=6)
 save(fig,'SUPPFIG1','figures/Supplementary')
 rows=read('SourceData_SupplementaryFig2');fig=canvas(125);axs=fig.subplots(2,4);fig.subplots_adjust(left=.10,right=.97,top=.90,bottom=.17,hspace=.62,wspace=.70)
 units={'A':'humidity points','Tetouan':'recorded demand units','AirQuality':'mg/m³','Bristol_D':'°C'}
 for j,key in enumerate(keys):
  for k,metric in enumerate(['MAE_change_from_G0','minimum_actual_separation_seconds']):
   ax=axs[k,j]
   for seed,marker,ls in [('11','o','-'),('23','s','--'),('37','^',':')]:
    rr=sorted([r for r in rows if r['dataset']==key and r['partition_seed']==seed],key=lambda r:f(r,'G_over_L'))
    ax.plot([f(r,'G_over_L') for r in rr],[f(r,metric) for r in rr],marker=marker,ls=ls,ms=3,mfc='none',color=GRAY,lw=.65)
   ax.set_xticks([0,1,4]);ax.axhline(0,color='0.7',lw=.4);ax.set_xlabel('Guard / L');panel(ax,'abcdefgh'[k*4+j],names.get(key,key) if k==0 else '')
   ax.set_ylabel(('ΔMAE ('+units.get(key,'native units')+')') if k==0 else 'Actual gap (s)');ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,3),useOffset=False)
 fig.text(.10,.045,'Lines join stored settings within a partition: ○ 11, □ 23, △ 37. Coincident records may reuse the same fit.',fontsize=6)
 save(fig,'SUPPFIG2','figures/Supplementary')
 rows=read('SourceData_SupplementaryFig3');s=summary('SourceData_Fig6_summary');fig=canvas(150);ax=fig.add_axes([.17,.17,.74,.73])
 ax.scatter([f(r,'tail_difference') for r in rows],range(24),s=18,facecolors='white',edgecolors=GRAY);i=next(i for i,r in enumerate(rows) if r['removed_family']=='F025');ax.scatter(f(rows[i],'tail_difference'),i,s=65,facecolors='none',edgecolors=BLUE)
 zero(ax);ax.axvline(s['tail_difference'],ls='--',color=BLUE,lw=.7);ax.set(yticks=range(24),yticklabels=[r['removed_family'] for r in rows],ylim=(23.7,-.7),xlim=(-.055,.075),xlabel='Tail contrast after omission, B2 − PRR');panel(ax,'a','All single-family tail omissions')
 fig.text(.17,.045,'Each omission retains 23 families; frozen fractional tail weighting. F025 remains in the primary cohort.\nSolid: zero; dashed: full-cohort tail contrast. These are influence diagnostics, not selection or tuning.',fontsize=6,linespacing=1.6)
 save(fig,'SUPPFIG3','figures/Supplementary')
def contact():
 fig=plt.figure(figsize=(11.7,16.5));gs=fig.add_gridspec(3,2,left=.03,right=.97,top=.97,bottom=.03,hspace=.08,wspace=.08)
 for i in range(1,7):
  ax=fig.add_subplot(gs[(i-1)//2,(i-1)%2]);p=next(R.glob(f'figures/*/FIG{i}_REVIEW.png'));ax.imshow(Image.open(p));ax.axis('off');ax.set_title(f'Fig. {i} · review overview',loc='left',fontsize=9)
 fig.savefig(R/'previews/M19_MAIN_FIGURES_CONTACT_SHEET.pdf');fig.savefig(R/'previews/M19_MAIN_FIGURES_CONTACT_SHEET.png',dpi=150);plt.close(fig)
if __name__=='__main__':
 fig1();sensitivity('SourceData_Fig2','SourceData_Fig2_magnitude','S_E','FIG2','figures/Fig2');fig3();fig4();fig5();fig6();supplementary();contact()
 with (R/'figure_export_inventory.csv').open('w',newline='',encoding='utf-8') as h:
  w=csv.DictWriter(h,fieldnames=['figure','file','width_mm','height_mm','format','dpi']);w.writeheader();w.writerows(exports)
 (R/'qa/text_bounds.json').write_text(json.dumps(bounds,indent=2),encoding='utf-8')
 print('Rendered six main and four supplementary figures. Text bounds warnings:',len(bounds))
