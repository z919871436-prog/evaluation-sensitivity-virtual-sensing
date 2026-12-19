"""Draw seven figures from stored designs and aggregate data only. Copyright 2026 Gezhi Zhao."""
from pathlib import Path
import csv,os,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent
O=root if root.name=='Figures' else root/'artwork'
O.mkdir(exist_ok=True)
def read(x):
 with (root/'rebuilt'/(x+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def page(h):return plt.figure(figsize=(183/25.4,h/25.4),facecolor='white')
def box(fig,rect,w,h):
 a=fig.add_axes(rect);a.set(xlim=(0,w),ylim=(h,0));a.axis('off');return a
ink='#152D40';gray='#405768';blue='#176A91';teal='#007969';rust='#A64C23';line='#CDD9DD'
mpl.rcParams.update({'font.family':('Arial' if any(t.name=='Arial' for t in mpl.font_manager.fontManager.ttflist) else 'DejaVu Sans'),'font.size':7.5,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'virtual-sensing','axes.unicode_minus':True})
def label(a,x,y,s,size=7.5,c=ink,b=False,ha='left'):
 a.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.40)
def rule(a,x,y,u,v,c=line,lw=.65):a.plot([x,u],[y,v],color=c,lw=lw,solid_capstyle='butt')
def save(fig,name):
 fig.canvas.draw()
 fig.savefig(O/(name+'.svg'),metadata={'Date':None})
 fig.savefig(O/(name+'.pdf'),metadata={'CreationDate':None})
 fig.savefig(O/(name+'.png'),dpi=600)
 fig.savefig(O/(name+'_view.png'),dpi=300)
 fig.savefig(O/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 plt.close(fig)
data=json.loads((root/'inputs/design_figure.json').read_text(encoding='utf-8'))
points=read('fig7_points')
assert data['families']==len(points)==24 and data['matched']==23
assert data['tuned']==11232 and data['adapted']==572 and data['ablation']==0
with (root/'inputs/design.csv').open(encoding='utf-8-sig') as f:assert data['changed']==sum(int(r['W_E2'])<4 for r in csv.DictReader(f))==11
def architecture():
 fig=page(148);a=box(fig,[.013,.012,.974,.976],504,410)
 def heading(y,letter,title,col):
  rule(a,0,y,504,y,col,1.2);label(a,1,y+13,letter,10,ink,True);label(a,18,y+13,title,9,col,True)
 def band(y,h,c):a.add_patch(Rectangle((0,y),504,h,facecolor=c,edgecolor='none'))
 def cell(x,y,title,body,col):
  label(a,x,y,title,8,col,True);label(a,x,y+22,body,7.6)
 heading(3,'a','Original comparisons across 24 source families',blue)
 label(a,18,34,'One reconstruction task per family   /   Ridge, random forest and LSTM',8,gray)
 band(48,58,'#EEF5F9')
 for x in (168,336):rule(a,x,54,x,100)
 cell(9,61,'Evaluation sensitivity','Random vs chronological (24)\nMatched test endpoints (23)',blue)
 cell(178,61,'Early prediction','Predict sensitivity from early data\nLeave one family out at a time',blue)
 cell(346,61,'Retrospective opportunity','Rank models by error and compare\ndefaults with the observed best',blue)
 heading(121,'b','Prespecified selection in the same families',teal)
 label(a,18,152,'Five classes   /   Add histogram gradient boosting and a multilayer perceptron',8,gray)
 band(166,15,'#E4F3EF');a.add_patch(Rectangle((377,166),127,15,facecolor='#F4EAE3',edgecolor='none'))
 label(a,8,173.5,'History H   /   select, then refit all five classes',7.6,teal,True)
 label(a,385,173.5,'Later block F   /   score',7.6,rust,True)
 for x,t,b in [(8,'Validate','Random (R)\nChronological (C)\nPurged time split (P)'),(134,'Commit choices','PRR uses R, C and P\nB2 uses C\nB3 uses P'),(258,'Refit on H','Fix all five models\nPredict at F endpoints\nwith targets withheld'),(385,'Reveal F targets','Score predictions\nCompute the oracle\nand relative regret')]:
  label(a,x,195,t,8,ink,True);label(a,x,222,b,7.35)
 for x in (106,231,356):a.annotate('',xy=(x+18,195),xytext=(x,195),arrowprops=dict(arrowstyle='-|>',color=teal,lw=.9,mutation_scale=8))
 label(a,8,253,'Arrows show data access order within the selection experiment.',7.3,gray)
 heading(272,'c','Exploratory extensions after the later records had been examined',rust)
 label(a,18,303,'Same 24 families, history and future endpoints   /   No independent confirmation cohort',8,gray)
 band(318,69,'#FAF3EE')
 for x in (168,336):rule(a,x,324,x,381)
 for x,t,b in [(9,'Remove R','Compare three and two views\nusing saved validation losses\nand future scores. No new fits.'),(178,'Tune within history','Nested tuning and neural\nearly stopping at W = 4.\n11,232 new fits.'),(346,'Shorten input windows','Adapt length to cadence in 11\nfamilies. Reuse 13 unchanged\nfamilies. 572 new fits.')]:
  label(a,x,331,t,8,rust,True);label(a,x,358,b,7.5)
 label(a,8,401,'Rows follow the study sequence. Columns within a and c show separate questions.',7.4,gray)
 save(fig,'Fig1')
stats={(r['population'],r['contrast']):r for r in read('intervals')}
def integrated():
 fig=page(172)
 def pane(k,title,metric,direction):
  a=box(fig,[.009+(k%2)*.505,.518-(k//2)*.5,.476,.47],246,225)
  label(a,1,7,'abcd'[k],10,ink,True);label(a,15,7,title,8.8,ink,True);rule(a,1,18,245,18,ink,.7)
  label(a,1,29,metric,8.1,ink,True);label(a,1,42,direction,7.9,gray)
  label(a,1,55,'24 families per row   /   Mean and 95% bootstrap CI',7.9,gray)
  return a
 def strip(a,entries,xlim,ticks,top,bottom,col):
  x=lambda v:48+(v-xlim[0])/(xlim[1]-xlim[0])*191
  h=(bottom-top)/len(entries)
  for t in ticks:
   rule(a,x(t),top,x(t),bottom,ink if t==0 else line,.75 if t==0 else .45)
   label(a,x(t),bottom+9,f'{t:g}'.replace('-','−'),7.9,gray,ha='center')
  rule(a,48,bottom,239,bottom,gray)
  for i,(name,field,tag,metric) in enumerate(entries):
   s=stats[tag,metric];vals=[float(t[field]) for t in points]
   mid=top+(i+.5)*h;label(a,1,mid,name,7.9,ink,True)
   assert min(vals)>xlim[0] and max(vals)<xlim[1]
   # Place marks on separate tracks only where projected points would cover each other.
   tracks=[]
   for v in sorted(vals):
    u=x(v)
    j=next((j for j,b in enumerate(tracks) if u-b>=3.3),len(tracks))
    if j==len(tracks):tracks.append(u)
    else:tracks[j]=u
    y=mid-h*.145+((-1)**j)*((j+1)//2)*min(2.5,(h*.61)/24)
    a.scatter(u,y,s=5 if len(entries)>3 else 8,facecolors=col,edgecolors='white',linewidths=.26,alpha=.72,zorder=3)
   lo,m,hi=[x(float(s[k])) for k in ('mean_ci_low','mean','mean_ci_high')]
   yy=mid+h*.33
   rule(a,lo,yy,hi,yy,ink,1.2)
   for u in [lo,hi]:rule(a,u,yy-2,u,yy+2,ink,.8)
   a.scatter(m,yy,s=17,marker='D',c=ink,edgecolors='white',linewidths=.38,zorder=5)
 a=pane(0,'Prediction after tuning','Future MAE reduction / Q','Positive favours tuning. ‘All’ is the five-class mean.')
 es=[(m,'E1_'+m,'E1',m+'_fixed_minus_new_over_Q') for m in ['Ridge','RF','HGB','MLP','LSTM']]
 es.append(('All','quality_E1','E1','mean_normalized_quality_improvement'))
 strip(a,es,(-.85,4.95),[0,1,2,3,4],65,208,blue)
 a=pane(1,'Validation gaps after tuning','Reduction in absolute MAE gap / Q','Positive indicates a narrower five-class mean gap.')
 es=[(m.replace('-','–'),m,'E1',m+'_absolute_gap_reduction_over_Q') for m in ['R-C','R-P','C-P']]
 strip(a,es,(-.35,3.85),[0,1,2,3],65,208,blue)
 a=pane(2,'Selection within each procedure','B2 − PRR future regret (unitless)','Positive favours PRR. Each row uses its own oracle.')
 strip(a,[('Fixed','fixed','original','B2_minus_RCP'),('Tuned','E1','E1','B2_minus_PRR'),('Adapted','E2','E2','B2_minus_PRR')],(-.37,.47),[-.3,-.15,0,.15,.3,.45],65,208,teal)
 a=pane(3,'Removing random validation','RCP − CP future regret (unitless)','Positive favours removing R. Negative favours retaining R.')
 strip(a,[('Paired','remove_R','E3','RCP_minus_CP')],(-.48,.24),[-.4,-.2,0,.2],65,112,rust)
 label(a,1,142,'Regret by rule   /   Lower is better',8,ink,True)
 tail={r['rule']:r for r in read('tails') if r['population']=='E3'}
 for i,row in enumerate([['Views','Mean','Median','Worst six']]+[[k]+[f"{float(tail[k+'_PRR'][n]):.4f}" for n in ('mean','median','worst_quarter_mean')] for k in ['RCP','CP']]):
  for j,(x,t) in enumerate(zip([1,94,160,239],row)):label(a,x,159+i*16,t,8.1,ink,i==0 or j==0,'right' if j else 'left')
  rule(a,1,166+i*16,239,166+i*16)
 label(a,1,213,'Worst six is the mean of each rule’s six largest regrets.',7.9,gray)
 save(fig,'Fig7')

# Adapted from the original BSD-3-Clause plotting code by Gezhi Zhao.
# The plotting layer reads stored numeric fields without changing their names.
from matplotlib import ticker
D=root/'inputs/legacy'
def legacy_read(name):
 with (D/(name+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def summary(name):return {r['metric']:float(r['value']) for r in legacy_read(name)}
registry=legacy_read('Family_Registry')
BLUE='#0072B2';GRAY='#424242';TEAL='#007D63';PURPLE='#8B577A'
COL={'Ridge':GRAY,'RF':TEAL,'LSTM':PURPLE};MARK={'Ridge':'o','RF':'s','LSTM':'^'}
def f(r,k):return float(r[k])
def canvas(h=150):return plt.figure(figsize=(183/25.4,h/25.4))
def panel(ax,letter,title=''):
 ax.text(-.135 if len(ax.figure.axes)==4 and ax.figure.get_figheight()>6.4 else -.10,1.035,letter,transform=ax.transAxes,weight='bold',fontsize=8,va='bottom')
 if title:ax.set_title(title,loc='left',pad=10)
 ax.tick_params(width=.6,length=2)
def zero(ax):ax.axvline(0,color='0.45',lw=.6,zorder=0)
def sensitivity(name,mag,field,output,folder):
 data=legacy_read(name);m={r['family_id']:r[field] for r in legacy_read(mag)};used=[r for r in registry if r['family_id'] in m]
 fig=canvas(165);axes=fig.subplots(1,4,sharey=True);fig.subplots_adjust(left=.30,right=.975,bottom=.13,top=.91,wspace=.22)
 if output=='EDFIG1':fig.set_size_inches(180/25.4,165/25.4)
 for j,ax in enumerate(axes):
  model=['Ridge','RF','LSTM',field][j];panel(ax,'abcd'[j],model if j<3 else ('$S_{E}$' if field=='S_E' else '$S_{M}$'))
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
 fig.text(.32,.01,'Symmetric-log axes; linear within ±0.1. '+('Positive contrasts favour random evaluation.' if output=='FIG2' else 'Positive contrast favours C1.'),fontsize=6)
 save(fig,'Fig2' if output=='FIG2' else 'SuppFig1')
def fig3():
 data=legacy_read('SourceData_Fig3');s=legacy_read('SourceData_Fig3_summary')[0];cor=next(r for r in legacy_read('SourceData_Fig3_correlation') if abs(float(r['Spearman'])+.3391)<.001)
 fig=canvas(119);a,b=fig.subplots(1,2);fig.subplots_adjust(left=.09,right=.97,bottom=.336,top=.89,wspace=.32)
 for r in data:
  a.plot([f(r,'true_S_E')]*2,[f(r,'primary_prediction'),f(r,'mean_baseline_prediction')],color='0.75',lw=.5)
 a.scatter([f(r,'true_S_E') for r in data],[f(r,'primary_prediction') for r in data],s=20,marker='o',facecolors='none',edgecolors=BLUE,label='Three-descriptor predictor')
 a.scatter([f(r,'true_S_E') for r in data],[f(r,'mean_baseline_prediction') for r in data],s=12,marker='x',color=GRAY,label='Training-family mean')
 b.scatter([f(r,'baseline_absolute_error') for r in data],[f(r,'primary_absolute_error') for r in data],s=20,facecolors='none',edgecolors=BLUE)
 for ax,lim in [(a,8),(b,6.6)]:
  ax.plot([0,lim],[0,lim],ls='--',color='0.55',lw=.7,label='Identity reference');ax.set(xlim=(-.15,lim),ylim=(-.15,lim),aspect='equal')
 panel(a,'a','Held-out predictions · n = 24');panel(b,'b','Paired absolute errors · n = 24')
 a.set(xlabel='Observed $S_{E}$',ylabel='Predicted $S_{E}$');b.set(xlabel='Baseline absolute error',ylabel='Predictor absolute error')
 a.legend(loc='upper left',fontsize=5.8)
 fig.text(.09,.15,f"Predictor Spearman = {f(cor,'Spearman'):.4f}\nConditional 95% interval [{f(cor,'Spearman_CI_lower'):.4f}, {f(cor,'Spearman_CI_upper'):.4f}]",linespacing=1.7)
 fig.text(.56,.11,f"LOFO MAE: predictor {f(s,'primary_MAE'):.4f}; baseline {f(s,'baseline_MAE'):.4f}\nMean error improvement {f(s,'mean_improvement'):.4f}\nConditional 95% interval [{f(s,'improvement_CI_lower'):.4f}, {f(s,'improvement_CI_upper'):.4f}]",linespacing=1.7,fontsize=6.5)
 fig.text(.09,.04,'All 24 folds; identity lines are not regression fits. Units: sensitivity in calibration-IQR units.',fontsize=6.5)
 save(fig,'Fig3')
def fig5():
 rows=legacy_read('SourceData_Fig5');s=summary('SourceData_Fig5_summary');fig=canvas(170)
 a=fig.add_axes([.10,.19,.37,.70]);b=fig.add_axes([.65,.60,.29,.29]);c=fig.add_axes([.65,.32,.29,.13]);d=fig.add_axes([.65,.13,.29,.10])
 a.hlines(range(24),0,[f(r,'B2_minus_PRR') for r in rows],color='0.70',lw=.7);a.scatter([f(r,'B2_minus_PRR') for r in rows],range(24),s=18,facecolors='white',edgecolors=BLUE,zorder=3)
 a.set(yticks=range(24),yticklabels=[r['family'] for r in rows],ylim=(23.7,-.7),xlim=(-.25,.47),xlabel='Paired regret difference, B2 − PRR');zero(a);panel(a,'a','All paired families · n = 24')
 a.text(.5,-.11,'Negative favours B2  |  Positive favours PRR',ha='center',transform=a.transAxes,fontsize=6)
 b.scatter([f(r,'B2') for r in rows],[f(r,'PRR') for r in rows],s=20,facecolors='none',edgecolors=BLUE);b.plot([0,.67],[0,.67],color='0.55',ls='--',lw=.6)
 b.set(xlim=(-.02,.67),ylim=(-.02,.67),aspect='equal',xlabel='B2 future regret',ylabel='PRR future regret');panel(b,'b','Paired regret levels')
 b.text(0,-.257,f"Marginal medians: B2 {s['median_b2']:.4f}; PRR {s['median_prr']:.4f}",transform=b.transAxes,fontsize=6)
 c.hlines(1,s['CI_low'],s['CI_high'],color=BLUE,lw=1);c.plot(s['mean_difference'],1,'o',color=BLUE,ms=4);c.plot(s['median_difference'],0,'D',color=GRAY,ms=3)
 c.set(yticks=[0,1],yticklabels=['Paired median','Mean (95% CI)'],ylim=(-.6,1.7),xlim=(-.06,.06),xlabel='B2 − PRR');zero(c);panel(c,'c','Primary contrast')
 c.text(.5,1.42,f"{s['mean_difference']:.4f} [{s['CI_low']:.4f}, {s['CI_high']:.4f}]",transform=c.transAxes,ha='center',fontsize=6)
 d.scatter([0,1,2],[s['wins'],s['ties'],s['losses']],color=GRAY,s=18);d.set(xticks=[0,1,2],xticklabels=['PRR wins','Ties','PRR losses'],ylim=(0,12),xlim=(-.4,2.4),yticks=[0,6,12],ylabel='Families');panel(d,'d','Outcome counts')
 for x,k in enumerate(['wins','ties','losses']):d.text(x+.105,s[k],str(int(s[k])),ha='left',va='center',fontsize=6.4)
 fig.text(.65,.045,f"Different class choices: {int(s['choice_disagreement'])}/24\nDisagreement is not a win count.",fontsize=6,linespacing=1.6)
 fig.text(.10,.035,f"Mean regret: B2 {s['mean_b2']:.4f}; PRR {s['mean_prr']:.4f}\nRegret fractions; paired median = {s['median_difference']:.4f}. Eight ties remain at zero.",fontsize=6,linespacing=1.6)
 save(fig,'Fig5')
def guards():
 keys=['A','AirQuality','Bristol_D','Tetouan']
 names={'A':'Indoor humidity','AirQuality':'Air Quality CO','Bristol_D':'Bristol temperature','Tetouan':'Tetouan demand'}
 rows=legacy_read('SourceData_SupplementaryFig2');fig=canvas(139);axs=fig.subplots(2,4);fig.subplots_adjust(left=.10,right=.97,top=.895,bottom=.17,hspace=.60,wspace=.88)
 units={'A':'humidity points','Tetouan':'recorded demand units','AirQuality':'mg/m³','Bristol_D':'°C'}
 for j,key in enumerate(keys):
  for k,metric in enumerate(['MAE_change_from_G0','minimum_actual_separation_seconds']):
   ax=axs[k,j]
   for seed,marker,ls in [('11','o','-'),('23','s','--'),('37','^',':')]:
    rr=sorted([r for r in rows if r['dataset']==key and r['partition_seed']==seed],key=lambda r:f(r,'G_over_L'))
    ax.plot([f(r,'G_over_L') for r in rr],[f(r,metric) for r in rr],marker=marker,ls=ls,ms=3,mfc='none',color=GRAY,lw=.65)
   ax.set_xticks([0,1,4]);ax.axhline(0,color='0.7',lw=.4);ax.set_xlabel('Guard / L')
   ax.tick_params(width=.6,length=2,labelsize=7)
   ax.text(-.28,1.11,'abcdefgh'[k*4+j],transform=ax.transAxes,fontsize=8.5,fontweight='bold',va='bottom')
   if k==0:ax.text(.5,1.11,names[key],transform=ax.transAxes,fontsize=7.4,ha='center',va='bottom')
   ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
   ax.yaxis.get_offset_text().set_fontsize(7)
   ax.set_ylabel(('ΔMAE ('+units.get(key,'native units')+')') if k==0 else 'Actual gap (s)');ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,3),useOffset=False)
 fig.text(.10,.045,'Lines join stored settings within a partition: ○ 11, □ 23, △ 37. Coincident records may reuse the same fit.',fontsize=7.2)
 save(fig,'SuppFig3')

def original():
 mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':7,'axes.labelsize':7.8,'axes.titlesize':7.8,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':6,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'lines.linewidth':.7,'savefig.facecolor':'white','figure.facecolor':'white','axes.unicode_minus':True})
 sensitivity('SourceData_Fig2','SourceData_Fig2_magnitude','S_E','FIG2','')
 sensitivity('SourceData_ExtendedDataFig1','SourceData_ExtendedDataFig1_magnitude','S_M','EDFIG1','')
 fig3()
 mpl.rcParams.update({'axes.labelsize':7,'axes.titlesize':7})
 fig5()
 mpl.rcParams.update({'font.size':7.3,'axes.labelsize':7.3,'axes.titlesize':7.5,'ytick.labelsize':7,'xtick.labelsize':7})
 guards()
if __name__=='__main__':
 architecture()
 integrated()
 original()
