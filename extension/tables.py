from pathlib import Path
import numpy as np
import pandas as pd
import csv
C=Path(__file__).resolve().parent
U=C/'rebuilt'
S=C/'inputs'
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
buf=[]
def add(x):buf.append(x.strip())
def table(n,caption,head,body):
 add(f'### Supplementary Table {n} | '+caption)
 def row(x):return '| '+' | '.join(map(str,x))+' |'
 add('\n'.join([row(head),row(['---']*len(head))]+[row(v) for v in body]))
def fm(x,d=5):
 y=f'{float(x):.{d}f}';return y.replace('-','−') if float(y) else f'{0:.{d}f}'
def fms(r,*keys):return [fm(r[k]) for k in keys]
rec=rows(U/'intervals.csv');pt=rows(U/'fig7_points.csv');fs=[r['family'] for r in pt];models=['Ridge','RF','HGB','MLP','LSTM']
gap=pd.read_csv(S/'E1_gap.csv');g=gap.groupby(['family','pair']).mean(numeric_only=True)
families={e:{r['family']:r for r in rows(C/f'inputs/{e}_family_results.csv')} for e in ['E1','E2','E3']}

table(14,'Ordered tuning configurations',['Parameter','First','Second','Third','Fourth'],[
 ['Ridge penalty','0.01','0.1','1','10'],['RF depth, minimum leaf','8, 5','12, 5','12, 20','20, 20'],['HGB rate, iterations, leaves','0.05, 100, 15','0.05, 300, 31','0.1, 100, 31','0.1, 300, 15'],['MLP and LSTM rate, decay','0.0003, 0','0.0003, 0.0001','0.001, 0','0.001, 0.0001']])

def summaryrow(r,k):return [k,*fms(r,'mean','mean_ci_low','mean_ci_high','median'),'/'.join(r[x] for x in ['positive','zero','negative'])]
head=['Contrast','Mean','Low','High','Median','+/0/−']
table(15,'Future error reductions in calibration units',head,[summaryrow(r,('Tune ' if r['population']=='E1' else 'Adapt ')+r['contrast'].split('_')[0]) for r in rec if '_fixed_minus_new' in r['contrast']])

def vec(t):
 rc,rp,cp=[t.loc[k] for k in ('R-C','R-P','C-P')]
 return [fm(x) for x in [rc.left_reduction,rc.right_reduction,rp.right_reduction,rc.gap_reduction,rp.gap_reduction,cp.gap_reduction]]
gh=['Class','R','C','P','R–C','R–P','C–P']
table(16,'Mean validation reductions by class, fixed minus tuned in Q units',gh,[[m,*vec(gap[gap.model==m].groupby('pair').mean(numeric_only=True))] for m in models]+[['All',*vec(gap.groupby('pair').mean(numeric_only=True))]])

table(17,'Family validation reductions, fixed minus tuned in Q units',['Family']+gh[1:],[[f,*vec(g.loc[f])] for f in fs])

sp={(x['family'],x['split']):x for x in rows(S/'E2_span.csv')}
def span(f,v,z):
 r=sp[f,v];nums=[float(r[z+'_'+k+'_s']) for k in ('min','median','max')];unit='d' if f=='F049' else ''
 vals=[f"{x/86400:g}" if unit else f"{x:.2f}".rstrip('0').rstrip('.') for x in nums]
 return ('/'.join(vals) if len(set(vals))>1 else vals[0])+unit
table(18,'Timestamp spans for historical and future windows',['Family','Step (s)','W','H fixed','H policy','F fixed','F policy'],[[f,int(float(sp[f,'H']['cadence_s'])),sp[f,'H']['W_policy'],*[span(f,v,z) for v in ['H','F'] for z in ['fixed','policy']]] for f in fs])

names={'B2_minus_PRR':'B2−PRR','B3_minus_PRR':'B3−PRR','change_B2_minus_PRR':'Δ B2−PRR','change_B3_minus_PRR':'Δ B3−PRR','mean_normalized_quality_improvement':'MAE gain','RCP_minus_CP':'RCP−CP','B2_minus_CP':'B2−CP','B3_minus_CP':'B3−CP','B2_minus_RCP':'B2−RCP','B3_minus_RCP':'B3−RCP'}
tag={'E1':'Tune','E2':'Adapt','short':'Short','E3':'Views'}
table(19,'Family contrasts and pointwise 95% intervals for their means',head,[summaryrow(r,tag[r['population']]+' '+names[r['contrast']]) for r in rec if r['population'] in tag and r['contrast'] in names])

table(20,'Future prediction and selection by family',['Family','Tune gain','Adapt gain','Fixed B2−PRR','Tune B2−PRR','Adapt B2−PRR','RCP−CP'],[[x['family'],*fms(x,'quality_E1','quality_E2','fixed','E1','E2','remove_R')] for x in pt])

ch={(x['family'],x['rule']):x for x in rows(C/'inputs/E3_choices.csv')}
table(21,'Selected classes and paired regret differences against CP',['Family','RCP','CP','B2','B3','RCP−CP','B2−CP','B3−CP'],[[f,*[ch[f,k]['model'] for k in ('RCP_PRR','CP_PRR','B2','B3')],*fms(families['E3'][f],'RCP_minus_CP','B2_minus_CP','B3_minus_CP')] for f in fs])

table(22,'Marginal regret for each rule and procedure',['Procedure','Rule','Mean','Median','75th','90th','Max','Worst quarter'],[[tag[r['population']],r['rule'].replace('_PRR',''),*fms(r,'mean','median','q75','q90','max','worst_quarter_mean')] for r in rows(U/'tails.csv')])

inf={(x['population'],x['contrast'],x['omitted']):x['remaining'] for x in rows(U/'influence.csv')}
qual='mean_normalized_quality_improvement'
table(23,'Mean after omitting the indicated family',['Omit','Tune gain','Tuned B2−PRR','Adapt gain','Short gain','Adapt B2−PRR','RCP−CP'],[[f,*[fm(inf[k,m,f]) if (k,m,f) in inf else '–' for k,m in [('E1',qual),('E1','B2_minus_PRR'),('E2',qual),('short',qual),('E2','B2_minus_PRR'),('E3','RCP_minus_CP')]]] for f in fs])

desc=['Mean predictor distance','Target distance','Mean error change','C–F rank discordance','View rank discordance','R support overlap','Older minus recent']
table(24,'Spearman associations with the benefit of removing R',['Diagnostic','Information','Rank correlation','Low','High'],[[d,cat,*fms(r,'rho','low','high')] for d,cat,r in zip(desc,['Future inputs','Future targets','Future errors','Future errors','History','History','Future errors'],rows(U/'correlations.csv'))])

assert len(buf)==22
(U/'Tables14-24.md').write_text('\n\n'.join(buf)+'\n',encoding='utf8')
print('11 supplementary tables rebuilt')
