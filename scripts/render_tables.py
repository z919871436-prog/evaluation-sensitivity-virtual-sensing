"""Complete editable HTML reader tables; Python-rendered review sheets."""
from render_all_figures import R,D,plt,Image
from matplotlib.backends.backend_pdf import PdfPages
import json,csv,html,re,textwrap,math
T=R/'tables';manifest=json.loads((D/'table_manifest.json').read_text(encoding='utf-8'))
CSS='''body{font:14px Arial,sans-serif;color:#171717;max-width:1500px;margin:40px auto;padding:0 22px}h1{font-size:22px;font-weight:600}h2{font-size:16px}p{line-height:1.6;max-width:1000px}table{border-collapse:collapse;width:100%;font-size:12px}th{text-align:left;border-top:1.5px solid #222;border-bottom:1px solid #222;padding:9px 8px;vertical-align:bottom}td{padding:7px 8px;vertical-align:top;border-bottom:.4px solid #ddd;overflow-wrap:anywhere}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}tr:last-child td{border-bottom:1px solid #222}thead{display:table-header-group}.scroll{overflow-x:auto}a{color:#00628b}@media print{body{margin:0;font-size:10pt;max-width:none}table{font-size:8pt}tr{break-inside:avoid}.scroll{overflow:visible}h1{break-after:avoid}}'''
def display(s):
 if isinstance(s,str) and re.match(r'^0\d',s):return s
 try:
  v=float(s)
  if not math.isfinite(v):return s
  if v==int(v) and abs(v)<1e7:return str(int(v))
  return format(v,'.6g')
 except (ValueError,TypeError):return str(s)
def clean(s):return re.sub(r'\[([^]]+)\]\(([^)]+)\)',r'\1',s)
def markup(s):
 escaped=html.escape(display(s));return re.sub(r'\[([^]]+)\]\((https?[^)]+)\)',r'<a href="\2">\1</a>',escaped)
def label(k):
 names={'family':'Family','model':'Model','view':'Validation view','seed':'Fit seed','native_mae':'MAE (native units)','mean_native_mae':'Seed-mean MAE (native units)','normalized_mae':'MAE / Q','normalized_excess':'Excess MAE / Q','native_excess':'Excess MAE (native units)','B2_minus_PRR':'B2 − PRR (fraction)','mean_difference':'Mean B2 − PRR (fraction)','tail_difference':'Tail B2 − PRR (fraction)','absolute_share':'Absolute share (fraction)','stabilized':'Stabilized regret (fraction)','ordinary':'Ordinary regret (fraction)','Q':'Target IQR (native units)','status':'Check status','stable_regret':'Stable regret (fraction)','removed_family':'Omitted family','removed_domain':'Omitted domain','upper_quarter_conditional_mean':'Upper-quarter mean (fraction)'}
 names.update({'mean_difference':'Mean contrast (fraction)','tail_difference':'Tail contrast (fraction)','B2':'B2 regret (fraction)','PRR':'PRR regret (fraction)','mean_CI_low':'95% lower limit','mean_CI_high':'95% upper limit','seed_sd_population':'Seed SD (native units)','prr':'Maximum view excess (native units)','prr_over_Q':'Maximum view excess / Q','mean':'Mean regret (fraction)','median':'Median regret (fraction)','maximum':'Maximum regret (fraction)','paired_difference':'Paired B2 − PRR (fraction)','oracle_native_mae':'Oracle MAE (native units)','denominator':'Regret denominator (native units)','floor':'Denominator floor (native units)','L_class':'Class MAE (native units)','L_oracle':'Oracle MAE (native units)','S_E':'S_E','S_M':'S_M','Observed S_E':'Observed S_E'})
 return names.get(k,k.replace('_',' ').capitalize())
inventory=[];links=[];previewpaths=[]
with PdfPages(R/'previews/SUPPLEMENT_TABLE_REVIEW_SHEETS.pdf') as pdf:
 for ident,meta in manifest.items():
  rows=list(csv.DictReader((D/meta['file']).open(encoding='utf-8')));fields=[k for k in rows[0] if not any(x in k for x in ['hash','sha256']) and k not in ['fit_id','numerical_event_id','provenance','manifest_index']];title=meta['title'].split('.**')[0]
  if 'removed_family' in fields:fields=['removed_family']+[k for k in fields if k!='removed_family']
  notes='All rows are retained. Numerical reader cells use up to six significant digits; the linked CSV retains stored precision. Native-unit losses must not be pooled across tasks. Families are analysis units; fitting seeds and validation views are technical repetitions.'
  if ident.startswith('S12A'):notes+=' Eligibility is labeled S12A to resolve the draft’s duplicate Table 13; no eligibility decision changed.'
  if ident.startswith('S20'):notes+=' Domain summaries are descriptive, including single-family domains; no inferential domain interval is implied.'
  if ident.startswith('S19'):notes+=' Every primary estimate retains F025. Omissions are frozen influence diagnostics, not cohort selection.'
  if ident=='S16_2':notes+=' Contrast is the named comparator minus PRR, not always B2 minus PRR. B2 remains primary; the other comparisons are secondary.'
  notes+=' Abbreviations: MAE, mean absolute error; Q, calibration target interquartile range; SD, standard deviation; R/C/P, random/chronological/support-purged validation; PRR, frozen minimax-regret selector; RF, random forest; HGB, histogram gradient boosting; MLP, multilayer perceptron; LSTM, long short-term memory. Hashes and execution identifiers remain only in the companion CSV.'
  if int(re.search(r'\d+',ident).group())<=12:notes+=' These original reader rows retain their approved rounding. Full-precision analytical companions are mapped in SOURCE_DATA_DICTIONARY.md; the reader-data CSV is not a substitute for those records.'
  if ident.startswith('S16') or ident.startswith('S18'):notes+=' Selector S1 aliases B5 and is distinct from evaluation arm S1; selector S2 minimizes maximum raw view loss.'
  def header(k):return {'R':'R-selected class','C':'C-selected class','P':'P-selected class','PRR':'PRR-selected class'}.get(k,label(k)) if ident=='S16_5' else label(k)
  cells=[]
  for row in rows:
   line=[]
   for k in fields:
    s=row.get(k,'');numeric=False
    try:float(s);numeric=True
    except (ValueError,TypeError):pass
    line.append('<td'+(' class="num"' if numeric else '')+'>'+markup(s)+'</td>')
   cells.append('<tr>'+''.join(line)+'</tr>')
  content=f'<!doctype html><meta charset="utf-8"><title>Supplementary Table {ident}</title><style>{CSS}</style><h1>Supplementary Table {ident.replace("_",".")}</h1><h2>{html.escape(title)}</h2><p>{notes}</p><p>{len(rows)} records · <a href="../source_data/Source_Data_CSV/{meta["file"]}">CSV companion</a> · <a href="../source_data/Source_Data_CSV/SOURCE_DATA_DICTIONARY.md">Field definitions and precision</a> · <a href="index.html">Table index</a></p><div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(header(k))+'</th>' for k in fields)+'</tr></thead><tbody>'+''.join(cells)+'</tbody></table></div>'
  (T/(ident+'.html')).write_text(content,encoding='utf-8');links.append(f'<li><a href="{ident}.html">{ident.replace("_",".")} — {html.escape(title)}</a> ({len(rows)} records)</li>')
  # Review sheets show representative layout only; complete table is the linked HTML.
  chosen=[k for k in fields if 'hash' not in k and 'sha256' not in k and k not in ['fit_id','numerical_event_id','provenance','model_sha256','preprocessing_sha256']][:6]
  preview=rows[:12];fig=plt.figure(figsize=(11.7,8.3));ax=fig.add_axes([.04,.16,.92,.66]);ax.axis('off')
  fig.text(.04,.94,f'Supplementary Table {ident.replace("_",".")}',fontsize=12,weight='bold')
  fig.text(.04,.89,textwrap.fill(title,115),fontsize=9,va='top')
  vals=[[textwrap.fill(clean(display(row.get(k,''))),85 if len(chosen)==2 else 50 if len(chosen)==3 else 26) for k in chosen] for row in preview]
  headers=[textwrap.fill(header(k),22) for k in chosen]
  tb=ax.table(cellText=vals,colLabels=headers,loc='upper left',cellLoc='left',bbox=[0,0,1,1]);tb.auto_set_font_size(False);tb.set_fontsize(7)
  for (i,j),cell in tb.get_celld().items():
   cell.set_facecolor('white');cell.visible_edges='B';cell.set_edgecolor('.7');cell.set_linewidth(.35)
   if i==0:cell.set_text_props(weight='bold');cell.visible_edges='TB';cell.set_edgecolor('.2');cell.set_linewidth(.6)
  fig.text(.04,.09,f'Layout preview: first {len(preview)} of {len(rows)} records; up to six columns shown. Complete editable table: {ident}.html.',fontsize=8)
  fig.text(.04,.05,'Full definitions and access notes accompany the complete HTML table and Source Data dictionary.',fontsize=7,va='top')
  pdf.savefig(fig);pp=R/'previews'/f'TABLE_{ident}_PREVIEW.png';fig.savefig(pp,dpi=100);plt.close(fig);previewpaths.append(pp)
  inventory.append(dict(table=ident,title=title,records=len(rows),source=meta['source'],source_data=meta['file'],reader_table='tables/'+ident+'.html',full_rows_retained='YES',precision='6 significant digits; exact CSV',preview_scope='First12 rows / first6 reader columns; not complete table PDF'))
(T/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><style>{CSS}</style><h1>Supplementary tables</h1><p>Complete editable reader tables and full-precision derived CSV companions. S13–S22 have named subparts. No new analysis has been performed. S12A preserves candidate eligibility separately from S13 validation losses.</p><ol>'+''.join(links)+'</ol>',encoding='utf-8')
with (R/'supplement_table_inventory.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(inventory[0]));w.writeheader();w.writerows(inventory)
for page in range(0,len(previewpaths),6):
 fig,axs=plt.subplots(3,2,figsize=(14,15));fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01,wspace=.01,hspace=.01)
 for ax in axs.flat:ax.axis('off')
 for ax,p in zip(axs.flat,previewpaths[page:page+6]):ax.imshow(Image.open(p))
 fig.savefig(R/'previews'/f'TABLE_CONTACT_{page//6+1}.png',dpi=130);plt.close(fig)
print('Complete HTML table parts:',len(inventory),'Review sheets:',len(previewpaths))
