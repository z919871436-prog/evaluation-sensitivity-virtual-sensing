"""Four more publication figures and the original table data."""
import sys, json, csv
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'scripts'))
import render_all_figures as legacy
legacy.R = root/'artwork'
legacy.R.mkdir(exist_ok=True)
(legacy.R/'previews').mkdir(exist_ok=True)
names = dict(FIG4='Fig4',FIG6='Fig6',SUPPFIG1='SuppFig2',SUPPFIG3='SuppFig4')
save = legacy.save
def export(fig,name,folder):
    if name not in names:
        legacy.plt.close(fig)
        return
    save(fig,name,'')
    for old,new in [('_REVIEW.png','.png'),('_FINAL.pdf','.pdf'),('_FINAL.svg','.svg')]:
        (legacy.R/(name+old)).replace(legacy.R/(names[name]+new))
legacy.save=export
legacy.fig4()
legacy.fig6()
legacy.supplementary()
manifest=json.loads((legacy.D/'table_manifest.json').read_text(encoding='utf-8'))
out=root/'rebuilt'
out.mkdir(exist_ok=True)
with (out/'Tables1-13.md').open('w',encoding='utf-8') as dest:
    for n in range(1,14):
        r=manifest['S'+str(n) if n!=13 else 'S12A_Eligibility']
        with (legacy.D/r['file']).open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.reader(stream))
        assert len(rows)==int(r['rows'])+1
        if n==1:
            with (root.parent/'config/task_registry.csv').open(encoding='utf-8-sig') as f:
                registry={v['name']:v for v in csv.DictReader(f)}
            rows[0].insert(0,'Family ID')
            for row in rows[1:]:
                spec=registry[row[0]]
                assert spec['source_url'] in row[-1]
                row.insert(0,spec['family_id'])
        dest.write(f"### Supplementary Table {n} | {r['title']}\n\n")
        for j,row in enumerate(rows):
            dest.write('| '+' | '.join(x.replace('|',r'\|').replace('\n',' ') for x in row)+' |\n')
            if j==0:dest.write('|'+'---|'*len(row)+'\n')
        dest.write('\n')
print('Four additional figures and thirteen source tables. Text bounds:',legacy.bounds)

