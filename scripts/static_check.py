from pathlib import Path
import ast,csv,json
root=Path(__file__).resolve().parents[1]
files=list((root/'src').rglob('*.py'))+list((root/'scripts').glob('*.py'))
for p in files:compile(ast.parse(p.read_text(encoding='utf-8')),str(p),'exec')
manifest=json.loads((root/'source_data/Source_Data_CSV/table_manifest.json').read_text(encoding='utf-8'))
for spec in manifest.values():assert (root/'source_data/Source_Data_CSV'/spec['file']).is_file()
print('PASS: syntax and table-input presence only; no scientific module executed.')
