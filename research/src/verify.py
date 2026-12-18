"""Validate manuscript structure, evidence completeness and LaTeX log."""
from pathlib import Path
import hashlib,json,csv,re,subprocess
R=Path(__file__).resolve().parents[2];s=(R/'article.tex').read_text();body=s.split('\\begin{thebibliography}')[0]
checks={}
checks['class_sha256']=hashlib.sha256((R/'misisarticle.cls').read_bytes()).hexdigest()
assert checks['class_sha256']=='dc9b8a7607f87c452a11111a72dc8a5cc9177cc1f7298e41f0c6499c10ee384c'
checks['sections']=re.findall(r'\\section\{([^}]+)\}',body)
assert checks['sections']==['Введение','Анализ работ','Постановка задачи','Решение','Заключение']
keys=re.findall(r'\\bibitem\{([^}]+)\}',s);cites=[]
for m in re.finditer(r'\\cite\{([^}]+)\}',body):
 for key in m[1].split(','):
  if key not in cites:cites.append(key)
assert keys==cites;checks['bibliography_order_correct']=True;checks['bibliography_count']=len(keys)
assert len(keys)==20 and {'askari','shevchenko','roentgen'}<=set(keys)
labels=re.findall(r'\\label\{([^}]+)\}',body);refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',body);assert set(refs)<=set(labels)
checks['references_defined']=True
for m in re.finditer(r'\\label\{((?:fig|tab):[^}]+)\}',body):
 pos=body.find('\\ref{'+m[1]+'}');assert pos>=0 and pos<m.start(),m[1]
checks['floats_mentioned_before_declaration']=True
assert not re.search(r'(?iu)\b(мы|нам|нас|нами|наш|наша|наши|нашего|нашей|препринт)\b',body)
checks['prohibited_style_words_absent']=True
assert 'notebook' not in s.lower()
assert 'tab:steps' not in s
assert body.count('\\begin{equation}')==3
checks['equations']=3
checks['optimizer_counter_table_removed']=True
assert '\\documentclass{misisarticle}' in s
logs={}
for p in sorted((R/'research/results').glob('model*/loss.csv')):
 rows=list(csv.DictReader(p.open()));assert len(rows)==300
 assert {int(x['epoch']) for x in rows}==set(range(1,301))
 logs[p.parent.name]=len(rows)
assert len(logs)==9;checks['training_logs']=logs
sets=[];counts=[]
for suffix in ['_25','_50','']:
 p=R/f'research/data/latents_sd_vae_ft_mse_256{suffix}/manifest.csv';rs=list(csv.DictReader(p.open()));sets.append({x['source_path'] for x in rs});counts.append(len(rs))
assert counts==[5091,10183,20370] and sets[0]<sets[1]<sets[2];checks['dataset_counts']=counts;checks['nested']=True
metrics=list(csv.DictReader((R/'research/results/result.csv').open()));assert len(metrics)==9
assert all(int(x['n_real'])==20370 and int(x['n_generated'])==4096 for x in metrics)
checks['metric_rows']=9
collage=json.loads((R/'research/results/collage-manifest.json').read_text());assert len(collage)==36
assert len({x['file'] for x in collage})==36;checks['collage_examples']=36
for group in set((x['model'],x['dataset']) for x in collage):assert sum((x['model'],x['dataset'])==group for x in collage)==4
assert (R/'article.pdf').is_file()
if (R/'article.log').exists():
 log=(R/'article.log').read_text();assert not re.search(r'Overfull|undefined references|Citation .* undefined|Reference .* undefined|Float too large|^!',log,re.M)
 checks['latex_no_errors_or_overfull']=True
checks['pdf_info']=subprocess.check_output(['pdfinfo',str(R/'article.pdf')],text=True).splitlines()
(R/'research/results/verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in checks.items() if k not in ['pdf_info','training_logs']},ensure_ascii=False,indent=2))
