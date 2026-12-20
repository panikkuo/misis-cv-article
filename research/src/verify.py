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
assert len(keys)==21 and {'askari','shevchenko','roentgen','latents'}<=set(keys)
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
assert r'\renewcommand{\thetable}{\arabic{table}}' not in s
checks['table_numbering']='Roman, original class (teacher review)'
assert r'\usepackage[sort,compress]{cite}' in s
checks['citation_range_compression']=True
assert not re.search(r'(?:Peebles|Xie|Liang)\s+(?:и|et|~?\\cite)', body)
assert not re.search(r'\\(?:to|rightarrow|Rightarrow)\b',body)
assert r'$H_D$' not in body and r'$H_S$' not in body
assert 'sd-vae-ft-mse' not in body
assert not re.search(r':\s*\\begin\{equation\}',body)
checks['teacher_text_items_fixed']=True
for key in ['askari','shevchenko']:
 entry=re.search(r'\\bibitem\{'+key+r'\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',s,re.S)[1]
 for phrase in [' / ',' // ','научно-технологического семинара кафедры','Выпуск~','Национальный исследовательский технологический университет']:
  assert phrase in entry,(key,phrase)
checks['department_reference_format']=True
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

# Check the actual PDF, including the layout issue named in the teacher review.
layout=subprocess.check_output(['pdftotext','-layout',str(R/'article.pdf'),'-'],text=True)
reading=subprocess.check_output(['pdftotext',str(R/'article.pdf'),'-'],text=True)
pages=reading.split('\f')
bibliography_page=next(i for i,t in enumerate(pages,1) if 'ЛИТЕРАТУРА' in t)
text_body=body.split('\\maketitle',1)[1]
text_body=re.sub(r'\\begin\{(?:figure|table|equation)\*?\}.*?\\end\{(?:figure|table|equation)\*?\}','',text_body,flags=re.S)
text_body=re.sub(r'\\(?:subsubsection|subsection|section)\{[^}]*\}','',text_body)
def words(text):return ' '.join(re.findall(r'[A-Za-zА-Яа-яЁё]+',text)).lower()
anchors=[]
for paragraph in re.split(r'\n\s*\n',text_body):
 paragraph=re.sub(r'%[^\n]*','',paragraph)
 paragraph=re.sub(r'\\(?:cite|ref|label)\{[^}]*\}','',paragraph)
 paragraph=re.sub(r'\$[^$]*\$','',paragraph)
 w=words(paragraph).split()
 if len(w)>=16:anchors.append(' '.join(w[:8]))
prose={}
for i in range(1,bibliography_page):
 page=words(pages[i-1]);matches=[a for a in anchors if a in page]
 assert matches,('Page without article prose',i)
 prose[i]=matches[0]
checks['main_pages_have_prose']=prose
aux=R/'article.aux'
if aux.exists():
 raw=aux.read_text()
 object_pages={key:int(page) for key,page in re.findall(r'\\newlabel\{((?:fig|tab):[^}]+)\}\{\{[^}]+\}\{(\d+)\}',raw)}
 assert max(v for k,v in object_pages.items() if k.startswith('fig:'))<bibliography_page
 checks['figures_before_bibliography']=True
 checks['object_pages']=object_pages
 table_numbers=re.findall(r'\\newlabel\{tab:[^}]+\}\{\{([^}]+)\}',raw)
 assert table_numbers==['I','II','III','IV','V'],table_numbers
 checks['table_numbers_in_pdf']=table_numbers
for match in re.finditer(r'\[(\d+),\s*(\d+)\]',layout):
 assert int(match[2])!=int(match[1])+1,match[0]
checks['pdf_consecutive_pairs_compressed']=True
checks['pdf_sha256']=hashlib.sha256((R/'article.pdf').read_bytes()).hexdigest()
(R/'research/results/verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
print('PDF layout checks passed:',checks['main_pages_have_prose'])
