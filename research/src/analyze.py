"""Rebuild figures and numerical tables from archived evidence. No model inference."""
from pathlib import Path
import csv,json,collections,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'research/data'; RES=ROOT/'research/results'; FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
P={10:11194768,20:19174672,30:29814544}; colors=['#2672a6','#d78a28','#a73745']
metrics=list(csv.DictReader((RES/'result.csv').open())); lookup={(int(r['model']),int(r['dataset'])):r for r in metrics}
summary=[]
fig,axs=plt.subplots(1,3,figsize=(7.1,2.7),sharey=True)
for ax,d in zip(axs,[25,50,100]):
 for m,col in zip([10,20,30],colors):
  raw=list(csv.DictReader((RES/f'model{m}M_dataset{d}/loss.csv').open()))
  by={}
  for r in raw:
   e=int(r['epoch']); val=float(r['mean_mse'])
   if e in by and by[e]!=val:raise ValueError('Conflicting duplicate epoch')
   by[e]=val
  assert set(by)==set(range(1,301)),(m,d,len(by))
  ys=[by[e] for e in range(1,301)]
  ax.plot(range(1,301),ys,c=col,lw=.8,label=f'{P[m]/1e6:.2f} млн')
  summary.append({'model':m,'dataset':d,'depth':{10:4,20:7,30:11}[m],'parameters':P[m],'mse_first':ys[0],'mse_last':ys[-1],'mse_last25':float(np.mean(ys[-25:]))})
 ax.set(title=f'{d} % данных',xlabel='Эпоха',yscale='log',ylim=(.18,1.08),xticks=[1,100,200,300]);ax.grid(alpha=.15);ax.legend(fontsize=6,frameon=False)
axs[0].set_ylabel('Среднеквадратичная ошибка')
fig.tight_layout(pad=.4);fig.savefig(FIG/'loss.pdf');fig.savefig(FIG/'loss.png',dpi=220);plt.close(fig)
# Preserve supplied graphs and include them in a single unmodified panel composition.
from PIL import ImageOps
ims=[Image.open(ROOT/f'research/sources/dataset{d}.png').convert('RGB') for d in [25,50,100]]
w=max(x.width for x in ims);h=max(x.height for x in ims)
canvas=Image.new('RGB',(3*w,h),'white')
for i,im in enumerate(ims):canvas.paste(im,(i*w,0))
canvas.save(FIG/'loss-original.png')
fig,axs=plt.subplots(1,2,figsize=(7.1,2.5))
for d,col,mark in zip([25,50,100],colors,['o','s','^']):
 for ax,key in zip(axs,['fid','kid_mean']):
  ax.plot([P[m]/1e6 for m in [10,20,30]],[float(lookup[m,d][key]) for m in [10,20,30]],color=col,marker=mark,lw=1,label=f'{d} %')
for ax,ylabel in zip(axs,['Расстояние Фреше ↓','Ядерное расхождение ↓']):
 ax.set(xlabel='Обучаемые параметры, млн',ylabel=ylabel,xticks=[11.19,19.17,29.81]);ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=7)
fig.tight_layout(pad=.5);fig.savefig(FIG/'metrics.pdf');fig.savefig(FIG/'metrics.png',dpi=220);plt.close(fig)
gains=[]
for d in [25,50,100]:
 for a,b in [(10,20),(20,30)]:
  gain=float(lookup[a,d]['fid'])-float(lookup[b,d]['fid']);kg=float(lookup[a,d]['kid_mean'])-float(lookup[b,d]['kid_mean'])
  gains.append({'dataset':d,'from_model':a,'to_model':b,'delta_parameters_million':(P[b]-P[a])/1e6,'fid_gain':gain,'fid_gain_per_million':gain/((P[b]-P[a])/1e6),'kid_gain':kg,'kid_gain_per_million':kg/((P[b]-P[a])/1e6)})
for fname,rows in [('loss-summary.csv',summary),('scaling-gains.csv',gains)]:
 with (RES/fname).open('w',newline='') as f:wri=csv.DictWriter(f,fieldnames=rows[0]);wri.writeheader();wri.writerows(rows)
# Exact 36 stored examples, four per cell, data increase to the right.
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';font=ImageFont.truetype(fontpath,30)
tile=256;gap=5;groupgap=25;left=145;top=68;W=left+6*tile+3*gap+2*groupgap;H=top+6*tile+3*gap+2*groupgap
canvas=Image.new('RGB',(W,H),'white');draw=ImageDraw.Draw(canvas);manifest=[]
for ri,m in enumerate([10,20,30]):
 for ci,d in enumerate([25,50,100]):
  x0=left+ci*(2*tile+gap+groupgap);y0=top+ri*(2*tile+gap+groupgap)
  if ri==0:draw.text((x0+180,12),f'{d} %',fill='black',font=font)
  if ci==0:draw.text((8,y0+228),f'{P[m]/1e6:.2f}M',fill='black',font=font)
  paths=sorted((DATA/f'examples/M{m}D{d}').glob('*.png'));assert len(paths)==4
  for j,p in enumerate(paths):
   im=Image.open(p).convert('RGB');assert im.size==(256,256)
   canvas.paste(im,(x0+(j%2)*(tile+gap),y0+(j//2)*(tile+gap)))
   manifest.append({'model':m,'dataset':d,'file':str(p.relative_to(ROOT)),'position_within_block':j+1})
canvas.save(FIG/'generated-collage.png')
(RES/'collage-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
labels=['COVID-19','Затемнения','Норма','Вирусная пневмония'];files=['COVID','Lung_Opacity','Normal','Viral Pneumonia']
canvas=Image.new('RGB',(4*299+30,345),'white');draw=ImageDraw.Draw(canvas);font=ImageFont.truetype(fontpath,20)
for i,(f,label) in enumerate(zip(files,labels)):
 im=Image.open(DATA/'examples'/f'{f}.png').convert('RGB');canvas.paste(im,(i*309,0));draw.text((i*309+8,309),label,font=font,fill='black')
canvas.save(FIG/'real-examples.png')
# Compact, native LaTeX table bodies; decimal comma is set using braces.
def f(x,n):return f'{float(x):.{n}f}'.replace('.','{,}')
lines=[]
for d in [25,50,100]:
 for m in [10,20,30]:
  r=lookup[m,d];ls=next(x for x in summary if x['model']==m and x['dataset']==d)
  lines.append(f'{d} & {ls["depth"]} & {f(r["fid"],2)} & ${f(r["kid_mean"],4)} \\pm {f(r["kid_std"],4)}$ \\\\')
(RES/'metric-rows.tex').write_text('\n'.join(lines)+'\n')
lines=[]
for m in [10,20,30]:
 vals=[next(x['mse_last25'] for x in summary if x['model']==m and x['dataset']==d) for d in [25,50,100]]
 lines.append(f'{f(P[m]/1e6,3)} & '+ ' & '.join(f(v,6) for v in vals)+' \\\\')
(RES/'loss-rows.tex').write_text('\n'.join(lines)+'\n')
lines=[]
for r in gains:lines.append(f'{r["dataset"]} & { {10:"4–7",20:"7–11"}[r["from_model"]]} & {f(r["fid_gain"],3)} & {f(r["fid_gain_per_million"],3)} & {f(r["kid_gain"],5)} \\\\')
(RES/'gain-rows.tex').write_text('\n'.join(lines)+'\n')
print('loss summary',summary);print('gains',gains)

# Keep the article tables synchronized with numerical CSV sources.
import re
article=ROOT/'article.tex'
if article.exists():
 text=article.read_text()
 for stem in ['loss','metric','gain']:
  name=stem+'-rows'
  rows=(RES/(name+'.tex')).read_text().rstrip()
  text=re.sub(r'% BEGIN GENERATED '+name+r'.*?% END GENERATED '+name,lambda _: '% BEGIN GENERATED '+name+'\n'+rows+'\n% END GENERATED '+name,text,flags=re.S)
 article.write_text(text)
