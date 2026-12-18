import ast,math,json,torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
src=(ROOT/'research/sources/train10.py').read_text();tree=ast.parse(src)
selected=[x for x in tree.body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in {'Attention','DiTBlock','TimestepEmbedder','FinalLayer','DiT','positional_embedding'}]
ns={'math':math,'torch':torch,'nn':nn,'F':F};exec(compile(ast.Module(body=selected,type_ignores=[]),'<architecture definitions>','exec'),ns)
rows=[]
for depth,expected in [(4,11194768),(7,19174672),(11,29814544)]:
 model=ns['DiT'](depth=depth);n=sum(p.numel() for p in model.parameters() if p.requires_grad);assert n==expected
 rows.append({'depth':depth,'trainable_parameters_from_source':n})
(ROOT/'research/results/parameter-counts.json').write_text(json.dumps(rows,indent=2));print(rows)
