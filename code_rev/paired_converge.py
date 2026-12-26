"""Figure 4: accuracy, coverage and problem overlap by SFT source."""
from pathlib import Path
import pymupdf as pdf

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'code_rev'))
import os
os.environ.setdefault('REV_PAPER',str(Path(__file__).resolve().parents[1]))
import revdata as r

out = Path(__file__).resolve().parents[1] / 'generated' / 'figures'
import subprocess
def setup_fonts(page):
    fonts = {}
    for key,suffix in [('nc','cn-regular'),('ncb','cn-bold')]:
        path = subprocess.check_output(['kpsewhich','texgyreheros'+suffix+'.otf'],text=True).strip()
        page.insert_font(fontname=key,fontfile=path)
        fonts[key] = pdf.Font(fontfile=path)
    return fonts

def hex_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def lighten(rgb, f=0.62):
    return tuple(c + (1.0 - c) * f for c in rgb)

C_THINK = hex_rgb('#EB6834')   # Thinking route (Qwen3-8B SFT)
C_CTRL  = hex_rgb('#1BAF7A')   # Control route (DeepSeek-R1 SFT)
C_THINK_L = lighten(C_THINK, 0.58)
C_CTRL_L  = lighten(C_CTRL, 0.58)
C_BOTH  = hex_rgb('#5D6B7A')   # Both routes solved
C_NONE  = hex_rgb('#EAE9E4')   # Neither solved
C_INK   = hex_rgb('#1A2938')
C_MUTED = hex_rgb('#6E7275')
C_GRID  = hex_rgb('#E6E5E0')
C_LINE  = hex_rgb('#BDBCB6')

settings = [
    ('AMC23',     'amc23',     '4B',   30720),
    ('AMC23',     'amc23',     '1.7B', 30720),
    ('AMC23',     'amc23',     '0.6B', 30720),
    ('AIME 2026', 'aime_2026', '4B',   30720),
    ('GSM8K',     'gsm8k200',  '4B',   8192),
    ('GSM8K',     'gsm8k200',  '1.7B', 8192),
    ('GSM8K',     'gsm8k200',  '0.6B', 8192),
]

def get(model, bench, limit):
    return r.counts(model, bench, limit, base_only=False, cap=120)

def metrics(a, b):
    p1_a = 100.0 * sum(c / m for m, c in a.values()) / len(a)
    p1_b = 100.0 * sum(c / m for m, c in b.values()) / len(b)
    p120_a = 100.0 * sum(1 for _, c in a.values() if c > 0) / len(a)
    p120_b = 100.0 * sum(1 for _, c in b.values() if c > 0) / len(b)
    both = sum(1 for i in a if a[i][1] > 0 and b[i][1] > 0)
    ao   = sum(1 for i in a if a[i][1] > 0 and b[i][1] == 0)
    bo   = sum(1 for i in a if a[i][1] == 0 and b[i][1] > 0)
    none = len(a) - both - ao - bo
    return p1_a, p1_b, p120_a, p120_b, (both, ao, bo, none)

rows = []
for label, bench, size, limit in settings:
    t0 = get(f'Qwen3-{size}-ColdStart_sameprobT', bench, limit)
    c0 = get(f'Qwen3-{size}-ColdStart', bench, limit)
    t1 = get(f'Qwen3-{size}-OPD-SPT-142steps-s1', bench, limit)
    c1 = get(f'Qwen3-{size}-OPD-142steps-s2', bench, limit)
    rows.append((label, size, len(t0), metrics(t0, c0), metrics(t1, c1)))

doc=pdf.open()
page=doc.new_page(width=620,height=352)
fonts=setup_fonts(page)
def txt(x,y,s,b=False,c=C_INK,z=9,left=False):
 f='ncb' if b else 'nc'
 z=z*1.15
 page.insert_text((x if left else x-fonts[f].text_length(s,fontsize=z)/2,y),s,fontname=f,fontsize=z,color=c)
def rect(x,y,w,h,c):
 if w:page.draw_rect((x,y,x+w,y+h),fill=c,color=None)
orange,green=map(hex_rgb,['#B5541A','#13786B'])
for x,title in [(183,'(a) Pass@1 (%)'),(309,'(b) Pass@120 (%)'),(497,'(c) Solved-problem overlap')]:
 txt(x,12,title,True,z=9.4)
for x,t in [(1,'Task'),(55,'Size'),(86,'OPD')]:txt(x,35,t,True,left=True)
for x in [125,251]:
 for j,t in enumerate(['Qwen3-8B','DeepSeek-R1']):
  txt(x+j*60+28,35,t,True,z=8.1)
for x,t,c in [(377,'Both',C_BOTH),(409,'Qwen only',orange),(465,'R1 only',green),(508,'Neither',C_NONE)]:
 rect(x,28,6,6,c);txt(x+8,34,t,z=7.8,left=True)
txt(586,25,'Disagreement',True,z=8.6)
txt(586,36,'(%)',True,z=8.6)
for i,idx in enumerate([4,5,6,0,1,2,3]):
 name,size,n,a,b=rows[idx]
 y=43+i*44
 rect(0,y-3,620,.7,C_BOTH if i in (0,3,6) else C_GRID)
 if i in (0,3,6):txt(1,y+13,name,True,z=8.6,left=True)
 txt(55,y+13,size,True,left=True)
 for j,m in enumerate([a,b]):
  yy=y+20*j
  txt(86,yy+13,['Before','After'][j],bool(j),left=True)
  for k,v in enumerate(m[:4]):
   x=[125,185,251,311][k]
   c=[orange,green][k%2]
   rect(x,yy+2,56,15,lighten(c,.94))
   rect(x,yy+2,56*v/100,15,lighten(c,.57))
   rect(x,yy+15,56*v/100,2,c)
   txt(x+28,yy+12.5,f'{v:.1f}',bool(j))
  x=377
  assert sum(m[-1])==n
  for v,c in zip(m[-1],[C_BOTH,orange,green,C_NONE]):
   w=175*v/n
   rect(x,yy+2,w,15,c)
   if w>16:txt(x+w/2,yy+12.5,str(v),True,C_INK if c==C_NONE else (1,1,1),8.5)
   x+=w
  txt(586,yy+13,f'{100*sum(m[-1][1:3])/n:.1f}',bool(j))
rect(0,349,620,.7,C_BOTH)
doc.save(out / 'paired_converge.pdf', garbage=4, deflate=True)
