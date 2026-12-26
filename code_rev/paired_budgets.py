"""Generate the budget figure with targeted sampling and its numeric source."""
import csv
from math import comb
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
modes = [('Thinking', 'ColdStart_sameprobT', 'OPD-SPT-142steps-s1'),
         ('Non-thinking', 'Base', 'EOPD-212steps')]
panels = [('AMC23', 'amc23', size) for size in ('4B','1.7B','0.6B')]
panels.append(('AIME 2026','aime_2026','4B'))
gsm = [('GSM8K','gsm8k200',size) for size in ('4B','1.7B','0.6B')]

def scores(model, task, limit, attempts):
    n = 32 if task=='gsm8k200' else 48
    data = r.counts(model,task,limit,base_only=True,cap=n)
    assert len(data)==dict(gsm8k200=200,amc23=40,aime_2026=30)[task]
    assert all(m==n for m,c in data.values())
    return data.keys(), [100*sum(1-comb(n-c,k)/comb(n,k) for _,c in data.values())/len(data) for k in attempts]

doc=pdf.open()
page=doc.new_page(width=618,height=406)
ink=(.1,.16,.22)
fonts=setup_fonts(page)
def label(x,y,t,size=7,bold=False,color=ink,angle=0):
    font='ncb' if bold else 'nc'
    if size==6.2:
        size=min(8.5,15/fonts[font].text_length(t,fontsize=1))
        y+=.8
    else:
        size*=1.22
    w=fonts[font].text_length(t,fontsize=size)
    page.insert_text((x if angle else x-w/2,y+w/2 if angle else y),t,
                     fontsize=size,fontname=font,color=color,rotate=angle)
LIMIT=65
def shade(v):
    target=(.09,.29,.55) if v<0 else (.73,.19,.09)
    f=min(abs(v)/LIMIT,1)**.68
    return tuple(1-(1-t)*f for t in target)

def foreground(v):
    rgb=shade(v)
    luminance=sum(weight*((t+.055)/1.055)**2.4 for t,weight in zip(rgb,(.2126,.7152,.0722)))
    return (1,1,1) if luminance < .1792 else (0,0,0)
def block(x,y,w,h,v):
    page.draw_rect((x,y,x+w,y+h),color=None,fill=shade(v))
rows=[]
extended=[]
cw, ch = 16.4, 14.0
step = 146.0
x0 = 34.0
for items,budgets,attempts,top in [
    (panels,(30,16,8,4,2,1),(1,2,4,8,16,32,48),0),
    (gsm,(8,4,2,1),(1,2,4,8,16,32),218),
]:
    for col,(task,d,size) in enumerate(items):
        x=x0+step*col
        panel_w = len(attempts)*cw
        label(x+panel_w/2,top+9,task+'   '+size,8.5,True)
        for j,(mode,start,end) in enumerate(modes):
            y=top+14+j*(len(budgets)*ch+6)
            if col==0:
                label(8,y+ch/2*len(budgets),mode,7.4,True,angle=90)
            edge=x+panel_w
            page.draw_line((edge+2,y),(edge+2,y+len(budgets)*ch-1),color=(.42,.48,.54),width=.6)
            for i,B in enumerate(budgets):
                yy=y+ch*i
                if col==0: label(23,yy+9.5,str(B)+'K',7.4)
                (idx,a),(idy,b)=[scores('Qwen3-'+size+'-'+m,d,B*1024,attempts) for m in (start,end)]
                solved=[]
                for stage in (start,end):
                    c=r.counts('Qwen3-'+size+'-'+stage,d,B*1024,cap=120)
                    assert idx==idy==c.keys()
                    # Re-score the same targeted sample at every limit.
                    if i==0:
                        assert all(n==120 or hits for n,hits in c.values())
                    solved.append(sum(hits>0 for n,hits in c.values()))
                gain=100*(solved[1]-solved[0])/len(c)
                extended.append((task,size,mode,B*1024,len(c),*solved,gain))
                left=edge+4
                mid=left+(cw-.35)/2
                block(left,yy,cw-.35,ch-.35,gain)
                label(mid,yy+9.1,f'{gain:.1f}',6.2,color=foreground(gain))
                if i==len(budgets)-1 and j==1:
                    label(mid,yy+24,'120*',7.2)
                for l,(k,p,q) in enumerate(zip(attempts,a,b)):
                    v=q-p
                    rows.append((task,size,mode,B*1024,k,p,q,v))
                    block(x+cw*l,yy,cw-0.35,ch-0.35,v)
                    label(x+cw*l+(cw-0.35)/2,yy+9.1,f'{v:.1f}' if abs(v)>=.05 else '0.0',6.2,
                          color=foreground(v))
                    if i==len(budgets)-1 and j==1:
                        label(x+cw*l+(cw-0.35)/2,yy+24,str(k),7.2)
lx = 541
label(lx,249,'Change after OPD',8,True)
label(lx,261,'(percentage points)',7.5)
for i in range(-LIMIT,LIMIT+1):
    block(lx+(i-.5)*.8,272,.82,9,i)
for v in (-LIMIT,-30,0,30,LIMIT):
    label(lx+v*.8,291,f'{v:+d}' if v else '0')
label(lx,309,'OPD minus initialization',7.6)
label(lx,321,'Blue: lower    Red: higher',7.6)
label(lx,346,'120*  Observed coverage',8.4,True)
label(lx,359,'Up to 120 attempts',8)
label(246,394,'Attempts per problem',9.5,True)
doc.save(out/'paired_budgets.pdf',garbage=4,deflate=True)
with (out/'paired_budgets.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['task','size','mode','tokens','k','before','after','change_pp'])
    writer.writerows(rows)
assert len(rows)==48*7 + 24*6

assert len(extended)==72
with (out/'paired_coverage120.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['task','size','mode','tokens','problems','before_solved','after_solved','change_pp'])
    writer.writerows(extended)
