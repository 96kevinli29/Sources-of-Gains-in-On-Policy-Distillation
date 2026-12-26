import json,glob,os,re,pickle
def comb(n,k):
    if k<0 or k>n: return 0
    r=1
    for i in range(min(k,n-k)): r=r*(n-i)//(i+1)
    return r
from collections import defaultdict
R=os.path.join(os.environ.get('OPD_ROOT','$OPD_ROOT'),'outputs/archive/eval/')  # raw generations, used only by export_rev_data.py
import revdata  # noqa: E402
HERE=os.path.dirname(os.path.abspath(__file__))
SUF=['','-sh?','-edge120*','-true120*','-x120*','-x[0-9]*','-r480*','-x240?']
BASE={'amc23':'n48_t30720','aime_2026':'n48_t30720','gsm8k200':'n32_t8192'}
def models(s):
    return [(f'Qwen3-{s}-Base',0),(f'Qwen3-{s}-ColdStart_sameprobT',1),(f'Qwen3-{s}-OPD-SPT-142steps-s1',1),
            (f'Qwen3-{s}-ColdStart',1),(f'Qwen3-{s}-OPD-142steps-s2',1),(f'Qwen3-{s}-EOPD-212steps',0)]
TEACH=[('Qwen3-8B',1),('Qwen3-8B-nothink',0)]
def dirs(m,b):
    out=set()
    for s in SUF:
        pat=R+f'{m}{s}__{b}__'+(BASE[b] if s=='' else 'n*')
        for d in glob.glob(pat):
            if s=='' or re.fullmatch(re.escape(R+m)+r'-(sh\d|edge120\w*|true120\w*|x120\w*|x\d\w*|r480\w*|x240\w)__.*',d):
                out.add(d)
    return sorted(out)
def cnt(m,b,th):
    """{problem_id: [n, c]} with strict scoring (thinking mode requires </think>); read from rev_samples.csv.gz.
    Set REV_RAW=1 to read the stored generations instead (needs OPD_ROOT)."""
    if os.environ.get('REV_RAW')!='1':
        return revdata.counts(m,b,cap=CAP),[]
    C=defaultdict(lambda:[0,0]); used=dirs(m,b)
    for d in used:
        f=d+'/samples.jsonl'
        if not os.path.exists(f): continue
        for l in open(f):
            r=json.loads(l)
            ok=r['finish_reason']=='stop' and r['score']>=1 and (not th or '</think>' in (r['response'] or ''))
            C[r['problem_id']][0]+=1; C[r['problem_id']][1]+=ok
    return dict(C),used
def pk(C,k):
    v=[]
    for n,c in C.values():
        if k>n: v.append(1.0 if c>0 else 0.0)
        else: v.append(1-comb(n-c,k)/comb(n,k))
    return sum(v)/len(v)
CAP=revdata.CAP
if __name__=='__main__':
  for CAP,out in ((revdata.CAP,'endpoints_final.pkl'),(None,'endpoints_all.pkl')):
    res={}
    for b in ['gsm8k200','amc23','aime_2026']:
        for s in (['4B'] if b=='aime_2026' else ['4B','1.7B','0.6B']):
            for m,th in models(s)+TEACH:
                if m.startswith('Qwen3-8B') and s!='4B': continue
                C,u=cnt(m,b,th)
                if not C: print('MISSING',m,b); continue
                ns=[n for n,c in C.values()]
                unc=[p for p,(n,c) in C.items() if c<=9*(n/48) ]
                low=[p for p,(n,c) in C.items() if n<120 and c/n<0.2]
                res[(b,m)]=C
                print(f'{b:9} {m:32} P={len(C):3} nmin={min(ns):4} nmax={max(ns):4} p@1={pk(C,1):.3f} p@120={pk(C,120):.3f} low-n-uncertain={sorted(low)[:8]}')
    pickle.dump(res,open(os.path.join(HERE,out),'wb'))
