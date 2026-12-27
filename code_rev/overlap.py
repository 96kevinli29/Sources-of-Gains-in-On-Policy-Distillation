"""Screen user questions only. Report test rows with any training match."""
from collections import Counter, defaultdict
from pathlib import Path
import unicodedata
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1] / 'datasets'
suffix = r'Please reason step by step, and put your final answer within \boxed{}.'

def questions(path):
    key = 'messages' if 'train' in path else 'prompt'
    for row in pq.read_table(root / (path+'.parquet'),columns=[key])[key].to_pylist():
        q = next(m['content'] for m in row if m['role']=='user')
        q = unicodedata.normalize('NFKC',q.strip().removesuffix(suffix)).casefold()
        yield ''.join(q.split())

def grams(q):
    return {q[i:i+5] for i in range(len(q)-4)} or {q}

tests = [(f.parent.name,i,q) for f in sorted(root.glob('eval/*/test.parquet'))
         for i,q in enumerate(questions('eval/'+f.parent.name+'/test'))]
index = defaultdict(list)
sizes = []
for j,(_,_,q) in enumerate(tests):
    g = grams(q)
    sizes.append(len(g))
    for k in g:
        index[k].append(j)
print(Counter(t[0] for t in tests))
for name in ['coldstart/train','coldstart_sameprob_T/train','opd_dapo_eopd']:
    exact, near = set(),set()
    for i,q in enumerate(questions(name)):
        g = grams(q)
        hits = Counter(j for k in g for j in index.get(k,()))
        for j,h in hits.items():
            if 5*h >= 4*(len(g)+sizes[j]-h):
                print(name,i,tests[j][:2],h/(len(g)+sizes[j]-h))
                near.add(j)
                if q==tests[j][2]:
                    exact.add(j)
    print(name,i+1,'exact',len(exact),'similarity >= 0.8 (including exact)',len(near))
