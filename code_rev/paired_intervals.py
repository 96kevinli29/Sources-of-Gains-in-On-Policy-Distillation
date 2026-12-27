"""Resample problems jointly across both checkpoints and grouping budgets."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import revdata as r

rng = np.random.default_rng(2027)
lines = [r"""\begin{table}[!tp]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrr@{}}
\toprule
Task & Size & Mode & $\Delta$Pass@1 & $\Delta$Coverage & $D_n$ & $D_{120}$ \\
\midrule"""]
for title,task,n in [('GSM8K','gsm8k200',32),('AMC23','amc23',48),
                     ('AIME 2026','aime_2026',48),('BBH','bbh_free',8)]:
    if title!='GSM8K':
        lines.append(r'\midrule')
    for size in (['4B'] if n==8 or task=='aime_2026' else ['4B','1.7B','0.6B']):
        for mode,start,end in [('Thinking','ColdStart_sameprobT','OPD-SPT-142steps-s1'),
                               ('Non-thinking','Base','EOPD-212steps')]:
            if n==8 and mode=='Non-thinking':
                continue
            x,y = defaultdict(list),defaultdict(list)
            for stage,z in [(start,x),(end,y)]:
                m = f'Qwen3-{size}-{stage}'
                for row in r.rows(m,task):
                    z[row[0]].append(r.correct(row,m,task))
                assert all(len(v)>=n for v in z.values())
            assert x.keys()==y.keys()
            values = []
            for i in sorted(x):
                a,b = sum(x[i][:n]),sum(y[i][:n])
                d = (b-a)/n
                extended = any(x[i][:120])
                assert extended or len(x[i])>=120
                values.append([d,int(b>0)-int(a>0),d if a else -d,d if extended else -d])
            v = np.array(values)*100
            boot = np.vstack([v[rng.integers(len(v),size=(250,len(v)))].mean(axis=1)
                              for _ in range(40)])
            bounds = np.percentile(boot,[2.5,97.5],axis=0).T
            print(title,size,mode,v.mean(axis=0).round(2),bounds.round(2).tolist())
            cells = [f'[{a:.1f}, {b:.1f}]'.replace('-0.0,','0.0,').replace('-','$-$') for a,b in bounds]
            lines.append(' & '.join([title,size,mode]+cells)+r' \\')
lines.append(r"""\bottomrule
\end{tabular*}
\caption{Paired 95\% bootstrap intervals in percentage points. The first two columns of intervals measure changes in accuracy and coverage using the initial $n$ attempts (32 on GSM8K, 48 on AMC23 and AIME, 8 on BBH). $D_K$ is the contribution from previously solved problems minus that from all others. Only the grouping budget $K$ changes between the last two columns.}
\label{tab:paired-ci}
\end{table}""")
(Path(__file__).resolve().parents[1]/'generated/tables/app_intervals.tex').write_text('\n'.join(lines)+'\n')
