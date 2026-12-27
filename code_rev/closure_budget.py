"""Recompute early reasoning closure rates from per-response tag indicators."""
from pathlib import Path
import csv
from collections import defaultdict

root = Path(__file__).resolve().parents[1]
groups = defaultdict(dict)
with (root/'data/tables/closure_budget.csv').open() as f:
    for row in csv.DictReader(f):
        key = int(row['budget']), int(row['step'])
        i, closed = int(row['index']), int(row['closed'])
        assert closed in (0, 1) and i not in groups[key]
        groups[key][i] = closed
assert set(groups)=={(k,t) for k in (7168,16384) for t in range(1,8)}
assert all(set(g)==set(range(128)) for g in groups.values())
lines = [r"""\par\smallskip\noindent\begin{minipage}{\linewidth}
\centering\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
Tokens & 1 & 2 & 3 & 4 & 5 & 6 & 7 \\
\midrule"""]
for k in (7168,16384):
    rates = [100*sum(groups[k,t].values())/128 for t in range(1,8)]
    lines.append(' & '.join([f'{k:,}']+[f'{v:.1f}' for v in rates])+r' \\')
lines.append(r"""\bottomrule
\end{tabular*}
\end{minipage}\par""")
(root/'generated/tables/app_closure_budget.tex').write_text('\n'.join(lines)+'\n')
