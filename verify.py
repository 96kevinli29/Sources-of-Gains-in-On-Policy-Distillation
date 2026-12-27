from pathlib import Path
import re
import pymupdf as pdf

def rows(path):
    s=path.read_text().replace('$-$','-').replace('cFourB!85!black','oldGain').split(r'\midrule',1)[1].split(r'\bottomrule')[0]
    return re.findall(r'[-+]?\d+(?:\.\d+)?',re.sub(r'\\begin{tikzpicture}\[.*?\]', '',s))

for name in 'tab_paired_opd tab_general tab_bbh_main app_completion_counts app_correct_lengths app_group_details app_grouping_budget app_init_uniform app_paired_check app_intervals app_closure_budget'.split():
    a,b=[rows(Path(d,'tables',name+'.tex')) for d in ('generated','reference')]
    assert a and a==b,(name,len(a),len(b),[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y][:3])
for name in ['paired_coverage120','paired_budgets']:
    assert Path('generated/figures',name+'.csv').read_bytes()==Path('data/tables',name+'.csv').read_bytes()
for name in ['paired_converge','paired_budgets']:
    a,b=[pdf.open(Path(d,'figures',name+'.pdf')) for d in ('generated','reference')]
    assert a[0].get_text().split()==b[0].get_text().split()
print('Verified eleven tables, two CSVs and two figure label sets.')
