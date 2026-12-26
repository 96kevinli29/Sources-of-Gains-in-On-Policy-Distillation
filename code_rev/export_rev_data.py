"""Export the compact data behind the revised paper from the stored generations and training logs (run once, needs raw).

  data/tables/rev_samples.csv.gz   one row per evaluation sample, no text:
        model, bench, problem_id, base (1 = one of the first 48/32 samples), stop (generation ended before the limit),
        closed (</think> present), score (1 = marked answer correct; on BBH: strict-correct), tokens (new tokens)
  data/tables/rev_train_curves.csv  stage, route, size, step, metric, value:
        sft  loss_train / loss_val per fine-tuning step (both fine-tuning sources)
        opd  distance (per-token mean |log pi_student - log pi_teacher|, verl actor/distillation/abs_loss) per step

Every script of the revised paper reads these two files through revdata.py; nothing else needs the generations.
Usage:  OPD_ROOT=<tree with outputs/archive> python export_rev_data.py
"""
import csv, glob, gzip, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from endpoints_final import dirs  # noqa: E402
import revdata  # noqa: E402

ROOT = os.environ.get('OPD_ROOT', '$OPD_ROOT')  # tree with the stored generations
EV = ROOT + '/outputs/archive/eval/'
OUT = revdata.DATA
SIZES = ['4B', '1.7B', '0.6B']
STUDENTS = ['Base', 'ColdStart_sameprobT', 'OPD-SPT-142steps-s1', 'ColdStart', 'OPD-142steps-s2', 'EOPD-212steps']
BENCH = ['gsm8k200', 'amc23', 'aime_2026']
SECOND_TEACHER = ('Qwen3-1.7B-OPD-SPT-T4B-142steps-s1', 'Qwen3-4B')


def models():
    for s in SIZES:
        for m in STUDENTS:
            yield f'Qwen3-{s}-{m}'
    yield 'Qwen3-8B'
    yield 'Qwen3-8B-nothink'
    yield 'Qwen3-1.7B-OPD-SPT-T4B-142steps-s1'  # thinking route distilled from Qwen3-4B (generality check)
    yield 'Qwen3-4B'  # that second teacher


def export_samples():
    n = 0
    with gzip.open(f'{OUT}/rev_samples.csv.gz', 'wt', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'bench', 'problem_id', 'base', 'stop', 'closed', 'score', 'tokens', 'batch'])
        for m in models():
            for b in BENCH:
                D = dirs(m, b)
                fin = lambda d: json.load(open(d + '/meta.json')).get('finished_at') or ''
                rank = {d: i for i, d in enumerate(sorted(D, key=fin))}  # batch = order in which samples were drawn
                for d in D:
                    base = int(bool(re.search(r'/' + re.escape(m) + r'(-sh\d)?__' + b + '__', d)))
                    if m in SECOND_TEACHER:  # its first 48 (32) samples were split over two seeds
                        base = int(bool(re.search(r'-x(48|32)[ab]__', d)))
                    for l in open(d + '/samples.jsonl'):
                        r = json.loads(l)
                        w.writerow([m, b, r['problem_id'], base, int(r['finish_reason'] == 'stop'),
                                    int('</think>' in (r['response'] or '')), int(r['score'] >= 1), r['new_tokens'],
                                    rank[d]])
                        n += 1
            pat = f'{m}__bbh_free__n8_t8192' if m != 'Qwen3-8B-nothink' else 'Qwen3-8B-nothink-x8?__bbh_free__*'
            D = [d for d in glob.glob(EV + pat) if 'smoke' not in d]
            # BBH top-up at 4B on the thinking route: 8 -> 48 -> 120 samples on problems one of the three has not solved
            D += sorted(glob.glob(EV + f'{m}-x48?__bbh_free__*') + glob.glob(EV + f'{m}-x120*__bbh_free__*'))
            fin = lambda d: json.load(open(d + '/meta.json')).get('finished_at') or ''
            for d in D:
                base = int(not re.search(r'-x(48|120)', d))
                batch = 0 if base else 1 + sorted(D[1:], key=fin).index(d)
                for l in open(d + '/bbh_scores.jsonl'):
                    r = json.loads(l)
                    w.writerow([m, 'bbh_free', r['problem_id'], base, '', '', int(bool(r['strict'])), '', batch])
                    n += 1
    print('rows', n, '->', f'{OUT}/rev_samples.csv.gz')


def export_curves():
    L = ROOT + '/outputs/archive/'
    sft = {('thinking', '4B'): L + 'runs/coldstart_4b_sameprobT/slurm.log', ('thinking', '1.7B'): L + 'runs/coldstart_1p7b_sameprobT/slurm.log',
           ('thinking', '0.6B'): L + 'runs/coldstart_0p6b_sameprobT/slurm.log',
           ('control', '4B'): L + 'logs/2026-09-04_coldstart_cs_4b_j5180871.log', ('control', '1.7B'): L + 'logs/2026-09-04_coldstart_cs_1p7b_j5180872.log',
           ('control', '0.6B'): L + 'logs/2026-09-04_coldstart_cs_0p6b_j5180873.log'}
    opd = {('thinking', '4B'): L + 'runs/A_A1_4b_SPT_s1/slurm.log', ('thinking', '1.7B'): L + 'runs/A_A2_1p7b_SPT_s1/slurm.log',
           ('thinking', '0.6B'): L + 'runs/A_A3_0p6b_SPT_s1/slurm.log',
           ('control', '4B'): L + 'logs/opd_A1_4b_s2_j5185990.log', ('control', '1.7B'): L + 'runs/A_A2_1p7b_s2/slurm.log',
           ('control', '0.6B'): L + 'runs/A_A3_0p6b_s2/slurm.log',
           ('nonthinking', '4B'): L + 'runs/E_E1_4b_s1/slurm.log', ('nonthinking', '1.7B'): L + 'runs/E_E2_1p7b_s1/slurm.log',
           ('nonthinking', '0.6B'): L + 'runs/E_E3_0p6b_s1/slurm.log',
           ('teacher4b', '1.7B'): L + 'runs/A_A2_1p7b_SPT_T4B_s1/slurm.log'}
    rows = []
    for (route, s), f in sft.items():
        tr, va = {}, {}
        for l in open(f, errors='ignore'):
            m = re.search(r'step:(\d+) - train/loss:([0-9.]+)', l)
            if m: tr[int(m.group(1))] = m.group(2)
            m = re.search(r'step:(\d+) - val/loss:([0-9.]+)', l)
            if m: va[int(m.group(1))] = m.group(2)
        rows += [('sft', route, s, k, 'loss_train', v) for k, v in sorted(tr.items())]
        rows += [('sft', route, s, k, 'loss_val', v) for k, v in sorted(va.items())]
    for (route, s), f in opd.items():
        V = {}
        for l in open(f, errors='ignore'):
            m = re.search(r'step:(\d+) - .*?actor/distillation/abs_loss:([0-9.eE+-]+)', l)
            if m: V[int(m.group(1))] = m.group(2)
        rows += [('opd', route, s, k, 'distance', v) for k, v in sorted(V.items())]
    with open(f'{OUT}/rev_train_curves.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['stage', 'route', 'size', 'step', 'metric', 'value']); w.writerows(rows)
    print('rows', len(rows), '->', f'{OUT}/rev_train_curves.csv')


if __name__ == '__main__':
    export_samples()
    export_curves()
