"""Data layer of the revised paper: everything is computed from two compact files (no generations needed).

  data/tables/rev_samples.csv.gz   one row per evaluation sample (see export_rev_data.py)
  data/tables/rev_train_curves.csv training curves of both stages
"""
import csv, gzip, os
from collections import defaultdict
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
CODEDIR = HERE


def _find(env, *rel):
    if os.environ.get(env):
        return os.environ[env]
    for up in (('..',), ('..', '..')):  # package layout (code_rev/) or repository layout (opd_analysis/code/)
        p = os.path.normpath(os.path.join(HERE, *up, *rel))
        if os.path.exists(p):
            return p
    raise FileNotFoundError('cannot locate ' + os.path.join(*rel))


DATA = _find('REV_DATA', 'data', 'tables')     # rev_samples.csv.gz, rev_train_curves.csv, revision_val.csv
PAPER = _find('REV_PAPER', 'generated')          # LaTeX source: tables/ and figures/ are written here
NONTHINKING = ('Base', 'EOPD-212steps', 'Qwen3-8B-nothink')


def thinking(model):
    return not model.endswith(NONTHINKING)


@lru_cache(maxsize=1)
def _samples():
    D = defaultdict(list)
    with gzip.open(os.path.join(DATA, 'rev_samples.csv.gz'), 'rt') as fh:
        for r in csv.DictReader(fh):
            to_i = lambda x: int(x) if x != '' else None
            D[(r['model'], r['bench'])].append((int(r['problem_id']), int(r['base']), to_i(r['stop']),
                                                to_i(r['closed']), int(r['score']), to_i(r['tokens']),
                                                int(r.get('batch') or 0)))
    # order every model's samples as they were drawn: base samples first, then top-up batches by time
    return {k: [x[:6] for x in sorted(v, key=lambda x: (-x[1], x[6]))] for k, v in D.items()}


def rows(model, bench, base_only=False):
    """(problem_id, base, stop, closed, score, tokens) for every sample."""
    R = _samples()[(model, bench)]
    return [r for r in R if r[1]] if base_only else R


def correct(r, model, bench, budget=None):
    """Strict correctness of one sample; BBH rows already carry the strict flag."""
    if bench == 'bbh_free':
        return bool(r[4])
    ok = r[2] == 1 and r[4] == 1 and (r[3] == 1 or not thinking(model))
    return ok and (budget is None or r[5] <= budget)


CAP = 120  # default cap for extended mathematics estimates


def counts(model, bench, budget=None, base_only=False, cap=CAP):
    """{problem_id: [n, c]} with strict scoring, optionally under an answer budget.
    At most `cap` samples per problem are used, the base samples first, with sample counts potentially differing across checkpoints.
    Use base_only=True for the uniform first round. cap=None retains every sample.
    For BBH, use rows() to select prefixes other than the initial eight."""
    C = defaultdict(lambda: [0, 0])
    for r in rows(model, bench, base_only):  # already in the order the samples were drawn
        if cap is not None and bench != 'bbh_free' and C[r[0]][0] >= cap:
            continue
        C[r[0]][0] += 1
        C[r[0]][1] += correct(r, model, bench, budget)
    return dict(C)


@lru_cache(maxsize=1)
def curves():
    """{(stage, route, size, metric): [(step, value), ...]}"""
    D = defaultdict(list)
    with open(os.path.join(DATA, 'rev_train_curves.csv')) as fh:
        for r in csv.DictReader(fh):
            D[(r['stage'], r['route'], r['size'], r['metric'])].append((int(r['step']), float(r['value'])))
    return {k: sorted(v) for k, v in D.items()}
