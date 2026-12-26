import os
"""Setup figures: pipeline diagram, OPD validation curves, SFT loss curves (appendix).

  figures/fig_setup_pipeline.pdf   experimental pipeline (routes, control, evaluation)
  figures/fig_setup_opd_val.pdf    validation accuracy (AMC23, strict) during distillation, all routes and sizes
  figures/app_sft_loss.pdf         SFT training / validation loss for both fine-tuning sources (appendix)
Run from repo root with the same environment as paper_figures.py.
"""
import csv, re, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revdata  # noqa: E402
import paper_figures as P  # noqa: E402  (shared style, save(), colours)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, MUT, GRID = P.INK, P.MUT, P.GRID
ROUTE_STYLE = {'same-problem teacher-SFT': ('Thinking route', P.C_THINK, '-'),
               'non-thinking': ('Non-thinking route', P.C_NOTHINK, '-'),
               'external-SFT': ('Control', P.C_EXT, (0, (4, 2)))}
SIZES = ['4B', '1.7B', '0.6B']


# ----------------------------------------------------------------- pipeline diagram
def pipeline(name):
    """Pipeline: students -> Step 1 SFT -> Step 2 OPD -> evaluation grid, with the size of the study."""
    import gzip
    n_samples = sum(1 for _ in gzip.open(os.path.join(revdata.DATA, 'rev_samples.csv.gz'), 'rt')) - 1
    fig, ax = plt.subplots(figsize=(P.TW, 2.35))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100); ax.set_ylim(-0.5, 46); ax.axis('off')
    PAPER, LINE = '#f6f5f1', '#c9c7c0'

    def card(x, y, w, h, title, sub, c, fc='white', lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.1', fc=fc, ec=c, lw=lw))
        small = h < 8
        ax.text(x + 1.2, y + h - (0.9 if small else 1.5), title, ha='left', va='top', fontsize=6.0 if small else 6.3,
                color=INK, weight='bold')
        if sub:
            ax.text(x + 1.2, y + (0.6 if small else 1.3), sub, ha='left', va='bottom', fontsize=5.3 if small else 5.5,
                    color=MUT, linespacing=1.15)

    def arrow(x0, y0, x1, y1, c, ls='-'):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=0.9, ls=ls,
                    shrinkA=0, shrinkB=0, mutation_scale=7, connectionstyle='arc3,rad=0'))

    # column headers
    for x, w, t in ((0.5, 15, 'Students'), (21, 25, 'Step 1: fine-tuning (SFT)'), (52, 22, 'Step 2: distillation (OPD)'),
                    (79.5, 20.3, 'Evaluation')):
        ax.add_patch(FancyBboxPatch((x, 41.2), w, 3.6, boxstyle='round,pad=0.15,rounding_size=0.8', fc=PAPER, ec='none'))
        ax.text(x + w / 2, 43.0, t, ha='center', va='center', fontsize=6.6, color=INK, weight='bold')
    # students: one box, every size goes through every route
    ax.add_patch(FancyBboxPatch((1.2, 9), 13.6, 26, boxstyle='round,pad=0.25,rounding_size=1.1', fc=PAPER, ec=LINE, lw=0.8))
    ax.text(8, 31.5, 'Qwen3 base', ha='center', va='center', fontsize=6.3, color=INK, weight='bold')
    for k, sz in enumerate(['4B', '1.7B', '0.6B']):
        ax.add_patch(FancyBboxPatch((3.4, 24.6 - 5.8 * k), 9.2, 4.2, boxstyle='round,pad=0.15,rounding_size=0.8',
                                    fc='white', ec=LINE, lw=0.6))
        ax.text(8, 26.7 - 5.8 * k, sz, ha='center', va='center', fontsize=6.2, color=INK)
    ax.text(8, 10.9, 'each size,\nevery route', ha='center', va='center', fontsize=5.2, color=MUT, linespacing=1.1)
    # routes: (y of the row, colour, label, SFT card, OPD cards [(y, h, title, sub)])
    rows = [(30.5, P.C_THINK, 'Thinking route', ('teacher’s own solutions', '5,878 solutions to 4,909 problems'),
             [(34.2, 6.6, 'Qwen3-8B (thinking)', '142 steps'), (26.2, 6.6, 'Qwen3-4B (thinking)', '1.7B only, 142 steps')]),
            (15.5, P.C_EXT, 'Control', ('DeepSeek-R1 solutions', '5,878 solutions to 5,878 problems'),
             [(15.5, 8.0, 'Qwen3-8B (thinking)', '142 steps')]),
            (3.5, P.C_NOTHINK, 'Non-thinking route', None, [(3.5, 8.0, 'Qwen3-8B (non-thinking)', '212 steps')])]
    for y, c, lab, sft, opds in rows:
        yc = y + 4
        arrow(15.2, 22 + (y - 15.5) * 0.25, 20.6, yc, c)
        if sft:
            card(21, y, 25, 8, sft[0], sft[1], c)
            ax.text(21.2, y + 8.7, lab, ha='left', va='bottom', fontsize=5.8, color=c, weight='bold')
        else:
            ax.plot([21, 50.6], [yc, yc], color=c, lw=0.9, ls=(0, (2.5, 2)))
            ax.text(21.2, yc + 0.9, lab, ha='left', va='bottom', fontsize=5.8, color=c, weight='bold')
            ax.text(45.5, yc + 0.9, 'no fine-tuning', ha='right', va='bottom', fontsize=5.6, color=MUT)
        for oy, oh, title, sub in opds:
            arrow(46.4 if sft else 50.5, yc, 51.6, oy + oh / 2, c)
            card(52, oy, 22, oh, title, sub, c, fc='white' if oh == 8 or title.startswith('Qwen3-8B') else '#fbeee6')
            arrow(74.4, oy + oh / 2, 79.3, 22.5 + (oy + oh / 2 - 19.5) * 0.35, P.MUT)
    ax.text(63, 1.2, 'DAPO-Math problems \u00b7 per-token reverse KL', ha='center', va='center', fontsize=5.4, color=MUT)
    # evaluation: a small attempts x budget grid
    ax.add_patch(FancyBboxPatch((79.5, 6.5), 20.3, 32, boxstyle='round,pad=0.25,rounding_size=1.1', fc='white',
                                ec=LINE, lw=0.9))
    ax.text(89.6, 36.3, 'GSM8K · AMC23\nAIME 2026 · BBH', ha='center', va='top', fontsize=6.0, color=INK,
            weight='bold', linespacing=1.15)
    gx, gy, cw, ch = 86.0, 15.5, 2.0, 1.75
    vals = np.array([[(-1 + 0.5 * i - 0.35 * j) for j in range(6)] for i in range(6)])
    for i in range(6):
        for j in range(6):
            v = max(-1, min(1, vals[i, j] / 2))
            ax.add_patch(plt.Rectangle((gx + j * cw, gy + i * ch), cw * 0.92, ch * 0.88, lw=0, color=P.DIV((v + 1) / 2)))
    ax.text(gx + 3 * cw, gy - 1.3, 'attempts k = 1 … 120', ha='center', va='top', fontsize=5.4, color=MUT)
    ax.text(gx - 0.6, gy + 3 * ch, 'budget\n1k\u202630k', ha='right', va='center', fontsize=5.0, color=MUT,
            linespacing=1.05)
    ax.text(89.6, 10.5, f'120 attempts per problem\n{n_samples / 1000:.0f}k scored answers', ha='center', va='center',
            fontsize=5.6, color=INK, linespacing=1.2)
    P.save(fig, name)


# ----------------------------------------------------------------- OPD validation curves
def opd_val(name):
    D = defaultdict(list)
    for r in csv.DictReader(open(revdata.DATA + '/revision_val.csv')):
        D[(r['route'], r['size'])].append((int(r['step']), float(r['val_amc23_strict'])))
    fig, axs = plt.subplots(1, 3, figsize=(P.TW, 1.95), sharey=False,
                            gridspec_kw={'wspace': 0.28, 'left': 0.075, 'right': 0.99, 'top': 0.80, 'bottom': 0.2})
    for ax, s in zip(axs, SIZES):
        for route, (lab, c, ls) in ROUTE_STYLE.items():
            pts = sorted(D[(route, s)])
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, [100 * v for v in y], color=c, lw=1.4, ls=ls, marker='o', ms=2.2)
        ax.set_title(s, color=INK, pad=3)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_xlabel('distillation step', fontsize=6.5, labelpad=1.5)
        ax.set_xlim(-5, 215)
        ax.set_xticks([0, 50, 100, 150, 200])
    axs[0].set_ylabel('AMC23 validation\naccuracy (%)', color=INK, fontsize=6.8)
    fig.legend([Line2D([], [], color=c, lw=1.4, ls=ls) for _, c, ls in ROUTE_STYLE.values()],
               [l for l, _, _ in ROUTE_STYLE.values()], loc='upper center', ncol=3, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.53, 1.0))
    P.save(fig, name)


# ----------------------------------------------------------------- SFT loss (appendix)
def sft_curve(source, size):
    """Fine-tuning loss (train, val) for one source ('teacher' = thinking route, 'external' = control) and size."""
    route = {'teacher': 'thinking', 'external': 'control'}[source]
    C = revdata.curves()
    return C[('sft', route, size, 'loss_train')], C.get(('sft', route, size, 'loss_val'), [])


def sft_loss(name):
    L = 'outputs/archive/'
    src = {('teacher', '4B'): L + 'runs/coldstart_4b_sameprobT/slurm.log',
           ('teacher', '1.7B'): L + 'runs/coldstart_1p7b_sameprobT/slurm.log',
           ('teacher', '0.6B'): L + 'runs/coldstart_0p6b_sameprobT/slurm.log',
           ('external', '4B'): L + 'logs/2026-09-04_coldstart_cs_4b_j5180871.log',
           ('external', '1.7B'): L + 'logs/2026-09-04_coldstart_cs_1p7b_j5180872.log',
           ('external', '0.6B'): L + 'logs/2026-09-04_coldstart_cs_0p6b_j5180873.log'}
    sty = {'teacher': ('teacher’s own solutions (thinking route)', P.C_THINK),
           'external': ('DeepSeek-R1 solutions (control)', P.C_EXT)}
    fig, axs = plt.subplots(1, 3, figsize=(P.TW, 1.95), sharey=True,
                            gridspec_kw={'wspace': 0.12, 'left': 0.075, 'right': 0.99, 'top': 0.80, 'bottom': 0.2})
    for ax, s in zip(axs, SIZES):
        for k, (lab, c) in sty.items():
            tr, va = sft_curve(k, s)
            x = np.array([a for a, _ in tr])
            y = np.array([b for _, b in tr])
            w = 15
            ys = np.convolve(y, np.ones(w) / w, mode='valid')
            ax.plot(x, y, color=c, lw=0.4, alpha=0.25)
            ax.plot(x[w - 1:], ys, color=c, lw=1.3)
            if va:
                ax.plot([a for a, _ in va], [b for _, b in va], 'o', color=c, ms=2.4, mec='white', mew=0.3)
        ax.set_title(s, color=INK, pad=3)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_xlabel('fine-tuning step', fontsize=6.5, labelpad=1.5)
    axs[0].set_ylabel('loss', color=INK)
    h = [Line2D([], [], color=c, lw=1.3) for _, c in sty.values()] + \
        [Line2D([], [], color=MUT, lw=1.3), Line2D([], [], color=MUT, marker='o', ls='', ms=3)]
    fig.legend(h, [l for l, _ in sty.values()] + ['training (smoothed)', 'validation'], loc='upper center', ncol=4,
               frameon=False, fontsize=6.3, bbox_to_anchor=(0.53, 1.0))
    P.save(fig, name)


# ----------------------------------------------------------------- distance to the teacher during distillation (appendix)
def kl_curves(name):
    """Per-token mean |log pi_student - log pi_teacher| on the student's own rollouts (verl metric
    actor/distillation/abs_loss, k1 estimator), every training step, smoothed over 10 steps."""
    A = 'outputs/archive/'
    runs = {('thinking', '4B'): A + 'runs/A_A1_4b_SPT_s1/slurm.log', ('thinking', '1.7B'): A + 'runs/A_A2_1p7b_SPT_s1/slurm.log',
            ('thinking', '0.6B'): A + 'runs/A_A3_0p6b_SPT_s1/slurm.log',
            ('control', '4B'): A + 'logs/opd_A1_4b_s2_j5185990.log', ('control', '1.7B'): A + 'runs/A_A2_1p7b_s2/slurm.log',
            ('control', '0.6B'): A + 'runs/A_A3_0p6b_s2/slurm.log',
            ('nonthinking', '4B'): A + 'runs/E_E1_4b_s1/slurm.log', ('nonthinking', '1.7B'): A + 'runs/E_E2_1p7b_s1/slurm.log',
            ('nonthinking', '0.6B'): A + 'runs/E_E3_0p6b_s1/slurm.log'}
    sty = {'thinking': ('Thinking route', P.C_THINK, '-', 142), 'control': ('Control', P.C_EXT, (0, (4, 2)), 142),
           'nonthinking': ('Non-thinking route', P.C_NOTHINK, '-', 212)}
    fig, axs = plt.subplots(1, 3, figsize=(P.TW, 1.95), sharey=True,
                            gridspec_kw={'wspace': 0.12, 'left': 0.085, 'right': 0.99, 'top': 0.80, 'bottom': 0.2})
    out = {}
    for ax, s in zip(axs, SIZES):
        for r, (lab, c, ls, last) in sty.items():
            V = {}
            if ('opd', r, s, 'distance') not in revdata.curves():
                continue  # the Qwen3-4B teacher run exists at 1.7B only
            V = {k: v for k, v in revdata.curves()[('opd', r, s, 'distance')] if k <= last}
            x = np.array(sorted(V)); y = np.array([V[k] for k in x])
            w = 10
            ys = np.convolve(y, np.ones(w) / w, mode='valid')
            ax.plot(x, y, color=c, lw=0.4, alpha=0.25)
            ax.plot(x[w - 1:], ys, color=c, lw=1.4, ls=ls)
            out[(r, s)] = (y[:10].mean(), y[-10:].mean())
        ax.set_title(s, color=INK, pad=3)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_xlabel('distillation step', fontsize=6.5, labelpad=1.5)
    axs[0].set_ylabel('mean |log-ratio| per token', color=INK, fontsize=6.8)
    fig.legend([Line2D([], [], color=c, lw=1.4, ls=ls) for _, c, ls, _ in sty.values()], [l for l, _, _, _ in sty.values()],
               loc='upper center', ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.53, 1.0))
    P.save(fig, name)
    return out


# ----------------------------------------------------------------- both training stages in one figure
def two_stage(name):
    L = 'outputs/archive/'
    sft_src = {('teacher', '4B'): L + 'runs/coldstart_4b_sameprobT/slurm.log', ('teacher', '1.7B'): L + 'runs/coldstart_1p7b_sameprobT/slurm.log',
               ('teacher', '0.6B'): L + 'runs/coldstart_0p6b_sameprobT/slurm.log',
               ('external', '4B'): L + 'logs/2026-09-04_coldstart_cs_4b_j5180871.log', ('external', '1.7B'): L + 'logs/2026-09-04_coldstart_cs_1p7b_j5180872.log',
               ('external', '0.6B'): L + 'logs/2026-09-04_coldstart_cs_0p6b_j5180873.log'}
    sft_sty = {'teacher': ('teacher\u2019s own solutions (thinking route)', P.C_THINK, '-'),
               'external': ('DeepSeek-R1 solutions (control)', P.C_EXT, (0, (4, 2)))}
    opd_runs = {('thinking', '4B'): L + 'runs/A_A1_4b_SPT_s1/slurm.log', ('thinking', '1.7B'): L + 'runs/A_A2_1p7b_SPT_s1/slurm.log',
                ('thinking', '0.6B'): L + 'runs/A_A3_0p6b_SPT_s1/slurm.log',
                ('control', '4B'): L + 'logs/opd_A1_4b_s2_j5185990.log', ('control', '1.7B'): L + 'runs/A_A2_1p7b_s2/slurm.log',
                ('control', '0.6B'): L + 'runs/A_A3_0p6b_s2/slurm.log',
                ('nonthinking', '4B'): L + 'runs/E_E1_4b_s1/slurm.log', ('nonthinking', '1.7B'): L + 'runs/E_E2_1p7b_s1/slurm.log',
                ('nonthinking', '0.6B'): L + 'runs/E_E3_0p6b_s1/slurm.log'}
    opd_sty = {'thinking': ('thinking route', P.C_THINK, '-', 142), 'control': ('control', P.C_EXT, (0, (4, 2)), 142),
               'nonthinking': ('non-thinking route', P.C_NOTHINK, '-', 212),
               'teacher4b': ('teacher Qwen3-4B (1.7B)', P.C_THINK, (0, (1, 1.2)), 142)}
    fig, axs = plt.subplots(2, 3, figsize=(P.TW, 3.0), gridspec_kw={'hspace': 0.75, 'wspace': 0.14, 'left': 0.085,
                                                                    'right': 0.99, 'top': 0.87, 'bottom': 0.11})
    for j, s in enumerate(SIZES):
        ax = axs[0, j]
        for k, (lab, c, ls) in sft_sty.items():
            tr, va = sft_curve(k, s)
            x = np.array([a for a, _ in tr]); y = np.array([b for _, b in tr]); w = 15
            ax.plot(x, y, color=c, lw=0.35, alpha=0.2)
            ax.plot(x[w - 1:], np.convolve(y, np.ones(w) / w, mode='valid'), color=c, lw=1.3, ls=ls)
            if va:
                ax.plot([a for a, _ in va], [b for _, b in va], 'o', color=c, ms=2.0, mec='white', mew=0.3)
        ax.set_title(s, color=INK, pad=3)
        ax.set_ylim(0.15, 0.8)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_xlabel('fine-tuning step', fontsize=6.3, labelpad=1)
        if j:
            ax.set_yticklabels([])
        ax = axs[1, j]
        for r, (lab, c, ls, last) in opd_sty.items():
            if ('opd', r, s, 'distance') not in revdata.curves():
                continue  # the Qwen3-4B teacher run exists at 1.7B only
            V = {k: v for k, v in revdata.curves()[('opd', r, s, 'distance')] if k <= last}
            x = np.array(sorted(V)); y = np.array([V[q] for q in x]); w = 10
            ax.plot(x, y, color=c, lw=0.35, alpha=0.2)
            ax.plot(x[w - 1:], np.convolve(y, np.ones(w) / w, mode='valid'), color=c, lw=1.3, ls=ls)
        ax.set_ylim(0, 1.3)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_xlabel('distillation step', fontsize=6.3, labelpad=1)
        if j:
            ax.set_yticklabels([])
    axs[0, 0].set_ylabel('SFT loss', color=INK, fontsize=6.8)
    axs[1, 0].set_ylabel('distance to teacher', color=INK, fontsize=6.8)
    fig.text(0.01, 0.975, 'Step 1: SFT', fontsize=7.5, weight='bold', color=INK, va='top')
    fig.text(0.01, 0.47, 'Step 2: OPD', fontsize=7.5, weight='bold', color=INK, va='top')
    h1 = [Line2D([], [], color=c, lw=1.3, ls=ls) for _, c, ls in sft_sty.values()] + [Line2D([], [], color=MUT, marker='o', ls='', ms=3)]
    fig.legend(h1, [l for l, _, _ in sft_sty.values()] + ['validation'], loc='upper right', ncol=3, frameon=False,
               fontsize=6.0, bbox_to_anchor=(0.995, 0.985))
    h2 = [Line2D([], [], color=c, lw=1.3, ls=ls) for _, c, ls, _ in opd_sty.values()]
    fig.legend(h2, [l for l, _, _, _ in opd_sty.values()], loc='upper right', ncol=4, frameon=False, fontsize=6.0,
               bbox_to_anchor=(0.995, 0.48))
    P.save(fig, name)


if __name__ == '__main__':
    pipeline('fig_setup_pipeline')
    two_stage('fig_two_stage')
    opd_val('app_opd_val')
