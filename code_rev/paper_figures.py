"""Paper-ready figures (PDF at final print size + PNG preview) for the revised results.

Main text
  fig_main_heatmap.pdf        attempts x answer-budget heatmap, thinking route (GSM8K to 8k, AMC23/AIME to 30k)
  fig_main_teacher_share.pdf  share of the teacher's pass@1 reached by the student (progress bars)
Appendix
  app_heatmap_external.pdf    same heatmap for the external-SFT control
  app_passk_{thinking,nonthinking,external}.pdf   before/after pass@k curves at the full budget
  app_aime_passk.pdf          AIME 4B pass@k up to 480 samples
  app_budget_curves.pdf       pass@1 and pass@120 vs answer budget

All numbers: strict scoring; "best model before OPD" = at each point, the higher of the pretrained model and the
route's SFT start. Data come from the caches built by endpoints_final.py / plot_heatmap_main.py / plot_budget.py.
Run from repo root:  python opd_analysis/code/paper_figures.py
"""
import json, glob, os, pickle, sys
from collections import defaultdict
import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import revdata  # noqa: E402
from endpoints_final import pk  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = revdata.PAPER + '/figures'
PREV = revdata.PAPER + '/drafts/preview'
os.makedirs(PREV, exist_ok=True)

# ---------------------------------------------------------------- style (matches the paper's Times body text)
TW = 5.5  # ICLR text width, inches
INK, MUT, GRID, BG, TRACK, PRE = '#0b0b0b', '#52514e', '#e6e5e0', '#ffffff', '#ecebe6', '#a9a8a2'
C_THINK, C_NOTHINK, C_EXT = '#eb6834', '#6250d6', '#1baf7a'
C_BLUE, C_RED, C_MID = '#2a78d6', '#e34948', '#f0efec'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'axes.edgecolor': '#b5b4ae', 'axes.linewidth': 0.5, 'xtick.color': MUT,
    'ytick.color': MUT, 'axes.labelcolor': MUT, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2,
    'pdf.fonttype': 42, 'savefig.facecolor': BG, 'figure.facecolor': BG, 'axes.facecolor': BG})
DIV = LinearSegmentedColormap.from_list('div', [C_BLUE, C_MID, C_RED])


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight', pad_inches=0.02, metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(f'{PREV}/{name}.png', dpi=220, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', f'{OUT}/{name}.pdf')


R = pickle.load(open(f'{CODE}/endpoints_final.pkl', 'rb'))   # first 120 samples per problem
RA = pickle.load(open(f'{CODE}/endpoints_all.pkl', 'rb'))  # every sample (AIME 480-sample figure only)
ROUTES = {
    'thinking': dict(name='Thinking route', sub='SFT on the teacher’s own solutions → distillation', pre=['Base', 'ColdStart_sameprobT'],
                     start='ColdStart_sameprobT', opd='OPD-SPT-142steps-s1', teacher='Qwen3-8B', col=C_THINK),
    'nonthinking': dict(name='Non-thinking route', sub='pretrained → distillation', pre=['Base'], start='Base',
                        opd='EOPD-212steps', teacher='Qwen3-8B-nothink', col=C_NOTHINK),
    'external': dict(name='Control', sub='SFT on DeepSeek-R1 solutions → distillation', pre=['Base', 'ColdStart'],
                     start='ColdStart', opd='OPD-142steps-s2', teacher='Qwen3-8B', col=C_EXT),
}


# ================================================================ 1. heatmaps (attempts x answer budget)
def heatmap(route, name):
    ro = ROUTES[route]
    KS = [1, 2, 4, 8, 16, 32, 64, 120]
    BG_ = [1024, 2048, 3072, 4096, 6144, 8192]
    BA = [2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576, 30720]
    G = {}
    for b, s, BU in [('gsm8k200', x, BG_) for x in ['4B', '1.7B', '0.6B']] + [('amc23', x, BA) for x in ['4B', '1.7B', '0.6B']] + \
            [('aime_2026', '4B', BA)]:
        for m in ('Base', ro['start'], ro['opd']):
            for B in BU:
                C = revdata.counts(f'Qwen3-{s}-{m}', b, budget=B)
                for k in KS:
                    G[(b, s, m, B, k)] = pk(C, k)
                    # too few samples: an unsolved problem with fewer than k samples at this budget
                    G[('short', b, s, m, B, k)] = any(x == 0 and n < k for n, x in C.values())
    panels = [('gsm8k200', 'GSM8K', '4B', BG_), ('gsm8k200', 'GSM8K', '1.7B', BG_), ('gsm8k200', 'GSM8K', '0.6B', BG_), None,
              ('amc23', 'AMC23', '4B', BA), ('amc23', 'AMC23', '1.7B', BA), ('amc23', 'AMC23', '0.6B', BA),
              ('aime_2026', 'AIME 2026', '4B', BA)]
    fig, axs = plt.subplots(2, 4, figsize=(TW, 4.55), gridspec_kw={'height_ratios': [6, 9], 'hspace': 0.30, 'wspace': 0.18,
                                                                     'left': 0.075, 'right': 0.985, 'top': 0.95, 'bottom': 0.07})
    for ax, p in zip(axs.flat, panels):
        if p is None:
            ax.axis('off')
            ax.text(0.5, 0.97, 'after distillation minus best\nbefore distillation (points)', transform=ax.transAxes, color=INK,
                    fontsize=7, weight='bold', va='top', ha='center', linespacing=1.25)
            cax = ax.inset_axes([0.10, 0.55, 0.80, 0.11])
            cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIV, norm=plt.Normalize(-50, 50)), cax=cax,
                              orientation='horizontal', ticks=[-50, 0, 50])
            cb.ax.set_xticklabels(['−50', '0', '+50'])
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=0, colors=MUT, labelsize=6.3, pad=1.5)
            ax.text(0.10, 0.70, 'behind', transform=ax.transAxes, color=C_BLUE, fontsize=6.8, weight='bold', va='bottom')
            ax.text(0.90, 0.70, 'ahead', transform=ax.transAxes, color=C_RED, fontsize=6.8, weight='bold', va='bottom', ha='right')
            ax.text(0.5, 0.08, 'GSM8K budget stops at 8k\n(its generation limit)', transform=ax.transAxes,
                    color=MUT, fontsize=6.2, va='bottom', ha='center', linespacing=1.25)
            continue
        b, bn, s, BU = p
        Z = np.array([[100 * (G[(b, s, ro['opd'], B, k)] - max(G[(b, s, 'Base', B, k)], G[(b, s, ro['start'], B, k)]))
                       for k in KS] for B in BU])
        ax.imshow(Z, cmap=DIV, vmin=-50, vmax=50, origin='lower', aspect='auto')
        for i, B in enumerate(BU):
            for j, k in enumerate(KS):
                if any(G[('short', b, s, m, B, k)] for m in ('Base', ro['start'], ro['opd'])):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color='#d9d8d3', lw=0))
                    ax.text(j, i, '\u2013', ha='center', va='center', fontsize=5.3, color=MUT)
                    continue
                v = int(round(Z[i, j]))
                t = '0' if v == 0 else f'{v:+d}'.replace('-', '−')
                ax.text(j, i, t, ha='center', va='center', fontsize=5.3, color='white' if abs(Z[i, j]) > 30 else INK)
        ax.set_xticks(range(len(KS)))
        ax.set_xticklabels(KS, fontsize=5.8)
        ax.set_yticks(range(len(BU)))
        ax.set_yticklabels([f'{B / 1024:g}k' for B in BU], fontsize=5.8)
        ax.set_title(f'{bn} · {s}', color=INK, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=1.5)
        ax.set_xlabel('k (attempts per problem)', fontsize=6.3, labelpad=1.5)
    for r in (0, 1):
        axs[r, 0].set_ylabel('answer budget (tokens)', fontsize=6.5)
    save(fig, name)


def heatmap_teacher4b(name):
    """1.7B thinking route distilled from Qwen3-8B (main) and from Qwen3-4B: OPD minus the best before, as fig_main_heatmap."""
    BG_ = [1024, 2048, 3072, 4096, 6144, 8192]
    BA = [2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576, 30720]
    pre = ['Qwen3-1.7B-Base', 'Qwen3-1.7B-ColdStart_sameprobT']
    panels = [('gsm8k200', 'GSM8K', 'Qwen3-1.7B-OPD-SPT-142steps-s1', 'teacher Qwen3-8B', BG_, [1, 2, 4, 8, 16, 32]),
              ('gsm8k200', 'GSM8K', 'Qwen3-1.7B-OPD-SPT-T4B-142steps-s1', 'teacher Qwen3-4B', BG_, [1, 2, 4, 8, 16, 32]),
              ('amc23', 'AMC23', 'Qwen3-1.7B-OPD-SPT-142steps-s1', 'teacher Qwen3-8B', BA, [1, 2, 4, 8, 16, 32, 64, 120]),
              ('amc23', 'AMC23', 'Qwen3-1.7B-OPD-SPT-T4B-142steps-s1', 'teacher Qwen3-4B', BA, [1, 2, 4, 8, 16, 32, 64, 120])]
    fig, axs = plt.subplots(1, 4, figsize=(TW, 2.25), gridspec_kw={'wspace': 0.28, 'left': 0.07, 'right': 0.99,
                                                                    'top': 0.86, 'bottom': 0.17})
    for ax, (b, bn, opd, tl, BU, KS) in zip(axs, panels):
        Z = np.array([[100 * (pk(revdata.counts(opd, b, budget=B), k) -
                              max(pk(revdata.counts(m, b, budget=B), k) for m in pre)) for k in KS] for B in BU])
        ax.imshow(Z, cmap=DIV, vmin=-50, vmax=50, origin='lower', aspect='auto')
        for i, B in enumerate(BU):
            for j, k in enumerate(KS):
                if any(any(x == 0 and n < k for n, x in revdata.counts(m, b, budget=B).values()) for m in pre + [opd]):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color='#d9d8d3', lw=0))
                    ax.text(j, i, '\u2013', ha='center', va='center', fontsize=5.0, color=MUT)
                    continue
                v = int(round(Z[i, j]))
                t = '0' if v == 0 else f'{v:+d}'.replace('-', '−')
                ax.text(j, i, t, ha='center', va='center', fontsize=5.0, color='white' if abs(Z[i, j]) > 30 else INK)
        ax.set_xticks(range(len(KS)))
        ax.set_xticklabels(KS, fontsize=5.6)
        ax.set_yticks(range(len(BU)))
        ax.set_yticklabels([f'{B / 1024:g}k' for B in BU], fontsize=5.6)
        ax.set_title(f'{bn} · 1.7B · {tl}', color=INK, pad=3, fontsize=6.6)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=1.5)
        ax.set_xlabel('k (attempts per problem)', fontsize=6.0, labelpad=1.5)
    axs[0].set_ylabel('answer budget (tokens)', fontsize=6.3)
    save(fig, name)


# ================================================================ 2. share of the teacher reached (progress bars)
def bbh(pat):
    """BBH counts {problem_id: [n, c]} (strict) from rev_samples.csv.gz; pat names the model as in the eval directory."""
    m = pat.split('__')[0]
    return revdata.counts('Qwen3-8B-nothink' if m.startswith('Qwen3-8B-nothink') else m, 'bbh_free', base_only=True)  # first 8 samples

def load_bbh():
    for s in ['4B', '1.7B', '0.6B']:
        for m in ['Base', 'ColdStart_sameprobT', 'OPD-SPT-142steps-s1', 'ColdStart', 'OPD-142steps-s2', 'EOPD-212steps']:
            R[('bbh_free', f'Qwen3-{s}-{m}')] = bbh(f'Qwen3-{s}-{m}__bbh_free__n8_t8192')
    R[('bbh_free', 'Qwen3-8B')] = bbh('Qwen3-8B__bbh_free__n8_t8192')
    R[('bbh_free', 'Qwen3-8B-nothink')] = bbh('Qwen3-8B-nothink-x8?__bbh_free__*')


def teacher_share(name):
    groups = [('gsm8k200', 'GSM8K', ['4B', '1.7B', '0.6B']), ('amc23', 'AMC23', ['4B', '1.7B', '0.6B']),
              ('aime_2026', 'AIME 2026', ['4B']), ('bbh_free', 'BBH (out of domain)', ['4B', '1.7B', '0.6B'])]
    fig, axs = plt.subplots(1, 2, figsize=(TW, 3.55), sharey=True,
                            gridspec_kw={'wspace': 0.14, 'left': 0.06, 'right': 0.985, 'top': 0.875, 'bottom': 0.13})
    ratio = lambda b, m, T: pk(R[(b, m)], 1) / pk(R[(b, T)], 1)
    for ax, key in zip(axs, ['thinking', 'nonthinking']):
        ro = ROUTES[key]
        y, yt, yl = 0, [], []
        for b, bn, sizes in groups:
            ax.text(0, -(y + 0.42), bn, fontsize=7, weight='bold', color=INK, ha='left', va='center')
            for s in sizes:
                y += 1
                bef = min(1, max(ratio(b, f'Qwen3-{s}-{m}', ro['teacher']) for m in ro['pre']))
                aft = min(1, ratio(b, f'Qwen3-{s}-{ro["opd"]}', ro['teacher']))
                ax.barh(-y, 1, height=0.62, color=TRACK, lw=0)
                ax.barh(-y, bef, height=0.62, color=PRE, lw=0)
                if aft > bef:
                    ax.barh(-y, aft - bef, left=bef, height=0.62, color=ro['col'], lw=0)
                lab = f'{round(100 * aft, 6):.0f}%'
                if aft > 0.9:  # near the teacher line: write the value inside the bar
                    ax.text(aft - 0.012, -y, lab, va='center', ha='right', fontsize=6.5, color='white', weight='bold')
                else:
                    ax.text(aft + 0.012, -y, lab, va='center', fontsize=6.5, color=INK, weight='bold')
                yt.append(-y)
                yl.append(s)
            y += 0.95
        ax.set_ylim(-y + 0.35, 0.05)
        ax.set_yticks(yt)
        ax.set_yticklabels(yl)
        ax.tick_params(axis='y', length=0, pad=2)
        ax.set_xlim(0, 1.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(['0%', '25%', '50%', '75%', 'teacher'])
        ax.axvline(1, color=MUT, lw=0.6, ls=(0, (2, 2)))
        for sp in ['left', 'bottom']:
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis='x', length=0)
        ax.text(0, 1.075, ro['name'], transform=ax.transAxes, fontsize=8, weight='bold', color=ro['col'])
        ax.text(0, 1.03, 'fine-tuned start \u2192 distilled' if key == 'thinking' else 'pretrained \u2192 distilled',
                transform=ax.transAxes, fontsize=6.3, color=MUT)
        ax.set_xlabel('student pass@1 as a share of the teacher’s', fontsize=6.5, labelpad=2)
    fig.legend([Patch(color=PRE), Patch(color=C_THINK), Patch(color=C_NOTHINK), Patch(color=TRACK)],
               ['best performance before distillation', 'gain from distillation (thinking)', 'gain from distillation (non-thinking)', 'remaining gap to the teacher'],
               loc='lower center', ncol=4, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.005))
    save(fig, name)


# ================================================================ 3. before/after pass@k curves (appendix)
def passk_curves(route, name):
    ro = ROUTES[route]
    K = np.arange(1, 121)
    fig, axs = plt.subplots(2, 3, figsize=(TW, 3.7), gridspec_kw={'hspace': 0.5, 'wspace': 0.32, 'left': 0.10,
                                                                   'right': 0.95, 'top': 0.80, 'bottom': 0.105})
    for i, (b, bn) in enumerate([('gsm8k200', 'GSM8K'), ('amc23', 'AMC23')]):
        for j, s in enumerate(['4B', '1.7B', '0.6B']):
            ax = axs[i, j]
            P = 100 * np.array([[pk(R[(b, f'Qwen3-{s}-{m}')], k) for k in K] for m in ro['pre']]).max(0)
            O = 100 * np.array([pk(R[(b, f'Qwen3-{s}-{ro["opd"]}')], k) for k in K])
            ax.fill_between(K, P, O, where=O >= P, interpolate=True, color=ro['col'], alpha=0.16, lw=0)
            ax.fill_between(K, P, O, where=O < P, interpolate=True, color='#3d3d3a', alpha=0.10, lw=0)
            ax.plot(K, P, color='#3d3d3a', lw=1.1)
            ax.plot(K, O, color=ro['col'], lw=1.5)
            for x in (1, 120):
                for arr, c, dx, ha in ((P, '#3d3d3a', 0, None), (O, ro['col'], 0, None)):
                    ax.plot([x], [arr[x - 1]], 'o', ms=2.4, color=c, mec=BG, mew=0.4, zorder=5)
            # end labels with dodge
            for x, side in ((1, 'left'), (120, 'right')):
                lo, hi = sorted([(P[x - 1], '#3d3d3a'), (O[x - 1], ro['col'])])
                yhi = max(hi[0], lo[0] + 8.5)
                xx = -4 if side == 'left' else 124
                ha = 'right' if side == 'left' else 'left'
                ax.text(xx, lo[0], f'{round(lo[0], 6):.0f}', color=lo[1], fontsize=5.8, va='center', ha=ha, weight='bold')
                ax.text(xx, yhi, f'{round(hi[0], 6):.0f}', color=hi[1], fontsize=5.8, va='center', ha=ha, weight='bold')
            ax.set_xlim(-22, 140)
            ax.set_ylim(0, 100)
            ax.set_xticks([1, 30, 60, 90, 120])
            ax.set_yticks([0, 50, 100])
            ax.spines['bottom'].set_bounds(1, 120)
            ax.grid(axis='y', color=GRID, lw=0.5)
            if i == 0:
                ax.set_title(s, color=INK, pad=3)
            if j == 0:
                ax.set_ylabel(f'{bn}  pass@k (%)', color=INK, fontsize=7)
            if i == 1:
                ax.set_xlabel('k (attempts per problem)', fontsize=6.5, labelpad=1.5)
    lab0 = 'before distillation (pretrained)' if len(ro['pre']) == 1 else 'best performance before distillation'
    fig.legend([Line2D([], [], color='#3d3d3a', lw=1.1), Line2D([], [], color=ro['col'], lw=1.5),
                Patch(color=ro['col'], alpha=0.3), Patch(color='#3d3d3a', alpha=0.2)],
               [lab0, 'after distillation', 'ahead after distillation', 'behind after distillation'], loc='upper left', ncol=4, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.005, 0.93), handlelength=1.4)
    fig.text(0.01, 0.975, f'{ro["name"]}: {ro["sub"]}', fontsize=8, weight='bold', color=INK, va='top')
    save(fig, name)


# ================================================================ 4. AIME up to 480 samples (appendix)
def aime_passk(name):
    b = 'aime_2026'
    series = [('Base', 'pretrained', '#8a8984', 1.0, '-'),
              ('ColdStart', 'control: fine-tuned start', C_EXT, 1.1, (0, (3, 1.5))),
              ('OPD-142steps-s2', 'control: after distillation', C_EXT, 1.5, '-'),
              ('ColdStart_sameprobT', 'thinking route: fine-tuned start', C_THINK, 1.1, (0, (3, 1.5))),
              ('OPD-SPT-142steps-s1', 'thinking route: after distillation', C_THINK, 1.5, '-')]
    fig, ax = plt.subplots(figsize=(TW * 0.75, 2.4), gridspec_kw={'left': 0.10, 'right': 0.98, 'top': 0.95, 'bottom': 0.16})
    for m, lab, c, lw, ls in series:
        C = RA[(b, f'Qwen3-4B-{m}')]
        nmax = 480 if min(n for n, _ in C.values()) >= 240 else 120
        K = np.arange(1, nmax + 1)
        y = [100 * pk(C, k) for k in K]
        ax.plot(K, y, color=c, lw=lw, ls=ls, label=f'{lab} ({round(y[-1], 6):.0f}% at k = {nmax})')
    ax.axvline(120, color=MUT, lw=0.5, ls=(0, (2, 2)))
    ax.text(124, 93, 'k = 120', fontsize=6, color=MUT)
    ax.legend(loc='lower right', frameon=False, fontsize=6, handlelength=2.2)
    ax.set_xlim(0, 480)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 120, 240, 360, 480])
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_xlabel('k (attempts per problem)')
    ax.set_ylabel('pass@k (%, AIME 2026, 4B)')
    save(fig, name)


# ================================================================ 5. accuracy vs answer budget (appendix)
def budget_curves(name):
    D = pickle.load(open(f'{CODE}/budget_curves.pkl', 'rb'))
    BUDS = [2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576, 30720]
    X = [B / 1024 for B in BUDS]
    models = [('Base', 'pretrained', '#8a8984', 1.0), ('ColdStart_sameprobT', 'SFT start (same-problem teacher)', C_BLUE, 1.2),
              ('OPD-SPT-142steps-s1', 'SFT start + OPD', C_THINK, 1.6), ('EOPD-212steps', 'non-thinking OPD', C_NOTHINK, 1.2)]
    panels = [('amc23', 'AMC23', '4B'), ('amc23', 'AMC23', '1.7B'), ('amc23', 'AMC23', '0.6B'), ('aime_2026', 'AIME 2026', '4B')]
    fig, axs = plt.subplots(2, 4, figsize=(TW, 3.3), sharey=True,
                            gridspec_kw={'hspace': 0.42, 'wspace': 0.12, 'left': 0.08, 'right': 0.99, 'top': 0.84, 'bottom': 0.12})
    for j, (b, bn, s) in enumerate(panels):
        for i, (lab, idx) in enumerate([('pass@1', 0), ('pass@120', 1)]):
            ax = axs[i, j]
            for m, _, c, lw in models:
                ax.plot(X, [D[(b, s, m, B)][idx] for B in BUDS], color=c, lw=lw, marker='o', ms=1.8)
            ax.axvline(16, color=MUT, lw=0.5, ls=(0, (2, 2)))
            ax.set_xlim(0, 32)
            ax.set_xticks([2, 8, 16, 24, 30])
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.grid(axis='y', color=GRID, lw=0.5)
            if i == 0:
                ax.set_title(f'{bn} · {s}', color=INK, pad=3)
            if j == 0:
                ax.set_ylabel(lab, color=INK)
            if i == 1:
                ax.set_xlabel('answer budget (k tokens)', fontsize=6.5, labelpad=1.5)
    fig.legend([Line2D([], [], color=c, lw=lw, marker='o', ms=2) for _, _, c, lw in models], [l for _, l, _, _ in models],
               loc='upper center', ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.53, 0.985))
    save(fig, name)


# ================================================================ 6. changing the start does not change the end point
def converge(name):
    """End points of the two routes side by side (bars, value on top), with their fine-tuned starts as hollow markers."""
    panels = [('amc23', 'AMC23', '4B'), ('amc23', 'AMC23', '1.7B'), ('amc23', 'AMC23', '0.6B'), ('aime_2026', 'AIME', '4B'),
              ('gsm8k200', 'GSM8K', '4B'), ('gsm8k200', 'GSM8K', '1.7B'), ('gsm8k200', 'GSM8K', '0.6B')]
    routes = [('ColdStart_sameprobT', 'OPD-SPT-142steps-s1', 'teacher’s own solutions (thinking route)', C_THINK),
              ('ColdStart', 'OPD-142steps-s2', 'DeepSeek-R1 solutions (control)', C_EXT)]
    fig, axs = plt.subplots(2, 1, figsize=(TW, 3.1), gridspec_kw={'hspace': 0.42, 'left': 0.08, 'right': 0.99,
                                                                   'top': 0.84, 'bottom': 0.08})
    bw = 0.36
    for ax, (k, lab) in zip(axs, [(1, 'pass@1 (%)'), (120, 'pass@120 (%)')]):
        for x, (b, bn, sz) in enumerate(panels):
            for r, (st, op, _, c) in enumerate(routes):
                xo = x + (r - 0.5) * (bw + 0.04)
                y0 = round(100 * pk(R[(b, f'Qwen3-{sz}-{st}')], k), 6)
                y1 = round(100 * pk(R[(b, f'Qwen3-{sz}-{op}')], k), 6)
                ax.bar(xo, y1, width=bw, color=c, lw=0)
                ax.text(xo, y1 + 1.5, f'{y1:.0f}', ha='center', va='bottom', fontsize=5.8, color=c, weight='bold')
        ax.set_xticks(range(len(panels)))
        ax.set_xticklabels([f'{bn}\n{sz}' for _, bn, sz in panels], fontsize=6.2)
        ax.tick_params(axis='x', length=0)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylabel(lab, color=INK, fontsize=6.8)
    fig.legend([Patch(color=c) for *_, c in routes], ['fine-tuned on ' + l for _, _, l, _ in routes],
               loc='upper center', ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.54, 1.0), columnspacing=1.8,
               handlelength=1.4, title='student after distillation', title_fontsize=6.5)
    save(fig, name)


def token_split(name):
    import re as _re
    from endpoints_final import dirs
    BASE = {'amc23': r'(__n48_t30720|-sh\d__amc23__n24_t30720)$', 'gsm8k200': r'(__n32_t8192)$'}
    models = [('OPD-SPT-142steps-s1', 1, 'thinking', C_THINK), ('EOPD-212steps', 0, 'non-thinking', C_NOTHINK)]
    V = {}
    for b in BASE:
        for s in ['4B', '1.7B', '0.6B']:
            for m, th, _, _ in models:
                tc = tw = nc = 0
                for d in dirs(f'Qwen3-{s}-{m}', b):
                    if not _re.search(BASE[b], d):
                        continue
                    for l in open(d + '/samples.jsonl'):
                        r = json.loads(l)
                        ok = r['finish_reason'] == 'stop' and r['score'] >= 1 and (not th or '</think>' in (r['response'] or ''))
                        if ok:
                            tc += r['new_tokens']; nc += 1
                        else:
                            tw += r['new_tokens']
                V[(b, s, m)] = (tc / nc / 1000, tw / nc / 1000)
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.25), gridspec_kw={'wspace': 0.32, 'left': 0.075, 'right': 0.97,
                                                                   'top': 0.80, 'bottom': 0.17})
    for ax, (b, bn) in zip(axs, [('amc23', 'AMC23'), ('gsm8k200', 'GSM8K')]):
        y = 0; yt = []; yl = []
        for s in ['4B', '1.7B', '0.6B']:
            for m, _, lab, c in models:
                corr, waste = V[(b, s, m)]
                ax.barh(-y, corr, height=0.72, color=c, lw=0)
                ax.barh(-y, waste, left=corr, height=0.72, color=c, alpha=0.28, lw=0)
                ax.text(corr + waste, -y, f'  {corr + waste:.1f}k' if corr + waste < 100 else f'  {corr + waste:.0f}k',
                        va='center', fontsize=6.2, color=INK)
                yt.append(-y); yl.append(f'{s} {"T" if lab == "thinking" else "N"}')
                y += 1
            y += 0.6
        ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.3)
        ax.tick_params(axis='y', length=0)
        ax.set_xscale('log')
        ax.set_xlim(0.2, 400 if b == 'amc23' else 30)
        ax.set_xlabel('tokens per correct answer (thousands, log scale)', fontsize=6.5)
        ax.grid(axis='x', color=GRID, lw=0.5)
        ax.set_title(bn, color=INK, loc='left', pad=3)
        for sp in ['left']:
            ax.spines[sp].set_visible(False)
    fig.legend([Patch(color=MUT), Patch(color=MUT, alpha=0.28), Patch(color=C_THINK), Patch(color=C_NOTHINK)],
               ['length of the correct answer', 'tokens spent on wrong or unfinished answers', 'T: thinking route',
                'N: non-thinking route'], loc='upper center', ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.52, 1.0))
    save(fig, name)
    return V


# ================================================================ 8. how answers end, by how often the start solved the problem
def stop_groups(name):
    """AMC23 at 30k: share of samples that stop correct / stop wrong / never stop, before and after distillation,
    for problems grouped by how often the fine-tuned start solved them."""
    from collections import defaultdict as dd
    routes = [('Thinking route', 'ColdStart_sameprobT', 'OPD-SPT-142steps-s1'), ('Control', 'ColdStart', 'OPD-142steps-s2')]
    sizes = ['4B', '1.7B', '0.6B']
    C_OK, C_WRONG, C_RUN = '#3a9a5b', '#c9c7c0', '#2a78d6'

    def mix(m, probs):
        seen = dd(int); c = w = u = 0
        for r in revdata.rows(m, 'amc23'):
            if r[0] not in probs or seen[r[0]] >= 120:
                continue
            seen[r[0]] += 1
            if not (r[2] == 1 and r[3] == 1):
                u += 1
            elif r[4] == 1:
                c += 1
            else:
                w += 1
        n = max(c + w + u, 1)
        return 100 * c / n, 100 * w / n, 100 * u / n

    fig, axs = plt.subplots(2, 3, figsize=(TW, 3.0), sharey=True,
                            gridspec_kw={'hspace': 0.55, 'wspace': 0.08, 'left': 0.08, 'right': 0.99, 'top': 0.86, 'bottom': 0.09})
    for i, (rn, st, af) in enumerate(routes):
        for j, s in enumerate(sizes):
            ax = axs[i, j]
            rate = {p: k / n for p, (n, k) in revdata.counts(f'Qwen3-{s}-{st}', 'amc23').items()}
            groups = [('never', {p for p in rate if rate[p] == 0}), ('<50%', {p for p in rate if 0 < rate[p] < 0.5}),
                      ('≥50%', {p for p in rate if rate[p] >= 0.5})]
            x = 0
            ticks, labels = [], []
            for g, P in groups:
                for stage, m in (('before', f'Qwen3-{s}-{st}'), ('after', f'Qwen3-{s}-{af}')):
                    if P:
                        c, w, u = mix(m, P)
                        ax.bar(x, c, color=C_OK, width=0.8)
                        ax.bar(x, w, bottom=c, color=C_WRONG, width=0.8)
                        ax.bar(x, u, bottom=c + w, color=C_RUN, width=0.8)
                    x += 1
                ticks.append(x - 1.5); labels.append(f'{g}\n({len(P)})')
                x += 0.6
            ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=5.8)
            ax.tick_params(axis='x', length=0, pad=1.5)
            ax.set_ylim(0, 100)
            ax.set_title(f'{rn} · {s}', color=INK, pad=3, fontsize=6.8)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel('% of answers', fontsize=6.5)
    fig.legend([Patch(color=C_OK), Patch(color=C_WRONG), Patch(color=C_RUN)],
               ['stops, correct', 'stops, wrong', 'never stops'], loc='upper center', ncol=3, frameon=False,
               fontsize=6.6, bbox_to_anchor=(0.54, 1.0))
    save(fig, name)


# ================================================================ 9. flow of problems: pretrained -> start -> after distillation
def stop_flow(name):
    """AMC23 at 30k, problems of all three sizes pooled: each problem is labelled by how most of its 120 answers end
    (correct if at least half are correct; otherwise never stops or wrong, whichever is more common) for the pretrained
    model, the fine-tuned start and the student after distillation, and drawn as flows between the three."""
    from collections import defaultdict as dd, Counter
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    CATS = ['correct', 'wrong', 'never stops']
    COL = {'correct': '#3a9a5b', 'wrong': '#a9a8a2', 'never stops': '#2a78d6'}

    def label(m):
        D = dd(lambda: [0, 0, 0]); seen = dd(int); th = revdata.thinking(m)
        for r in revdata.rows(m, 'amc23'):
            if seen[r[0]] >= 120:
                continue
            seen[r[0]] += 1
            stop = r[2] == 1 and (r[3] == 1 or not th)
            D[r[0]][0 if (stop and r[4] == 1) else (1 if stop else 2)] += 1
        return {p: ('correct' if c / (c + w + u) >= 0.5 else ('never stops' if u >= w else 'wrong'))
                for p, (c, w, u) in D.items()}

    routes = [('Thinking route (teacher’s own solutions)', 'ColdStart_sameprobT', 'OPD-SPT-142steps-s1'),
              ('Control (DeepSeek-R1 solutions)', 'ColdStart', 'OPD-142steps-s2')]
    stages = ['pretrained', 'fine-tuned', 'distilled']
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.45), gridspec_kw={'wspace': 0.16, 'left': 0.115, 'right': 0.885,
                                                                    'top': 0.84, 'bottom': 0.04})
    W, GAP = 0.07, 3.0
    X = [0, 0.5 - W / 2, 1 - W]
    for pi, (ax, (rn, st, af)) in enumerate(zip(axs, routes)):
        labs = []
        for m in ('Base', st, af):
            d = {}
            for sz in ['4B', '1.7B', '0.6B']:
                d.update({(sz, p): v for p, v in label(f'Qwen3-{sz}-{m}').items()})
            labs.append(d)
        probs = list(labs[0])
        top = 0
        nodes = []
        for k in range(3):
            y, N = 0.0, {}
            for c in CATS:
                n = sum(labs[k][p] == c for p in probs)
                N[c] = (y, y + n); y += n + GAP
            nodes.append(N); top = max(top, y)
        for k in range(2):
            T = Counter((labs[k][p], labs[k + 1][p]) for p in probs)
            offL = {c: nodes[k][c][0] for c in CATS}; offR = {c: nodes[k + 1][c][0] for c in CATS}
            xa, xb = X[k] + W, X[k + 1]
            xm = (xa + xb) / 2
            for c0 in CATS:
                for c1 in CATS:
                    v = T.get((c0, c1), 0)
                    if not v:
                        continue
                    y0a, y0b = offL[c0], offL[c0] + v; offL[c0] += v
                    y1a, y1b = offR[c1], offR[c1] + v; offR[c1] += v
                    verts = [(xa, y0a), (xm, y0a), (xm, y1a), (xb, y1a), (xb, y1b), (xm, y1b), (xm, y0b), (xa, y0b), (xa, y0a)]
                    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
                             Path.CURVE4, Path.CLOSEPOLY]
                    into_run = c1 == 'never stops' and c0 != 'never stops' and k == 1
                    ax.add_patch(PathPatch(Path(verts, codes), fc=COL['never stops'] if into_run else COL[c0], ec='none',
                                           alpha=0.6 if into_run else 0.25))
        for k, N in enumerate(nodes):
            for c, (ya, yb) in N.items():
                n = int(yb - ya)
                if n <= 0:
                    continue
                ax.add_patch(plt.Rectangle((X[k], ya), W, yb - ya, color=COL[c], lw=0))
                if n >= 6:
                    ax.text(X[k] + W / 2, (ya + yb) / 2, f'{n}', color='white', fontsize=5.8, ha='center', va='center',
                            weight='bold')
                else:
                    ax.text(X[k] + W + 0.015, (ya + yb) / 2, f'{n}', color=COL[c], fontsize=5.6, ha='left', va='center',
                            weight='bold')
                if k == 0 and pi == 0:
                    ax.text(-0.04, (ya + yb) / 2, c, ha='right', va='center', fontsize=6.3, color=COL[c])
                if k == 2 and pi == len(routes) - 1:
                    ax.text(1.06, (ya + yb) / 2, c, ha='left', va='center', fontsize=6.3, color=COL[c])
            ax.text(X[k] + W / 2, -4, stages[k], ha='center', fontsize=6.0, color=MUT)
        ax.set_xlim(0, 1); ax.set_ylim(top, -1)
        ax.axis('off')
        ax.set_title(rn, color=INK, fontsize=7, pad=12)
    save(fig, name)


if __name__ == '__main__':
    heatmap('thinking', 'fig_main_heatmap')
    heatmap('external', 'app_heatmap_external')
    heatmap_teacher4b('app_heatmap_teacher4b')
    load_bbh()
    teacher_share('fig_main_teacher_share')
    for r in ROUTES:
        passk_curves(r, f'app_passk_{r}')
    aime_passk('app_aime_passk')
    converge('fig_main_converge')
    stop_groups('fig_stop_groups')
    stop_flow('fig_stop_flow')
