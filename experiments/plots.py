"""Figures of Section 6 and Appendix B, from the outputs of the other scripts.

    # accuracy against V_n, free-running (Section 6), teacher-forced and MLP-256 (Appendix B)
    python plots.py --grid ../results/grid --free --window-ok-only --no-bands --short-title \\
        --controllers affine mlp mlp64x5 --out ../results/figures/free
    python plots.py --grid ../results/grid --window-ok-only --no-bands --short-title \\
        --controllers affine mlp mlp64x5 --out ../results/figures/teacher_forced
    python plots.py --grid ../results/grid --free --window-ok-only --no-bands --short-title \\
        --controllers mlp256 --out ../results/figures/mlp256
    # retrieval probability p and p sqrt(V_n) against V_n (Appendix B)
    python plots.py --retrieval ../results/grid/retrieval_free_window_ok.csv --free \\
        --controllers affine mlp mlp64x5 --out ../results/figures/free
    # the stack illustration (Section 6): Dyck-2, affine, seed 4 at 1e-1, input 24 of length 87
    python plots.py --stack ../results/grid/dyck2/affine/seed4/loss_1e-01 --stack-L 87 --stack-sample 24 \\
        --out ../results/figures/stack

Accuracy grid (fig9_grid*): rows are validation-loss levels, columns controllers,
one curve per task. For every run that reached the level, the output tokens of
its checkpoint (all recorded lengths pooled; with --window-ok-only, the tokens
that pass the filter) are binned by V_n, and the fraction correct is taken in
each bin with at least 10 tokens. The curve is the mean of these per-run
fractions over the runs that have the bin, drawn where at least min(--min-runs, k)
runs have it, k being the number of runs with any binned tokens (default
--min-runs 2: a bin that only one run fills is not drawn when two or more runs
have data). The retrieval grids (fig11, fig12) are binned the same way. Each
figure is written as .pdf and .png, with a summary_*.txt of the numbers behind it.
"""
import argparse
import csv
import glob
import json
import os
import re
import warnings
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D


sns.set_style('whitegrid')
plt.rcParams.update({'savefig.bbox': 'tight', 'savefig.dpi': 200})
TITLE, SUPTITLE, LABEL = 13, 16, 12
TASK_NAME = {'reversal': 'Reversal', 'dyck2': 'Dyck-2', 'stack_manipulation': 'Stack Manipulation'}
CTRL_NAME = {'affine': 'Affine', 'mlp': 'MLP'}

# The bound of the constant-error model, written in terms of the cumulative variance:
# eta / sqrt(n eps (1 - eps)) with V_2n = 8 n eps (1 - eps) is 2 sqrt(2) eta / sqrt(V_2n),
# where eta = max_x sqrt(x) e^{-x} I_0(x) ~ 0.4688.
_x = np.linspace(1e-6, 5, 500_001)
ETA = float(np.max(np.sqrt(_x) * np.exp(-_x) * np.i0(_x)))
C_BOUND = 2 * np.sqrt(2) * ETA   # ~1.326


def bound(C, V):
    """min(1, C / sqrt(V))."""
    V = np.asarray(V, dtype=float)
    return np.minimum(1.0, C / np.sqrt(np.maximum(V, 1e-12)))



# ---------------------------------------------------------------- grid (train_checkpoints.py)

GRID_TASKS = ('reversal', 'dyck2', 'stack_manipulation')
TASK_COLOUR = {'reversal': 'C0', 'dyck2': 'C1', 'stack_manipulation': 'C2'}
GRID_EDGES = np.concatenate([np.arange(0, 8.01, 0.5), [9.0, 10.0, 12.0]])


def level_name(level):
    return f'loss_{level:.0e}'      # as train_checkpoints.py: 1e-2 -> loss_1e-02


def level_tex(level):
    mant, exp = f'{level:.0e}'.split('e')
    return rf'$10^{{{int(exp)}}}$' if mant == '1' else rf'${mant} \times 10^{{{int(exp)}}}$'


def controller_title(label):
    m = re.fullmatch(r'(affine|mlp)(\d*)(?:x(\d+))?', label)
    if not m:
        return label
    if m.group(3):                                   # deep MLP, e.g. mlp64x5
        return f'{CTRL_NAME[m.group(1)]} ({m.group(3)} Layers of {m.group(2)} Units)'
    return CTRL_NAME[m.group(1)] + (f' ({m.group(2)} Hidden Units)' if m.group(2) else '')


def grid_controllers(root):
    labels = {os.path.basename(d) for d in glob.glob(os.path.join(root, '*', '*')) if os.path.isdir(d)}
    key = lambda s: (0 if s == 'affine' else 1, int(re.sub(r'\D', '', s) or 0), s)
    return sorted((s for s in labels if s != 'figures'), key=key)


def binned_accuracy(V, c, edges, min_count):
    """Fraction correct per bin of V; NaN for bins with fewer than min_count tokens."""
    idx = np.digitize(V, edges) - 1
    acc = np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= min_count:
            acc[b] = c[m].mean()
    return acc


def checkpoint_tokens(path, window_ok_only):
    V, c, ok = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            V.append(float(row['V']))
            c.append(int(row['correct']))
            ok.append(int(row['window_ok']))
    V, c, ok = np.array(V), np.array(c, float), np.array(ok, bool)
    return (V[ok], c[ok], ok) if window_ok_only else (V, c, ok)


def fig_grid(root, out, summary, levels, controllers, tasks=GRID_TASKS, min_count=10, min_seeds=2,
             window_ok_only=False, bands=True, short_title=False, free=False):
    """Rows: validation loss levels; columns: controllers; one curve per task.

    For every seed that reached the level, the tokens of its checkpoint (all
    recorded lengths pooled) are binned by V_n and the fraction correct is
    taken in each bin with at least min_count tokens. The curve is the mean of
    these per-seed fractions over the seeds that have the bin, drawn where at
    least min(min_seeds, k) of the k seeds have it; the band is their range.
    free: use the free-running recordings (tokens_free.csv of record_free_running.py).
    """
    tokens_file = 'tokens_free.csv' if free else 'tokens.csv'
    mid = (GRID_EDGES[:-1] + GRID_EDGES[1:]) / 2
    present = set()   # tasks with at least one finished run, for the legend
    fig, axes = plt.subplots(len(levels), len(controllers), figsize=(5.3 * len(controllers), 4.3 * len(levels) + 0.5),
                             sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    for i, level in enumerate(levels):
        name = level_name(level)
        for j, ctrl in enumerate(controllers):
            ax = axes[i, j]
            for task in tasks:
                seed_dirs = sorted((d for d in glob.glob(os.path.join(root, task, ctrl, 'seed*'))
                                    if os.path.exists(os.path.join(d, 'levels.json'))),
                                   key=lambda d: int(re.sub(r'\D', '', os.path.basename(d))))
                if not seed_dirs:
                    continue
                curves, seeds, notes, pending = [], [], [], 0
                for sd in seed_dirs:
                    with open(os.path.join(sd, 'levels.json')) as f:
                        if json.load(f).get(name) is None:
                            continue
                    path = os.path.join(sd, name, tokens_file)
                    if not os.path.exists(path):
                        pending += 1
                        continue
                    V, c, ok = checkpoint_tokens(path, window_ok_only)
                    curves.append(binned_accuracy(V, c, GRID_EDGES, min_count))
                    seeds.append(os.path.basename(sd))
                    wrong = V[c == 0]
                    notes.append(f'{os.path.basename(sd)}: {len(V)} tokens, max V {V.max() if len(V) else np.nan:.1f}, '
                                 f'window ok {ok.mean():.3f}, smallest V of a wrong token '
                                 f'{wrong.min() if len(wrong) else np.nan:.2f}')
                k, N, colour = len(curves), len(seed_dirs), TASK_COLOUR[task]
                present.add(task)
                summary.append(f'{name}, {ctrl}, {task}: {k}/{N} seeds reached and recorded'
                               + (f', {pending} reached but not recorded yet' if pending else ''))
                summary += ['    ' + n for n in notes]
                if k == 0:
                    continue
                A = np.array(curves)
                have = np.sum(~np.isnan(A), axis=0)
                k_data = int(np.any(~np.isnan(A), axis=1).sum())   # seeds with any binned tokens (after --window-ok-only)
                if k_data == 0:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)   # bins that no seed has
                    mean = np.where(have >= min(min_seeds, k_data), np.nanmean(A, axis=0), np.nan)
                    lo = np.where(have >= 2, np.nanmin(A, axis=0), np.nan)
                    hi = np.where(have >= 2, np.nanmax(A, axis=0), np.nan)
                if bands:
                    ax.fill_between(mid, lo, hi, color=colour, alpha=0.2, lw=0, zorder=1)
                ax.plot(mid, mean, '-o', color=colour, ms=4, lw=2, zorder=3)
                below = np.flatnonzero(mean < 0.9)
                summary.append('    mean curve first below 0.9 in the bin '
                               + (f'[{GRID_EDGES[below[0]]:.1f}, {GRID_EDGES[below[0] + 1]:.1f})' if len(below)
                                  else 'none'))
            ax.axhline(0.5, color='gray', ls=':', lw=1.5, zorder=1)
            if j == 0:
                ax.text(0.15, 0.52, 'Random Guessing', color='0.35', fontsize=9, ha='left')
            if i == 0:
                ax.set_title(f'{controller_title(ctrl)} Controller', fontsize=TITLE)
            if j == 0:
                ax.set_ylabel(f'Validation loss {level_tex(level)}\nFraction of correct predictions', fontsize=LABEL)
            if i == len(levels) - 1:
                ax.set_xlabel('Cumulative variance $V_n$', fontsize=LABEL)
    axes[0, 0].set_xlim(0, 12)
    axes[0, 0].set_ylim(-0.03, 1.05)
    handles = [Line2D([], [], color=TASK_COLOUR[t], marker='o', ms=5, lw=2, label=TASK_NAME[t])
               for t in tasks if t in present]
    if handles:   # one legend for the whole grid, below the bottom-middle panel
        axes[-1, len(controllers) // 2].legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.2),
                                               ncol=len(handles), fontsize=LABEL, frameon=False)
    which = ' (Tokens Whose Window Matches the Model)' if window_ok_only and not short_title else ''
    which += ' (Free-Running Decoding)' if free else ''
    fig.suptitle(f'Accuracy against Cumulative Variance at Fixed Validation Loss{which}', fontsize=SUPTITLE)
    save(fig, out, 'fig9_grid' + ('_free' if free else '') + ('_window_ok' if window_ok_only else '')
         + ('' if bands else '_no_bands') + ('_short_title' if short_title else ''))


def fig_retrieval_grid(csv_path, out, summary, levels, controllers, tasks=GRID_TASKS, scaled=False,
                       min_count=10, min_seeds=2, free=False):
    """As the accuracy grid, with the exact retrieval probability p (scaled=False) or p sqrt(V_n)
    (scaled=True) of the window-matched tokens in place of the fraction of correct
    predictions, and the bound min(1, 2 sqrt(2) eta / sqrt(V_n)), resp. its constant."""
    cols = defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            for k in ('task', 'ctrl', 'seed', 'level'):
                cols[k].append(row[k])
            cols['V'].append(float(row['V']))
            cols['p'].append(float(row['p']))
    D = {k: np.array(v) for k, v in cols.items()}
    y_all = D['p'] * np.sqrt(D['V']) if scaled else D['p']
    mid = (GRID_EDGES[:-1] + GRID_EDGES[1:]) / 2
    Vg = np.linspace(1e-3, 12, 600)
    fig, axes = plt.subplots(len(levels), len(controllers), figsize=(5.3 * len(controllers), 4.3 * len(levels) + 0.5),
                             sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    present = set()
    for i, level in enumerate(levels):
        name = level_name(level)
        for j, ctrl in enumerate(controllers):
            ax = axes[i, j]
            for task in tasks:
                sel = (D['task'] == task) & (D['ctrl'] == ctrl) & (D['level'] == name)
                seeds = sorted(set(D['seed'][sel]))
                curves = [binned_accuracy(D['V'][sel & (D['seed'] == s)], y_all[sel & (D['seed'] == s)], GRID_EDGES, min_count)
                          for s in seeds]
                if not curves:
                    continue
                present.add(task)
                A = np.array(curves)
                have = np.sum(~np.isnan(A), axis=0)
                k_data = int(np.any(~np.isnan(A), axis=1).sum())
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    mean = np.where(have >= min(min_seeds, max(k_data, 1)), np.nanmean(A, axis=0), np.nan)
                ax.plot(mid, mean, '-o', color=TASK_COLOUR[task], ms=4, lw=2, zorder=3)
                above = int(np.sum(sel & (D['p'] > bound(C_BOUND, D['V']) + 1e-12)))
                summary.append(f'{name}, {ctrl}, {task}: {len(seeds)} seeds, {int(sel.sum())} tokens; '
                               f'largest binned mean of {"p sqrt(V)" if scaled else "p"} {np.nanmax(mean):.3f}; '
                               f'largest p sqrt(V) of a token {np.max(D["p"][sel] * np.sqrt(D["V"][sel])):.3f}; '
                               f'tokens above the bound {above}')
            if scaled:
                ax.axhline(C_BOUND, color='b', ls=':', lw=2, zorder=2)
            else:
                ax.plot(Vg, bound(C_BOUND, Vg), 'b:', lw=2, zorder=2)
            if i == 0:
                ax.set_title(f'{controller_title(ctrl)} Controller', fontsize=TITLE)
            if j == 0:
                ylab = r'$p\,\sqrt{V_n}$' if scaled else 'Retrieval probability $p$'
                ax.set_ylabel(f'Validation loss {level_tex(level)}\n{ylab}', fontsize=LABEL)
            if i == len(levels) - 1:
                ax.set_xlabel('Cumulative variance $V_n$', fontsize=LABEL)
    axes[0, 0].set_xlim(0, 12)
    axes[0, 0].set_ylim(-0.03, 1.45 if scaled else 1.05)
    handles = [Line2D([], [], color=TASK_COLOUR[t], marker='o', ms=5, lw=2, label=TASK_NAME[t]) for t in tasks if t in present]
    handles.append(Line2D([], [], color='b', ls=':', lw=2,
                          label=(rf'Bound constant $2\sqrt{{2}}\,\eta \approx {C_BOUND:.2f}$' if scaled
                                 else r'Bound $\min(1, 2\sqrt{2}\,\eta/\sqrt{V_n})$')))
    axes[-1, len(controllers) // 2].legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.2),
                                           ncol=len(handles), fontsize=LABEL, frameon=False)
    what = r'Retrieval Probability Times $\sqrt{V_n}$' if scaled else 'Retrieval Probability'
    fig.suptitle(f'{what} against Cumulative Variance at Fixed Validation Loss'
                 + (' (Free-Running Decoding)' if free else ''), fontsize=SUPTITLE)
    save(fig, out, ('fig12_retrieval_scaled_grid' if scaled else 'fig11_retrieval_grid') + ('_free' if free else ''))


# ---------------------------------------------------------------- stack illustration (one checkpoint)

TOKEN_TEXT = {'reversal': {1: '0', 2: '1', 3: '=', 4: 'EOS'},
              'dyck2': {1: '(', 2: ')', 3: '[', 4: ']', 5: '=', 6: 'EOS'},
              'stack_manipulation': {1: '0', 2: '1', 3: 'POP', 4: 'P0', 5: 'P1', 6: '=', 7: 'EOS'}}
ACTION_COLOURS = {'PUSH': 'blue', 'POP': 'green', 'NO-OP': 'red'}


def soft_stack_history(actions, depth):
    """The differentiable stack before each step, rebuilt from the recorded action
    distributions (NOOP, PUSH_0, PUSH_1, POP) exactly as stack_utils.soft_update_stack
    does it. Returns (T + 1, depth, 3); row 0 is the top, symbol 0 the empty symbol."""
    T = len(actions)
    S = np.zeros((T + 1, depth, 3))
    S[0, :, 0] = 1.0
    for t in range(T):
        noop, p0, p1, pop = actions[t]
        push = p0 + p1
        down = np.roll(S[t], 1, axis=0)
        down[0] = [0.0, p0 / push, p1 / push] if push > 0 else 0.0
        up = np.roll(S[t], -1, axis=0)
        up[-1] = [1.0, 0.0, 0.0]
        S[t + 1] = noop * S[t] + push * down + pop * up
    return S


def fig_stack(ck, out, summary, L=None, sample=0):
    """Validation loss of one run (left), and for one recorded input at one of its
    checkpoints the action probabilities (top right) and the probability that each depth
    of the differentiable stack is occupied (bottom right)."""
    with open(os.path.join(ck, 'config.json')) as f:
        cfg = json.load(f)
    seed_dir = os.path.dirname(ck)
    log = np.load(os.path.join(seed_dir, 'train_log.npz'))
    with open(os.path.join(seed_dir, 'levels.json')) as f:
        levels = json.load(f)
    recs = {int(re.search(r'records_L(\d+)', p).group(1)): p for p in glob.glob(os.path.join(ck, 'records_L*.npz'))}
    L = L or min(recs)
    d = np.load(recs[L])
    T = int(d['lengths'][sample])
    A = d['actions'][sample, :T].astype(np.float64)
    tokens = d['inputs'][sample, :T]
    delim = int(d['delimiter'][sample])
    S = soft_stack_history(A, T + 2)
    check = float(np.abs(S[:T, 0] - d['tops'][sample, :T]).max())   # against the stack top recorded during the run
    task, label, level = cfg['task'], cfg.get('label', cfg['controller']), cfg['level']

    fig = plt.figure(figsize=(17, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 3.2], height_ratios=[1, 2])
    ax_loss = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_map = fig.add_subplot(gs[1, 1], sharex=ax_bar)

    vs, vl = log['val_step'], log['val_loss']
    ax_loss.semilogy(vs, vl, color='0.35', lw=1.5)
    for name, step in levels.items():
        if step is None:
            continue
        y = float(vl[np.searchsorted(vs, step)])
        shown = abs(float(name[len('loss_'):]) - level) < 1e-12
        ax_loss.plot(step, y, 'o', ms=11 if shown else 6, color='C3' if shown else 'C0', zorder=3,
                     mfc='C3' if shown else 'white', mew=1.5)
    ax_loss.plot([], [], 'o', ms=6, color='C0', mfc='white', mew=1.5, label='Saved checkpoints')
    ax_loss.plot([], [], 'o', ms=11, color='C3', label='Checkpoint shown')
    ax_loss.set_title('Validation Loss', fontsize=TITLE)
    ax_loss.set_xlabel('Training step', fontsize=LABEL)
    ax_loss.set_ylabel('Cross-entropy (log scale)', fontsize=LABEL)
    ax_loss.legend(loc='upper right')

    x = np.arange(T)
    parts = {'PUSH': A[:, 1] + A[:, 2], 'POP': A[:, 3], 'NO-OP': A[:, 0]}
    bottom = np.zeros(T)
    for name, v in parts.items():
        ax_bar.bar(x, v, 0.8, bottom=bottom, color=ACTION_COLOURS[name], label=name)
        bottom += v
    ax_bar.set_ylim(0, 1)
    ax_bar.set_title('Probability of Each Stack Action', fontsize=TITLE)
    ax_bar.legend(loc='upper right', ncol=3, framealpha=0.9)
    ax_bar.grid(False)

    occ = 1.0 - S[:T, :, 0]                       # P(depth k occupied) before each step, k = 1, 2, ...
    K = int(min(occ.shape[1], np.max(np.nonzero(occ > 0.02)[1], initial=4) + 4))
    im = ax_map.imshow(occ[:, :K].T, origin='lower', aspect='auto', cmap='viridis', vmin=0, vmax=1,
                       interpolation='nearest', extent=(-0.5, T - 0.5, 0.5, K + 0.5))
    ax_map.set_title('Differentiable Stack: Probability That Each Depth Is Occupied', fontsize=TITLE)
    ax_map.set_ylabel('Depth', fontsize=LABEL)
    ax_map.set_xticks(x)
    ax_map.set_xticklabels([TOKEN_TEXT[task].get(int(t), '?') for t in tokens], fontsize=7 if T <= 120 else 5)
    ax_map.set_xlim(-0.5, T - 0.5)
    ax_map.grid(False)
    for ax in (ax_bar, ax_map):
        ax.axvline(delim - 0.5, color='white' if ax is ax_map else '0.4', ls='--', lw=1.2)
    fig.colorbar(im, ax=ax_map, fraction=0.025, pad=0.01)
    plt.setp(ax_bar.get_xticklabels(), visible=False)
    seed = re.sub(r'\D', '', os.path.basename(seed_dir))
    fig.suptitle(f'{TASK_NAME[task]}, {controller_title(label)} Controller at Validation Loss {level_tex(level)}',
                 fontsize=SUPTITLE)
    name = f'fig10_stack_{task}_{label}_seed{seed}_{level_name(level)}_L{L}_input{sample}'
    summary.append(f'{name}: T = {T} steps, delimiter at step {delim}; largest |rebuilt top - recorded top| {check:.1e}; '
                   f'mean probability of the wrong direction {np.mean(1 - np.maximum.reduce([parts["PUSH"], parts["POP"], parts["NO-OP"]])):.4f}')
    save(fig, out, name)


def save(fig, out, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'))
    plt.close(fig)
    print(f'wrote {name}')


def main():
    ap = argparse.ArgumentParser(description='Figures of Section 6 and Appendix B (see the module docstring).')
    ap.add_argument('--grid', default=None, help='folder written by train_checkpoints.py: draw the accuracy grid')
    ap.add_argument('--retrieval', default=None,
                    help='CSV of exact retrieval probabilities (retrieval_checkpoints.py): draw the retrieval grids')
    ap.add_argument('--stack', default=None,
                    help='a checkpoint folder (e.g. ../results/grid/dyck2/affine/seed4/loss_1e-01): '
                         'draw the stack illustration')
    ap.add_argument('--out', default=None, help='output folder')
    ap.add_argument('--levels', type=float, nargs='+', default=[1e-1, 1e-2, 1e-3], help='rows of the grids')
    ap.add_argument('--controllers', nargs='+', default=None,
                    help='columns of the grids (default: every controller folder found; '
                         'for --retrieval: affine mlp mlp64x5)')
    ap.add_argument('--min-runs', type=int, default=2,
                    help='grids: draw a bin only if at least min(this, k) runs have it (see the docstring)')
    ap.add_argument('--free', action='store_true',
                    help='grids from the free-running recordings (tokens_free.csv, retrieval_free_window_ok.csv)')
    ap.add_argument('--window-ok-only', action='store_true', help='accuracy grid: only tokens that pass the filter')
    ap.add_argument('--no-bands', action='store_true', help='accuracy grid: mean curves only, without the range over runs')
    ap.add_argument('--short-title', action='store_true',
                    help='accuracy grid: title without the note on the filter (saved as ..._short_title)')
    ap.add_argument('--stack-L', type=int, default=None, help='stack illustration: recorded length (default: the shortest)')
    ap.add_argument('--stack-sample', type=int, default=0, help='stack illustration: which recorded input')
    args = ap.parse_args()
    levels = sorted(args.levels, reverse=True)
    if args.retrieval:
        out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.retrieval)), 'figures')
        os.makedirs(out, exist_ok=True)
        summary = []
        ctrls = args.controllers or ['affine', 'mlp', 'mlp64x5']
        for scaled in (False, True):
            fig_retrieval_grid(args.retrieval, out, summary, levels, ctrls, scaled=scaled,
                               min_seeds=args.min_runs, free=args.free)
            summary.append('')
        with open(os.path.join(out, 'summary_retrieval' + ('_free' if args.free else '') + '.txt'), 'w') as f:
            f.write('\n'.join(summary) + '\n')
        print('\n'.join(summary))
    if args.stack:
        out = args.out or os.path.join(args.stack, '..', '..', '..', '..', 'figures')
        os.makedirs(out, exist_ok=True)
        summary = []
        fig_stack(args.stack, out, summary, args.stack_L, args.stack_sample)
        print('\n'.join(summary))
    if args.grid:
        out = args.out or os.path.join(args.grid, 'figures')
        os.makedirs(out, exist_ok=True)
        summary = []
        fig_grid(args.grid, out, summary, levels, args.controllers or grid_controllers(args.grid),
                 min_seeds=args.min_runs, window_ok_only=args.window_ok_only,
                 bands=not args.no_bands, short_title=args.short_title, free=args.free)
        name = 'summary_grid' + ('_free' if args.free else '') + ('_window_ok' if args.window_ok_only else '') + '.txt'
        with open(os.path.join(out, name), 'w') as f:
            f.write('\n'.join(summary) + '\n')
        print(f'wrote {name} to {out}')
    if not (args.grid or args.retrieval or args.stack):
        ap.error('give --grid, --retrieval or --stack')


if __name__ == '__main__':
    main()
