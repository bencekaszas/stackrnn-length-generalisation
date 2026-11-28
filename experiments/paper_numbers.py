"""The numbers quoted in Section 6 and Appendix B, computed from the outputs of the
pipeline (train_checkpoints.py, record_checkpoints.py, record_free_running.py,
retrieval_checkpoints.py --free). Pure NumPy.

    python paper_numbers.py                       # results under ../results/grid
    python paper_numbers.py --root PATH

Unless stated otherwise, "tokens" are the output tokens of the checkpoints at
validation loss 1e-1, 1e-2 and 1e-3 under free-running decoding (tokens_free.csv),
pooled over runs, levels and lengths, and "filtered" means window_ok = 1.
"""
import argparse
import csv
import glob
import json
import os
import warnings
from collections import defaultdict

import numpy as np

from tasks import TASKS

TASK_ORDER = ['reversal', 'dyck2', 'stack_manipulation']
CTRLS = ['affine', 'mlp', 'mlp64x5', 'mlp256']
CTRL_NAME = {'affine': 'affine', 'mlp': 'MLP', 'mlp64x5': 'deep MLP', 'mlp256': 'MLP (d = 256)'}
LEVELS = ['loss_1e-01', 'loss_1e-02', 'loss_1e-03']
EDGES = np.concatenate([np.arange(0, 8.01, 0.5), [9.0, 10.0, 12.0]])    # the bins of the figures
INT_FIELDS = ('L', 'sample', 't_i', 'n', 'correct', 'window_ok', 'after_error')
_x = np.linspace(1e-6, 5, 500_001)
ETA = float(np.max(np.sqrt(_x) * np.exp(-_x) * np.i0(_x)))           # ~0.4688


def header(text):
    print('\n' + text + '\n' + '-' * len(text))


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.array([int(r[k]) if k in INT_FIELDS else float(r[k]) for r in rows]) for k in rows[0]}


def seed_dirs(root, task, ctrl):
    dirs = glob.glob(os.path.join(root, task, ctrl, 'seed*'))
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, 'levels.json'))]
    return sorted(dirs, key=lambda d: int(os.path.basename(d)[4:]))


def levels_of(sd):
    with open(os.path.join(sd, 'levels.json')) as f:
        return json.load(f)


def checkpoints(root, task, ctrl):
    """(seed folder, level, checkpoint folder) for every recorded checkpoint at the three levels."""
    for sd in seed_dirs(root, task, ctrl):
        lv = levels_of(sd)
        for level in LEVELS:
            ck = os.path.join(sd, level)
            if lv.get(level) is not None and os.path.exists(os.path.join(ck, 'tokens_free.csv')):
                yield sd, level, ck


def binned(V, c, min_count=10):
    idx = np.digitize(V, EDGES) - 1
    out = np.full(len(EDGES) - 1, np.nan)
    for b in range(len(EDGES) - 1):
        m = idx == b
        if m.sum() >= min_count:
            out[b] = c[m].mean()
    return out


def panel_curve(curves, min_runs=2):
    """Mean over runs, drawn where at least min(min_runs, k) runs have the bin (as plots.py)."""
    if not curves:
        return None
    A = np.array(curves)
    have = np.sum(~np.isnan(A), axis=0)
    k = int(np.any(~np.isnan(A), axis=1).sum())
    if k == 0:
        return None
    mean = np.nanmean(A, axis=0)
    return np.where(have >= min(min_runs, k), mean, np.nan)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(here, '..', 'results', 'grid'))
    ap.add_argument('--retrieval', default=None, help='default: <root>/retrieval_free_window_ok.csv')
    args = ap.parse_args()
    root = args.root
    warnings.simplefilter('ignore', RuntimeWarning)     # nanmean of empty bins

    # ------------------------------------------------------------------ runs and parameters
    header('Number of parameters (Table: parameters)')
    for task in TASK_ORDER:
        counts = []
        for ctrl in CTRLS:
            sds = seed_dirs(root, task, ctrl)
            if sds:
                with open(os.path.join(sds[0], 'config.json')) as f:
                    counts.append(f'{CTRL_NAME[ctrl]} {json.load(f)["n_params"]:,}')
        print(f'{task:20s} ' + ', '.join(counts))

    header('Runs reaching 1e-1 / 1e-2 / 1e-3, and (in brackets) runs with more than half of their tokens filtered')
    tokens = {}        # (task, ctrl, seed, level) -> free-running tokens
    for task in TASK_ORDER:
        line = []
        for ctrl in CTRLS:
            sds = seed_dirs(root, task, ctrl)
            reach, good = [], []
            for level in LEVELS:
                r = g = 0
                for sd in sds:
                    if levels_of(sd).get(level) is None:
                        continue
                    r += 1
                    path = os.path.join(sd, level, 'tokens_free.csv')
                    if os.path.exists(path):
                        tok = read_csv(path)
                        tokens[(task, ctrl, os.path.basename(sd), level)] = tok
                        g += int(len(tok) > 0 and tok['window_ok'].mean() > 0.5)
                reach.append(r)
                good.append(g)
            line.append(f'{CTRL_NAME[ctrl]} {"/".join(map(str, reach))} ({"/".join(map(str, good))}) of {len(sds)}')
        print(f'{task:20s} ' + '; '.join(line))

    header('Filter: share of tokens that pass it, pooled')
    for ctrl in CTRLS:
        ok = np.concatenate([t['window_ok'] for (_, c, _, _), t in tokens.items() if c == ctrl and len(t)])
        print(f'{CTRL_NAME[ctrl]:14s} {100 * ok.mean():.1f}% of {len(ok):,} tokens')
    worst = max((t['window_ok'].mean(), seed, lvl) for (task, c, seed, lvl), t in tokens.items()
                if c == 'mlp256' and task == 'dyck2' and len(t))
    print(f'MLP (d = 256) on Dyck-2: largest share of any checkpoint {100 * worst[0]:.1f}% ({worst[1]}, {worst[2]})')
    removed = defaultdict(int)
    for (task, c, seed, lvl), t in tokens.items():
        if c == 'affine' and len(t):
            removed[(task, seed)] += int((t['window_ok'] == 0).sum())
    tot = sum(removed.values())
    top = max(removed.items(), key=lambda kv: kv[1])
    print(f'affine: {tot:,} tokens removed, {100 * top[1] / tot:.0f}% of them from {top[0][0]} {top[0][1]}')

    header('Evaluation lengths (lengths.json)')
    for group, ctrls in (('affine, MLP, deep MLP', ['affine', 'mlp', 'mlp64x5']), ('MLP (d = 256)', ['mlp256'])):
        for task in TASK_ORDER:
            Ls, inputs = [], []
            for ctrl in ctrls:
                for _, _, ck in checkpoints(root, task, ctrl):
                    with open(os.path.join(ck, 'lengths.json')) as f:
                        info = json.load(f)['lengths']
                    Ls += [x['L'] for x in info]
                    inputs += [x['inputs'] for x in info]
            if Ls:
                print(f'{group:22s} {task:20s} lengths {min(Ls)} to {max(Ls):,}; inputs per length {min(inputs)} to {max(inputs)}')

    # ------------------------------------------------------------------ Section 6
    header('Affine: smallest V_n of a wrong filtered prediction, per checkpoint (lowest three)')
    mins = []
    for (task, c, seed, lvl), t in tokens.items():
        if c == 'affine' and len(t):
            w = (t['window_ok'] == 1) & (t['correct'] == 0)
            if w.any():
                mins.append((t['V'][w].min(), task, seed, lvl))
    for v, task, seed, lvl in sorted(mins)[:3]:
        print(f'  {v:.3f}  {task} {seed} {lvl}')

    header('Dyck-2, affine: growth rate c of the largest V_n per input token (median over runs, lengths.json)')
    for level in LEVELS:
        cs = []
        for sd in seed_dirs(root, 'dyck2', 'affine'):
            p = os.path.join(sd, level, 'lengths.json')
            if os.path.exists(p):
                with open(p) as f:
                    cs.append(json.load(f)['c'])
        print(f'  {level}: {np.median(cs):.4f} (estimated on the probe inputs)')

    header('Accuracy curves (free-running, filtered tokens): first bin below 0.9')
    curves = {}
    for teacher_forced in (False, True):
        for ctrl in CTRLS:
            for task in TASK_ORDER:
                for level in LEVELS:
                    runs = []
                    for sd in seed_dirs(root, task, ctrl):
                        if levels_of(sd).get(level) is None:
                            continue
                        path = os.path.join(sd, level, 'tokens.csv' if teacher_forced else 'tokens_free.csv')
                        if not os.path.exists(path):
                            continue
                        t = read_csv(path) if teacher_forced else tokens[(task, ctrl, os.path.basename(sd), level)]
                        ok = t['window_ok'] == 1 if len(t) else np.zeros(0, bool)
                        runs.append(binned(t['V'][ok], t['correct'][ok].astype(float)) if len(t) else
                                    np.full(len(EDGES) - 1, np.nan))
                    curves[(teacher_forced, ctrl, task, level)] = panel_curve(runs)
    for ctrl in ['affine', 'mlp', 'mlp64x5']:
        firsts = []
        for task in TASK_ORDER:
            for level in LEVELS:
                m = curves[(False, ctrl, task, level)]
                if m is not None and np.any(m < 0.9):
                    b = int(np.flatnonzero(m < 0.9)[0])
                    firsts.append(EDGES[b])
        print(f'  {CTRL_NAME[ctrl]:9s}: first bin below 0.9 starts between V_n = {min(firsts):.1f} and {max(firsts):.1f}')
    aff = [curves[(False, 'affine', t, l)] for t in TASK_ORDER for l in LEVELS]
    aff = [m for m in aff if m is not None]
    b9, b10 = np.searchsorted(EDGES, 9.0), np.searchsorted(EDGES, 10.0)
    print(f'  affine: bin [9, 10) between {np.nanmin([m[b9] for m in aff]):.2f} and {np.nanmax([m[b9] for m in aff]):.2f}; '
          f'[10, 12) between {np.nanmin([m[b10] for m in aff]):.2f} and {np.nanmax([m[b10] for m in aff]):.2f}')
    below = [(ctrl, task, level) for ctrl in ['mlp', 'mlp64x5'] for task in TASK_ORDER for level in LEVELS
             if curves[(False, ctrl, task, level)] is not None and np.any(curves[(False, ctrl, task, level)] < 0.5)]
    print('  MLP curves below 1/2 (free-running): ' + ', '.join(f'{CTRL_NAME[c]} {t} {l}' for c, t, l in below))
    tf_low = min(np.nanmin(m[:np.searchsorted(EDGES, 10.0)]) for (tf, c, t, l), m in curves.items()
                 if tf and c in ('mlp', 'mlp64x5') and m is not None)
    print(f'  teacher-forced MLP curves below V_n = 10: lowest value {tf_low:.3f}')

    retr_path = args.retrieval or os.path.join(root, 'retrieval_free_window_ok.csv')
    R = defaultdict(list)
    with open(retr_path) as f:
        for r in csv.DictReader(f):
            R['task'].append(r['task'])
            R['ctrl'].append(r['ctrl'])
            R['V'].append(float(r['V']))
            R['p'].append(float(r['p']))
            R['correct'].append(int(r['correct']))
    R = {k: np.array(v) for k, v in R.items()}
    header(f'Retrieval probability p (filtered tokens with V_n <= 12, {os.path.basename(retr_path)})')
    for ctrl in CTRLS:
        sel = R['ctrl'] == ctrl
        wrong = sel & (R['correct'] == 0)
        hi = wrong & (R['p'] >= 0.5)
        print(f'  {CTRL_NAME[ctrl]:14s} wrong predictions {wrong.sum():,}, of which p >= 1/2: {hi.sum():,} '
              f'({100 * hi.sum() / max(wrong.sum(), 1):.1f}%)')
        if ctrl == 'affine':
            ph = sel & (R['p'] >= 0.5)
            print(f'                 tokens with p >= 1/2: {ph.sum():,}, of which wrong {100 * (ph & wrong).sum() / ph.sum():.3f}%')
        if ctrl != 'mlp256':
            meds = []
            for task in TASK_ORDER:
                m = sel & (R['task'] == task) & (R['p'] >= 0.48) & (R['p'] <= 0.52)
                meds.append(f'{task} {np.median(R["V"][m]):.2f}')
            print('                 median V_n of tokens with p in [0.48, 0.52]: ' + ', '.join(meds))
    s = R['p'] * np.sqrt(R['V'])
    print(f'  all controllers: {len(s):,} tokens, largest p sqrt(V_n) {s.max():.4f}')
    above = R['p'] > np.minimum(1.0, 2 * np.sqrt(2) * ETA / np.sqrt(np.maximum(R['V'], 1e-12))) + 1e-12
    print(f'  tokens above the bound min(1, 2 sqrt(2) eta / sqrt(V_n)): {int(above.sum())}')

    # ------------------------------------------------------------------ Appendix B: decoding
    header('Free-running and teacher-forced decoding')
    for ctrl in ['affine', 'mlp', 'mlp64x5']:
        agree = []
        for (task, c, seed, lvl), t in tokens.items():
            if c != ctrl or not len(t):
                continue
            tf = read_csv(os.path.join(root, task, c, seed, lvl, 'tokens.csv'))
            key_tf = {(L, s, ti): (ok, cor) for L, s, ti, ok, cor in
                      zip(tf['L'], tf['sample'], tf['t_i'], tf['window_ok'], tf['correct'])}
            same = []
            for L, s, ti, ok, cor in zip(t['L'], t['sample'], t['t_i'], t['window_ok'], t['correct']):
                o = key_tf.get((L, s, ti))
                if o is not None and ok == 1 and o[0] == 1:
                    same.append(cor == o[1])
            agree.append(((task, lvl), same))
        by_panel = defaultdict(list)
        for k, v in agree:
            by_panel[k] += v
        shares = [np.mean(v) for v in by_panel.values() if v]
        diffs, lower, total = [], 0, 0
        for task in TASK_ORDER:
            for level in LEVELS:
                a, b = curves[(False, ctrl, task, level)], curves[(True, ctrl, task, level)]
                if a is None or b is None:
                    continue
                d = a - b
                if np.any(~np.isnan(d)):
                    diffs.append(np.nanmax(np.abs(d)))
                    lower += int(np.sum(d < 0))
                    total += int(np.sum(~np.isnan(d)))
        print(f'  {CTRL_NAME[ctrl]:9s}: agreement on correctness {100 * min(shares):.2f}% to {100 * max(shares):.2f}% '
              f'(per task and level); curves differ by at most {max(diffs):.4f}; free-running lower in {lower} of {total} bins')

    header('Early EOS (free-running records)')
    after = defaultdict(lambda: [0, 0])           # (ctrl, task) -> [wrong filtered, of which after an early EOS]
    after_low = defaultdict(lambda: [0, 0])       # the same, in the bins where the curve is below 1/2
    empty_eos = defaultdict(list)
    empty_correct = defaultdict(list)
    for (task, ctrl, seed, lvl), t in tokens.items():
        if ctrl == 'mlp256' or not len(t):
            continue
        eos = TASKS[task].EOS
        curve = curves[(False, ctrl, task, lvl)]
        low_bins = set(np.flatnonzero(curve < 0.5)) if curve is not None else set()
        first_eos = {}
        tops0 = {}
        for path in glob.glob(os.path.join(root, task, ctrl, seed, lvl, 'records_free_L*.npz')):
            L = int(os.path.basename(path)[len('records_free_L'):-4])
            d = np.load(path)
            for i in range(len(d['lengths'])):
                T, delim = int(d['lengths'][i]), int(d['delimiter'][i])
                raw, tgt = d['predicted_raw'][i, :T], d['targets'][i, :T]
                steps = np.arange(delim, T)
                hits = steps[raw[steps] == eos]
                e = int(hits[0]) if len(hits) and tgt[hits[0]] != eos else None
                first_eos[(L, i)] = e
                tops0[(L, i)] = d['tops'][i, :T, 0]
                if e is not None:
                    empty_eos[(ctrl, task)].append(float(d['tops'][i, e, 0]))
        for L, s, ti, n, ok, cor, V in zip(t['L'], t['sample'], t['t_i'], t['n'], t['window_ok'], t['correct'], t['V']):
            pop = ti + n + 1
            e = first_eos[(L, s)]
            if cor == 1:
                empty_correct[(ctrl, task)].append(float(tops0[(L, s)][pop]))
            if ok == 1 and cor == 0:
                is_after = e is not None and pop > e
                after[(ctrl, task)][0] += 1
                after[(ctrl, task)][1] += int(is_after)
                if V < 12 and int(np.digitize(V, EDGES) - 1) in low_bins:
                    after_low[(ctrl, task)][0] += 1
                    after_low[(ctrl, task)][1] += int(is_after)
    for ctrl in ['affine', 'mlp', 'mlp64x5']:
        for task in TASK_ORDER:
            w, a = after[(ctrl, task)]
            wl, al = after_low[(ctrl, task)]
            ee, ec = np.array(empty_eos[(ctrl, task)]), np.array(empty_correct[(ctrl, task)])
            line = (f'  {CTRL_NAME[ctrl]:9s} {task:20s} wrong filtered {w:6,}, after an early EOS {100 * a / max(w, 1):5.1f}%'
                    + (f' (in the bins below 1/2: {al} of {wl})' if wl else ''))
            if len(ee):
                line += f'; inputs with an early EOS {len(ee):,}, median empty mass there {np.median(ee):.3f}'
                if ctrl == 'mlp64x5':
                    line += f', below 1e-3 in {100 * np.mean(ee < 1e-3):.1f}%'
            line += f'; median empty mass at correct predictions {np.median(ec):.1e}'
            print(line)

    # ------------------------------------------------------------------ stack illustration
    ck = os.path.join(root, 'dyck2', 'affine', 'seed4', 'loss_1e-01')
    if os.path.exists(os.path.join(ck, 'records_L87.npz')):
        header('Stack illustration (Dyck-2, affine, seed 4 at 1e-1, input 24 of length 87)')
        print(f'  first validation step below 1e-1: {levels_of(os.path.dirname(ck))["loss_1e-01"]}')
        for name, rec, tok in (('teacher-forced', 'records_L87.npz', 'tokens.csv'),
                               ('free-running', 'records_free_L87.npz', 'tokens_free.csv')):
            d = np.load(os.path.join(ck, rec))
            T, delim = int(d['lengths'][24]), int(d['delimiter'][24])
            A = d['actions'][24, :T].astype(float)
            wrong_mass = 1 - np.max(np.stack([A[:, 0], A[:, 1] + A[:, 2], A[:, 3]], axis=1), axis=1)
            t = read_csv(os.path.join(ck, tok))
            sel = (t['L'] == 87) & (t['sample'] == 24)
            errs = [(int(ti + n + 1 - delim + 1), float(V)) for ti, n, V, c in
                    zip(t['t_i'][sel], t['n'][sel], t['V'][sel], t['correct'][sel]) if c == 0]
            ok_low = bool(np.all(t['correct'][sel][t['V'][sel] < 3.5] == 1))
            wrong_all = t['V'][t['correct'] == 0]
            print(f'  {name}: median probability of wrong actions {100 * np.median(wrong_mass):.2f}% '
                  f'(mean {100 * wrong_mass.mean():.2f}%); wrong outputs (position, V_n): '
                  + ', '.join(f'({k}, {v:.2f})' for k, v in errs)
                  + f'; every token with V_n < 3.5 correct: {ok_low}; '
                  f'smallest V_n of a wrong token of this checkpoint {wrong_all.min():.2f}')


if __name__ == '__main__':
    main()
