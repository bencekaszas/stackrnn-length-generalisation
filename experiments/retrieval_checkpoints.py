"""Exact retrieval probability p of the output tokens of the recorded checkpoints,
for the retrieval figures (plots.py --retrieval) and paper_numbers.py.

For every token read in the output phase whose window matches the model
(window_ok, as in record_checkpoints.py) and whose cumulative variance is at most
--v-max, p is computed exactly from the recorded action distributions with the
banded dynamic programme of analyse.py (retrieval_probabilities_banded). Pure NumPy.

    python retrieval_checkpoints.py --free --workers 4    # free-running records (the paper's figures)
    python retrieval_checkpoints.py                       # teacher-forced records
    python retrieval_checkpoints.py --free --force        # recompute records that are already done

Outputs, under the grid folder:
    retrieval/<task>_<controller>_<seed>_<level>_L<L>.csv   one per record (records already done are skipped
                                                             unless --force, so the script can be restarted)
    retrieval_window_ok.csv                                  all of them together: task, ctrl, seed, level, L, V, p, correct
With --free: retrieval_free/ and retrieval_free_window_ok.csv, from records_free_L<L>.npz.
"""
import argparse
import csv
import glob
import os
import re
from multiprocessing import Pool

import numpy as np

from analyse import ACT_NOOP, ACT_POP, ACT_PUSH_0, ACT_PUSH_1, pairs_from_reference, retrieval_probabilities_banded, \
    step_variances

FIELDS = ['task', 'ctrl', 'seed', 'level', 'L', 'V', 'p', 'correct']


def record_rows(path, v_max, band):
    task, ctrl, seed, level = path.split(os.sep)[-5:-1]
    L = int(re.search(r'records_(?:free_)?L(\d+)', path).group(1))
    d = dict(np.load(path))
    rows = []
    for i in range(len(d['lengths'])):
        T = int(d['lengths'][i])
        A = d['actions'][i, :T].astype(np.float64)
        ref = d['ref_actions'][i, :T]
        delim = int(d['delimiter'][i])
        cum = np.concatenate([[0.0], np.cumsum(step_variances(A))])
        effects = np.stack([A[:, ACT_NOOP], A[:, ACT_PUSH_0] + A[:, ACT_PUSH_1], A[:, ACT_POP]], axis=1)
        model_dc = np.array([0, 1, -1])[np.argmax(effects, axis=1)]
        ref_dc = np.where(np.isin(ref, (ACT_PUSH_0, ACT_PUSH_1)), 1, np.where(ref == ACT_POP, -1, 0))
        miss = np.concatenate([[0], np.cumsum(model_dc != ref_dc)])
        sel = []
        for t, s in pairs_from_reference(ref):
            V = cum[s] - cum[t + 1]
            if (s >= delim and V <= v_max and model_dc[t] == 1 and model_dc[s] == -1
                    and miss[s] - miss[t + 1] == 0):
                sel.append((t, s, V, int(d['predicted'][i, s] == d['targets'][i, s])))
        if not sel:
            continue
        p = retrieval_probabilities_banded(A, ref, [(t, s) for t, s, _, _ in sel], band=band)
        rows += [dict(task=task, ctrl=ctrl, seed=seed, level=level, L=L, V=f'{V:.5f}', p=f'{pk:.6g}', correct=c)
                 for (t, s, V, c), pk in zip(sel, p)]
    return rows


def work(job):
    path, out, v_max, band = job
    rows = record_rows(path, v_max, band)
    with open(out + '.tmp', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(out + '.tmp', out)
    return path, len(rows)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(here, '..', 'results', 'grid'))
    ap.add_argument('--levels', type=float, nargs='+', default=[1e-1, 1e-2, 1e-3])
    ap.add_argument('--v-max', type=float, default=12.0, help='only tokens with V_n up to this (the plotted range)')
    ap.add_argument('--band', type=int, default=30, help='displacements tracked by the dynamic programme')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--free', action='store_true', help='use the free-running records (records_free_L<L>.npz)')
    ap.add_argument('--force', action='store_true', help='recompute records whose CSV already exists')
    args = ap.parse_args()
    prefix = 'records_free_L' if args.free else 'records_L'
    out_dir = os.path.join(args.root, 'retrieval_free' if args.free else 'retrieval')
    os.makedirs(out_dir, exist_ok=True)
    names = {f'loss_{l:.0e}' for l in args.levels}
    recs = sorted((p for p in glob.glob(os.path.join(args.root, '*', '*', 'seed*', 'loss_*', prefix + '*.npz'))
                   if p.split(os.sep)[-2] in names), key=os.path.getsize)
    jobs, outs = [], []
    for p in recs:
        task, ctrl, seed, level = p.split(os.sep)[-5:-1]
        L = re.search(r'records_(?:free_)?L(\d+)', p).group(1)
        out = os.path.join(out_dir, f'{task}_{ctrl}_{seed}_{level}_L{L}.csv')
        outs.append(out)
        if args.force or not os.path.exists(out):
            jobs.append((p, out, args.v_max, args.band))
    print(f'{len(recs)} records, {len(recs) - len(jobs)} already done, {len(jobs)} to do')
    with Pool(args.workers) as pool:
        for n, (path, k) in enumerate(pool.imap_unordered(work, jobs), 1):
            print(f'[{n}/{len(jobs)}] {os.path.relpath(path, args.root)}: {k} tokens', flush=True)
    rows = []
    for f in sorted(outs):          # only the records found now, not stale files from earlier runs
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    combined = 'retrieval_free_window_ok.csv' if args.free else 'retrieval_window_ok.csv'
    with open(os.path.join(args.root, combined), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {combined} ({len(rows)} tokens)')


if __name__ == '__main__':
    main()
