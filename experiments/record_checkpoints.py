"""Record teacher-forced runs of the checkpoints written by train_checkpoints.py,
and write for each the cumulative variance V_n and the correctness of every
token read in the output phase (tokens.csv), for the grid figure
(plots.py --grid).

For a token pushed by the action at step t and popped by the action at step
s_pop (0-based, reference pushdown automaton), V_n = sum of
(a_s^push + a_s^pop) - (a_s^push - a_s^pop)^2 over s = t+1, ..., s_pop-1, and
the token counts as correct if the prediction at step s_pop is the target.

Lengths. The largest V_n of an input grows about linearly in its length L, at a
rate c that differs by orders of magnitude between checkpoints. For each
checkpoint the script records 10 inputs at a probe length, estimates c as the
mean over inputs of (largest V_n) / L, and records at L_max / 4, L_max / 2 and
L_max, with L_max = V_target / c (default V_target = 10, so that the panels
cover V_n up to about 10), between 20 and --max-length. At each length it
records enough inputs for about --min-tokens tokens.

window_ok (in tokens.csv) is 1 if the most likely effect of the model's action
(NO-OP, PUSH of either symbol, or POP) has the reference depth change at every
step from the push to the pop of the token (a push at t, a pop at s_pop, the
reference depth changes in between), so that the window over which V_n is summed
is also the model's own.

    python record_checkpoints.py                           # every checkpoint at 1e-1, 1e-2, 1e-3 under ../results/grid
    python record_checkpoints.py --only reversal/affine    # checkpoint folders whose path contains this
    python record_checkpoints.py --force                   # also redo those that already have tokens.csv
    python record_checkpoints.py --only quick --levels 100 --max-length 200   # smoke test, after train_checkpoints.py --quick
    python record_checkpoints.py --rescore                 # rewrite tokens.csv from the saved records (NumPy only)

Outputs, in each loss_<level>/ folder:
    records_L<L>.npz   teacher-forced runs (train_utils.record), with the stack depth actually used
    tokens.csv         L, sample, t_i, n, V, correct, window_ok
    lengths.json       probe length, estimated c, lengths, inputs and largest V_n per length
"""
import argparse
import csv
import glob
import json
import math
import os
import time

import numpy as np

from analyse import ACT_NOOP, ACT_POP, ACT_PUSH_0, ACT_PUSH_1, pairs_from_reference, step_variances
from tasks import TASKS

PROBE_LENGTH = {'reversal': 100, 'stack_manipulation': 100, 'dyck2': 200}
MAX_LENGTH = {'reversal': 4000, 'stack_manipulation': 4000, 'dyck2': 16000}
DEPTH_CHANGE = np.array([0, 1, 1, -1])    # NOOP, PUSH_0, PUSH_1, POP


def tokens_per_input(task, L):
    """Rough number of tokens read in the output phase of an input of length L."""
    return {'reversal': L, 'stack_manipulation': 2 * L / 3, 'dyck2': math.sqrt(2 * L / math.pi)}[task]


def token_rows(path, L):
    """V_n, correctness and window agreement of every token read in the output phase of a record."""
    d = dict(np.load(path))
    rows = []
    for i in range(len(d['lengths'])):
        T = int(d['lengths'][i])
        acts = d['actions'][i, :T].astype(np.float64)
        ref = d['ref_actions'][i, :T]
        delim = int(d['delimiter'][i])
        cum = np.concatenate([[0.0], np.cumsum(step_variances(acts))])
        # most likely effect (NO-OP, PUSH of either symbol, POP): the depth change does not depend on the symbol
        effects = np.stack([acts[:, ACT_NOOP], acts[:, ACT_PUSH_0] + acts[:, ACT_PUSH_1], acts[:, ACT_POP]], axis=1)
        model_dc = np.array([0, 1, -1])[np.argmax(effects, axis=1)]
        ref_dc = np.where(np.isin(ref, (ACT_PUSH_0, ACT_PUSH_1)), 1, np.where(ref == ACT_POP, -1, 0))
        miss = np.concatenate([[0], np.cumsum(model_dc != ref_dc)])     # mismatches before each step
        for t, s_pop in pairs_from_reference(ref):
            if s_pop < delim:
                continue
            ok = model_dc[t] == 1 and model_dc[s_pop] == -1 and miss[s_pop] - miss[t + 1] == 0
            rows.append(dict(L=L, sample=i, t_i=t, n=s_pop - 1 - t, V=cum[s_pop] - cum[t + 1],
                             correct=int(d['predicted'][i, s_pop] == d['targets'][i, s_pop]),
                             window_ok=int(ok)))
    return rows


def choose_lengths(c, v_target, max_length, min_length=20):
    """L_max = v_target / c within [min_length, max_length], and L_max / 4, L_max / 2."""
    L_max = max_length if c <= 0 else int(min(max_length, max(min_length, round(v_target / c))))
    nice = lambda x: int(float(f'{x:.2g}'))          # two significant figures
    return sorted({max(10, nice(L_max / 4)), max(10, nice(L_max / 2)), nice(L_max)})


def checkpoint_dirs(root, only):
    """Checkpoint folders <task>/<label>/<run>/loss_*; the quick/ runs of the smoke test only if
    --only names them."""
    dirs = sorted(d for d in glob.glob(os.path.join(root, '*', '*', '*', 'loss_*'))
                  if os.path.exists(os.path.join(d, 'params.msgpack')))
    if only is None:
        return [d for d in dirs if os.path.basename(os.path.dirname(d)) != 'quick']
    return [d for d in dirs if only in d]


def record_checkpoint(ck, args):
    # JAX is imported here so that token_rows and choose_lengths can be used without it.
    from train_utils import load_run, record

    with open(os.path.join(ck, 'config.json')) as f:
        cfg = json.load(f)
    name = cfg['task']

    def depth_for(L):
        # Dyck-2 keeps its training depth (its generator caps the depth below it);
        # otherwise at least L + 2, so that no pushed mass is lost.
        base = TASKS[name].depth
        return base if name == 'dyck2' else max(base, L + 2)

    def record_at(L, n):
        depth = depth_for(L)
        task, model, params = load_run(ck, depth)
        record(task, model, params, [L], n, ck)
        path = os.path.join(ck, f'records_L{L}.npz')
        d = dict(np.load(path))
        d['depth'] = depth            # record() stores the training depth
        np.savez_compressed(path, **d)
        return token_rows(path, L)

    t0 = time.time()
    L_probe = PROBE_LENGTH[name]
    probe = record_at(L_probe, 10)
    vmax = [max(r['V'] for r in probe if r['sample'] == s) for s in sorted({r['sample'] for r in probe})]
    c = float(np.mean(vmax)) / L_probe
    lengths = choose_lengths(c, args.v_target, args.max_length or MAX_LENGTH[name])
    rows, info = [], []
    for L in lengths:
        n = int(min(200, max(10, math.ceil(args.min_tokens / max(tokens_per_input(name, L), 1)))))
        r = probe if (L == L_probe and n <= 10) else record_at(L, n)
        rows += r
        info.append(dict(L=L, inputs=n, tokens=len(r), max_V=max((x['V'] for x in r), default=float('nan'))))
    if L_probe not in lengths:
        os.remove(os.path.join(ck, f'records_L{L_probe}.npz'))
    with open(os.path.join(ck, 'tokens.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['L', 'sample', 't_i', 'n', 'V', 'correct', 'window_ok'])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(ck, 'lengths.json'), 'w') as f:
        json.dump(dict(probe_length=L_probe, c=c, v_target=args.v_target, lengths=info), f, indent=2)
    print(f'{ck}: c = {c:.2e} per unit length; '
          + ', '.join(f'L={x["L"]} ({x["inputs"]} inputs, max V {x["max_V"]:.1f})' for x in info)
          + f'; correct {np.mean([x["correct"] for x in rows]):.3f}, window ok {np.mean([x["window_ok"] for x in rows]):.3f}'
          + f' ({time.time() - t0:.0f}s)')


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(here, '..', 'results', 'grid'))
    ap.add_argument('--levels', type=float, nargs='+', default=[1e-1, 1e-2, 1e-3],
                    help='validation-loss levels to record (default: the three of the paper)')
    ap.add_argument('--only', default=None, help='only checkpoint folders whose path contains this string')
    ap.add_argument('--force', action='store_true', help='redo checkpoints that already have tokens.csv')
    ap.add_argument('--v-target', type=float, default=10.0)
    ap.add_argument('--max-length', type=int, default=None, help='default: 4000 (reversal, stack manipulation), '
                                                                 '16000 (Dyck-2)')
    ap.add_argument('--min-tokens', type=int, default=3000, help='tokens to record per length')
    ap.add_argument('--rescore', action='store_true',
                    help='do not record: rewrite tokens.csv of every recorded checkpoint from its saved records')
    args = ap.parse_args()
    names = {f'loss_{level:.0e}' for level in args.levels}
    dirs = [d for d in checkpoint_dirs(args.root, args.only) if os.path.basename(d) in names]
    if args.rescore:
        done = [d for d in dirs if os.path.exists(os.path.join(d, 'lengths.json'))]
        for ck in done:
            with open(os.path.join(ck, 'lengths.json')) as f:
                lengths = [x['L'] for x in json.load(f)['lengths']]
            rows = []
            for L in lengths:
                rows += token_rows(os.path.join(ck, f'records_L{L}.npz'), L)
            with open(os.path.join(ck, 'tokens.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['L', 'sample', 't_i', 'n', 'V', 'correct', 'window_ok'])
                w.writeheader()
                w.writerows(rows)
            print(f'{ck}: {len(rows)} tokens, window ok {np.mean([r["window_ok"] for r in rows]):.3f}')
        print(f'rescored {len(done)} checkpoints')
        return
    todo = [d for d in dirs if args.force or not os.path.exists(os.path.join(d, 'tokens.csv'))]
    print(f'{len(dirs)} checkpoints under {args.root}, {len(todo)} to record')
    for ck in todo:
        record_checkpoint(ck, args)


if __name__ == '__main__':
    main()
