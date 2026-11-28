"""Free-running (greedy) recordings of the checkpoints recorded by
record_checkpoints.py, at the same lengths and on the same inputs.

The model reads the prompt and '=', and then decodes greedily with the
differentiable stack: its own prediction at each step is the next input. The
action distributions, the top of the stack and the predictions are recorded at
every step. The output ends at the first EOS: every later prediction is replaced
by EOS (reversal) or PAD, so every later target token counts as wrong. Decoding of
the batch continues past that EOS in the same way, and the V_n and window_ok of
the later tokens are computed from these continued actions.

The reference actions, and so the windows, are those of the teacher-forced
recording: in all three tasks the reference pops at every output step while the
stack is not empty, whatever token is fed back. V_n and window_ok are computed
from the free-running actions exactly as in record_checkpoints.py.

Check. Up to the first wrong prediction the free-running run receives the same
inputs as the teacher-forced one, so up to and including that step its actions
must be those of records_L<L>.npz. The script prints the largest difference,
which should be float32 rounding (about 1e-6 or less).

    python record_free_running.py                       # every recorded checkpoint at 1e-1, 1e-2, 1e-3
    python record_free_running.py --only reversal/affine/seed2/loss_1e-02     # one checkpoint
    python record_free_running.py --only mlp64x5        # checkpoint folders whose path contains this
    python record_free_running.py --force               # also redo those that already have tokens_free.csv

Outputs, in each loss_<level>/ folder (the teacher-forced files are not touched):
    records_free_L<L>.npz   as records_L<L>.npz; inputs are the tokens actually fed in, predicted the
                            predictions after the stop at the first EOS (the raw ones in predicted_raw)
    tokens_free.csv         L, sample, t_i, n, V, correct, window_ok as in tokens.csv, and after_error:
                            1 if an earlier output of the same input was wrong, so that from there on
                            the inputs differ from those of the teacher-forced run
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from record_checkpoints import checkpoint_dirs, token_rows
from tasks import TASKS

FIELDS = ['L', 'sample', 't_i', 'n', 'V', 'correct', 'window_ok', 'after_error']


def make_free_decoder(model):
    """(params, prompt (n, L), first_token (n,), n_steps) -> the prompt phase as model.apply
    (predictions, actions, tops) and the decoding phase (tokens fed in, predictions, actions, tops)."""
    import jax
    import jax.numpy as jnp
    from model import make_step
    from model_extra import StackRNNDeep, make_step as make_step_deep
    step = (make_step_deep if isinstance(model, StackRNNDeep) else make_step)(model, False)

    def decode(params, prompt, first_token, n_steps):
        logits, acts, tops, carry = model.apply({'params': params}, prompt, hard_actions=False)

        def body(c, _):
            carry, tok = c
            top = carry[0][:, 0]                    # top of the stack before this step's action
            carry, out, a = step(params, carry, tok)
            nxt = jnp.argmax(out, axis=-1).astype(jnp.int32)
            return (carry, nxt), (tok, nxt, a, top)

        _, (fed, pred, a_dec, top_dec) = jax.lax.scan(body, (carry, first_token), None, length=n_steps)
        return (jnp.argmax(logits, axis=-1).astype(jnp.int32), acts, tops,
                fed.T, pred.T, jnp.swapaxes(a_dec, 0, 1), jnp.swapaxes(top_dec, 0, 1))

    return jax.jit(decode, static_argnames=('n_steps',))


def free_record(task, model, params, L, n, depth, path):
    """Decode n inputs of length L freely and save them as path; returns the first wrong output step
    of every input (its length if there is none) and the inputs' lengths."""
    import jax.numpy as jnp
    from train_utils import RECORD_SEED
    rng = np.random.default_rng(RECORD_SEED + L)            # the inputs of train_utils.record
    prompts, expected = task.eval_examples(rng, L, n)
    tf = [task.teacher_forced(p, e) for p, e in zip(prompts, expected)]
    n_steps = max(len(e) for e in expected)
    T = L + n_steps
    out = make_free_decoder(model)(params, jnp.asarray(prompts), jnp.full((n,), task.EQ, dtype=jnp.int32),
                                   n_steps=n_steps)
    pred_p, a_p, top_p, fed, pred_d, a_d, top_d = [np.asarray(o) for o in out]

    targets = np.full((n, T), task.PAD, dtype=np.int32)
    ref = np.full((n, T), -1, dtype=np.int32)
    for i, (seq, tgt, r, _) in enumerate(tf):
        targets[i, :len(tgt)], ref[i, :len(r)] = tgt, r
    lengths = np.array([len(seq) for seq, _, _, _ in tf])
    raw = np.concatenate([pred_p, pred_d], axis=1).astype(np.int32)
    predicted = raw.copy()
    fill = task.EOS if task.name == 'reversal' else task.PAD
    first_err = lengths.copy()
    for i in range(n):
        out_steps = np.arange(L, lengths[i])
        eos = out_steps[raw[i, out_steps] == task.EOS]
        if len(eos):
            predicted[i, eos[0] + 1:lengths[i]] = fill          # the output ends at the first EOS
        wrong = out_steps[raw[i, out_steps] != targets[i, out_steps]]
        if len(wrong):
            first_err[i] = wrong[0]
    np.savez_compressed(
        path, inputs=np.concatenate([np.asarray(prompts, dtype=np.int32), fed], axis=1).astype(np.int32),
        targets=targets, ref_actions=ref, lengths=lengths, delimiter=np.array([d for *_, d in tf]),
        actions=np.concatenate([a_p, a_d], axis=1).astype(np.float32),
        tops=np.concatenate([top_p, top_d], axis=1).astype(np.float32),
        predicted=predicted, predicted_raw=raw, depth=depth)
    return first_err, lengths


def record_checkpoint(ck):
    from train_utils import load_run
    with open(os.path.join(ck, 'config.json')) as f:
        name = json.load(f)['task']
    with open(os.path.join(ck, 'lengths.json')) as f:
        info = json.load(f)['lengths']
    t0 = time.time()
    rows, worst, msgs = [], 0.0, []
    for x in info:
        L, n = int(x['L']), int(x['inputs'])
        base = TASKS[name].depth
        depth = base if name == 'dyck2' else max(base, L + 2)   # as record_checkpoints.py
        task, model, params = load_run(ck, depth)
        path = os.path.join(ck, f'records_free_L{L}.npz')
        first_err, lengths = free_record(task, model, params, L, n, depth, path)

        # Check against the teacher-forced record: same actions up to and including the first error.
        tf = np.load(os.path.join(ck, f'records_L{L}.npz'))
        fr = np.load(path)
        for i in range(n):
            k = min(int(first_err[i]), int(lengths[i]) - 1) + 1
            worst = max(worst, float(np.max(np.abs(fr['actions'][i, :k] - tf['actions'][i, :k]))))

        r = token_rows(path, L)
        for row in r:
            row['after_error'] = int(row['t_i'] + row['n'] + 1 > first_err[row['sample']])
        rows += r
        msgs.append(f'L={L} ({n} inputs)')
    with open(os.path.join(ck, 'tokens_free.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    tf_rows = list(csv.DictReader(open(os.path.join(ck, 'tokens.csv'))))
    ok = lambda rs: [r for r in rs if int(r['window_ok'])]
    acc = lambda rs: np.mean([int(r['correct']) for r in rs]) if rs else float('nan')
    print(f'{ck}: ' + ', '.join(msgs)
          + f'; correct: teacher-forced {acc(tf_rows):.3f}, free-running {acc(rows):.3f} '
          + f'(window ok: {acc(ok(tf_rows)):.3f}, {acc(ok(rows)):.3f}); '
          + f'tokens after an error {np.mean([r["after_error"] for r in rows]):.3f}; '
          + f'largest action difference before the first error {worst:.1e} ({time.time() - t0:.0f}s)', flush=True)
    return worst


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(here, '..', 'results', 'grid'))
    ap.add_argument('--levels', type=float, nargs='+', default=[1e-1, 1e-2, 1e-3])
    ap.add_argument('--only', default=None, help='only checkpoint folders whose path contains this string')
    ap.add_argument('--force', action='store_true', help='redo checkpoints that already have tokens_free.csv')
    args = ap.parse_args()
    names = {f'loss_{l:.0e}' for l in args.levels}
    dirs = [d for d in checkpoint_dirs(args.root, args.only)
            if os.path.basename(d) in names and os.path.exists(os.path.join(d, 'lengths.json'))]
    todo = [d for d in dirs if args.force or not os.path.exists(os.path.join(d, 'tokens_free.csv'))]
    print(f'{len(dirs)} recorded checkpoints, {len(todo)} to decode', flush=True)
    worst = 0.0
    for ck in todo:
        worst = max(worst, record_checkpoint(ck))
    print(f'done; largest action difference before the first error over all checkpoints {worst:.1e}')


if __name__ == '__main__':
    main()
