"""Train one StackRNN and save its parameters the first time the validation loss
falls below each of a list of levels (Section 6 and Appendix B).

Training: Adam with a constant learning rate on batches from the task's training
distribution; the seed fixes the initialisation (PRNGKey(seed)) and the batches
(numpy default_rng(seed)).

Validation: N_VAL_BATCHES batches from the training distribution, generated from
VAL_SEED, the same for every run of a task. The validation loss is the
cross-entropy of the predictions from '=' up to EOS, averaged over all of these
tokens. It is computed every --val-every steps; a level counts as reached at the
first such step at which the validation loss is below it. If several levels are
crossed between two validation steps, they are saved with the same parameters.

    python train_checkpoints.py --task reversal --controller affine --seed 0
    python train_checkpoints.py --task dyck2 --controller mlp --seed 0
    python train_checkpoints.py --task dyck2 --controller mlp --seed 0 --layers 5 --steps 60000 \\
        --levels 1e-1 3e-2 1e-2 3e-3 1e-3                # deep MLP (5 x 64), stops once below 1e-3
    python train_checkpoints.py --task dyck2 --controller mlp --seed 0 --hidden 256 --state-dim 256
    python train_checkpoints.py --task stack_manipulation --controller affine --quick   # smoke test

Outputs, in ../results/grid/<task>/<label>/seed<seed>/, where <label> is the
controller, mlp<hidden> for an MLP whose width is not 64, or mlp<hidden>x<layers>
for the deep MLP (--label overrides):
    config.json      the arguments and model sizes
    train_log.npz    training loss and accuracy per step; validation steps, loss and accuracy
    levels.json      for every level, the step at which it was reached (null if it was not)
    loss_<level>/    one folder per level reached, e.g. loss_1e-02/, with
        params.msgpack   the parameters at that step
        config.json      the run's config, with level, step, val_loss and val_acc
Training stops once every level is reached (or after --steps; --full trains on to --steps).
"""
import argparse
import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training import train_state

from model import StackRNN
from model_extra import StackRNNDeep
from tasks import TASKS
from train_utils import EVAL_SEED, RECORD_SEED, make_train_step

VAL_SEED = 30_000      # validation inputs are the same for every run of a task
N_VAL_BATCHES = 16     # of --batch-size inputs each
DEFAULT_LEVELS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4]


def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=sorted(TASKS), required=True)
    p.add_argument('--controller', choices=['affine', 'mlp'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=30_000, help='largest number of steps')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--state-dim', type=int, default=None,
                   help='default: 2 states for affine (1 for Dyck-2), 64 for mlp')
    p.add_argument('--layers', type=int, default=1,
                   help='hidden layers of the mlp controller; above 1 uses the deep MLP of model_extra.py')
    p.add_argument('--levels', type=float, nargs='+', default=DEFAULT_LEVELS)
    p.add_argument('--val-every', type=int, default=100)
    p.add_argument('--full', action='store_true', help='train on to --steps after the last level is reached')
    p.add_argument('--label', default=None, help='folder name for the controller (default: see above)')
    p.add_argument('--out', default=os.path.join(here, '..', 'results', 'grid'))
    p.add_argument('--quick', action='store_true',
                   help='smoke test: 30 steps, validation every 10 steps, one checkpoint at level 100 (step 0), '
                        'output in <task>/<label>/quick/')
    return p.parse_args()


def level_name(level):
    return f'loss_{level:.0e}'          # 1e-2 -> loss_1e-02


def validation_set(task, batch_size):
    rng = np.random.default_rng(VAL_SEED)
    return [tuple(jnp.asarray(b) for b in task.train_batch(rng, batch_size)) for _ in range(N_VAL_BATCHES)]


def make_validate(model, val_batches):
    @jax.jit
    def stats(params, inputs, targets, mask):
        logits, _, _, _ = model.apply({'params': params}, inputs)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
        correct = (jnp.argmax(logits, -1) == targets)
        return (ce * mask).sum(), (correct * mask).sum(), mask.sum()

    def validate(params):
        tot = np.zeros(3)
        for inputs, targets, mask in val_batches:
            tot += np.array([float(x) for x in stats(params, inputs, targets, mask)])
        return tot[0] / tot[2], tot[1] / tot[2]
    return validate


def main():
    args = parse_args()
    task = TASKS[args.task]()
    n_state = args.state_dim or (task.affine_states if args.controller == 'affine' else 64)
    if args.layers > 1:
        if args.controller != 'mlp':
            raise SystemExit('--layers above 1 needs --controller mlp')
        model = StackRNNDeep(vocab_size=task.vocab_size, stack_vocab=task.stack_vocab, depth=task.depth,
                             n_state=n_state, hidden=args.hidden, layers=args.layers)
    else:
        model = StackRNN(controller=args.controller, vocab_size=task.vocab_size,
                         stack_vocab=task.stack_vocab, depth=task.depth,
                         n_state=n_state, hidden=args.hidden)
    steps = 30 if args.quick else args.steps
    val_every = 10 if args.quick else args.val_every
    levels = [100.0] if args.quick else sorted(args.levels, reverse=True)   # quick: a level reached at step 0
    full = args.full or args.quick

    if args.layers > 1:
        label = args.label or f'mlp{args.hidden}x{args.layers}'      # e.g. mlp64x5
    else:
        label = args.label or (args.controller if args.controller == 'affine' or args.hidden == 64
                               else f'{args.controller}{args.hidden}')
    out_dir = os.path.join(args.out, args.task, label, 'quick' if args.quick else f'seed{args.seed}')
    os.makedirs(out_dir, exist_ok=True)

    # Generator for the batches, initialisation, optimiser, training step.
    rng = np.random.default_rng(args.seed)
    dummy = jnp.zeros((1, 2 * task.train_max_len + 2), dtype=jnp.int32)
    params = model.init(jax.random.PRNGKey(args.seed), dummy)['params']
    n_params = int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(args.lr))
    train_step = make_train_step()

    validate = make_validate(model, validation_set(task, args.batch_size))
    config = dict(vars(args), label=label, n_state=n_state, n_params=n_params, depth=task.depth,
                  val_seed=VAL_SEED, n_val_batches=N_VAL_BATCHES, eval_seed=EVAL_SEED, record_seed=RECORD_SEED)
    print(f'{args.task} / {label} / seed {args.seed}: {n_params} parameters, state dim {n_state}, '
          f'levels {levels}, output to {out_dir}')

    reached = {level_name(l): None for l in levels}
    losses, accs, val_steps, val_losses, val_accs = [], [], [], [], []
    t0 = time.time()
    for step in range(steps + 1):
        if step % val_every == 0:      # state.params = parameters after `step` updates
            vl, va = validate(state.params)
            val_steps.append(step)
            val_losses.append(vl)
            val_accs.append(va)
            for l in levels:
                name = level_name(l)
                if reached[name] is None and vl < l:
                    reached[name] = step
                    ck = os.path.join(out_dir, name)
                    os.makedirs(ck, exist_ok=True)
                    with open(os.path.join(ck, 'params.msgpack'), 'wb') as f:
                        f.write(serialization.to_bytes(state.params))
                    with open(os.path.join(ck, 'config.json'), 'w') as f:
                        json.dump(dict(config, level=l, step=step, val_loss=vl, val_acc=va), f, indent=2)
                    print(f'step {step:6d}  validation loss {vl:.2e} < {l:.0e}: saved {name}')
            if step % 500 == 0 or args.quick:
                print(f'step {step:6d}  validation loss {vl:.4f}  acc {va:.4f}  ({time.time() - t0:.0f}s)')
            if all(v is not None for v in reached.values()) and not full:
                break
        batch = task.train_batch(rng, args.batch_size)
        state, loss, acc = train_step(state, tuple(jnp.asarray(b) for b in batch))
        losses.append(float(loss))
        accs.append(float(acc))

    config['steps_run'] = len(losses)
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    np.savez_compressed(os.path.join(out_dir, 'train_log.npz'), loss=np.array(losses), acc=np.array(accs),
                        val_step=np.array(val_steps), val_loss=np.array(val_losses), val_acc=np.array(val_accs))
    with open(os.path.join(out_dir, 'levels.json'), 'w') as f:
        json.dump(reached, f, indent=2)
    print('levels reached: ' + ', '.join(f'{k} at step {v}' if v is not None else f'{k} not reached'
                                         for k, v in reached.items()))
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
