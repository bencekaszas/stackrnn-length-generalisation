"""The training step, checkpoint loading and the teacher-forced recording shared by the scripts."""
import json
import os

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization

from model import StackRNN
from model_extra import StackRNNDeep
from tasks import TASKS

EVAL_SEED = 10_000    # recorded in config.json; not used by the scripts of the paper
RECORD_SEED = 20_000  # the evaluation inputs of length L come from default_rng(RECORD_SEED + L)


def make_train_step():
    """Adam step on the cross-entropy of the masked predictions (from '=' up to EOS),
    averaged over the masked positions of the batch."""
    def train_step(state, batch):
        inputs, targets, mask = batch[:3]

        def loss_fn(params):
            logits, _, _, _ = state.apply_fn({'params': params}, inputs)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
            loss = (ce * mask).sum() / jnp.maximum(mask.sum(), 1e-9)
            acc = ((jnp.argmax(logits, -1) == targets) * mask).sum() / jnp.maximum(mask.sum(), 1e-9)
            return loss, acc

        (loss, acc), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=grads), loss, acc
    return jax.jit(train_step)


def record(task, model, params, lengths, n, out_dir):
    """Teacher-forced runs of n evaluation inputs of each length, saved as records_L<L>.npz."""
    apply_soft = jax.jit(lambda p, x: model.apply({'params': p}, x, hard_actions=False))
    for L in lengths:
        rng = np.random.default_rng(RECORD_SEED + L)
        prompts, expected = task.eval_examples(rng, L, n)
        seqs, tgts, refs, delims = zip(*[task.teacher_forced(p, e) for p, e in zip(prompts, expected)])
        T = max(len(s) for s in seqs)
        X = np.full((n, T), task.PAD, dtype=np.int32)
        Y = np.full((n, T), task.PAD, dtype=np.int32)
        R = np.full((n, T), -1, dtype=np.int32)
        for i, (s, t, r) in enumerate(zip(seqs, tgts, refs)):
            X[i, :len(s)], Y[i, :len(t)], R[i, :len(r)] = s, t, r
        logits, acts, tops, _ = apply_soft(params, jnp.asarray(X))
        np.savez_compressed(
            os.path.join(out_dir, f'records_L{L}.npz'),
            inputs=X, targets=Y, ref_actions=R,
            lengths=np.array([len(s) for s in seqs]), delimiter=np.array(delims),
            actions=np.asarray(acts, dtype=np.float32), tops=np.asarray(tops, dtype=np.float32),
            predicted=np.asarray(jnp.argmax(logits, -1), dtype=np.int32),
            depth=task.depth)
        print(f'  recorded L={L}')


def load_run(run_dir, depth):
    """The task, the model (with stack depth `depth`) and the parameters saved in a checkpoint folder."""
    with open(os.path.join(run_dir, 'config.json')) as fh:
        cfg = json.load(fh)
    task = TASKS[cfg['task']]()
    if cfg.get('layers', 1) > 1:    # deep MLP (train_checkpoints.py --layers)
        model = StackRNNDeep(vocab_size=task.vocab_size, stack_vocab=task.stack_vocab, depth=depth,
                             n_state=cfg['n_state'], hidden=cfg['hidden'], layers=cfg['layers'])
    else:
        model = StackRNN(controller=cfg['controller'], vocab_size=task.vocab_size, stack_vocab=task.stack_vocab,
                         depth=depth, n_state=cfg['n_state'], hidden=cfg['hidden'])
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 8), dtype=jnp.int32))['params']
    with open(os.path.join(run_dir, 'params.msgpack'), 'rb') as fh:
        params = serialization.from_bytes(template, fh.read())
    return task, model, params
