"""The deep MLP controller (Appendix B): the MLP controller of model.py with
`layers` hidden layers instead of one.

z_t = [E x_t; r_t; q_{t-1}] is the input embedding, the top of the stack and the
previous state; u^(1) = relu(W_1 z_t + b_1) and u^(k) = relu(W_k u^(k-1) + b_k)
for k = 2, ..., layers, all of width `hidden`; the action head, the output head
and the next state q_t = tanh(Q u^(layers) + c) read the last hidden layer.

StackRNNDeep and make_greedy_decoder have the same interface as StackRNN and
make_greedy_decoder in model.py.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn

from model import N_ACTIONS, cell_params_key, init_carry, soft_update_stack


class DeepControllerCell(nn.Module):
    """One step: read the top of the stack, choose actions, update the stack."""
    vocab_size: int
    n_state: int
    hidden: int = 64
    layers: int = 5
    hard_actions: bool = False

    @nn.compact
    def __call__(self, carry, x_emb):
        stack, q_prev = carry
        r = stack[:, 0]  # top of the stack before this step's update
        u = jnp.concatenate([x_emb, r, q_prev], axis=-1)
        for k in range(self.layers):
            u = nn.relu(nn.Dense(self.hidden, name=f'hidden_{k}')(u))
        g = nn.Dense(N_ACTIONS, name='action_head')(u)
        out_logits = nn.Dense(self.vocab_size, name='output_head')(u)
        q = jnp.tanh(nn.Dense(self.n_state, name='state_head')(u))

        a = nn.softmax(g, axis=-1)
        if self.hard_actions:
            a = jax.nn.one_hot(jnp.argmax(a, axis=-1), N_ACTIONS)

        stack_new = jax.vmap(soft_update_stack)(stack, a)
        return (stack_new, q), (out_logits, a, r)


class StackRNNDeep(nn.Module):
    vocab_size: int
    stack_vocab: int
    depth: int
    n_state: int
    hidden: int = 64
    layers: int = 5
    controller: str = 'mlp'          # for scripts that read model.controller

    @nn.compact
    def __call__(self, x, hard_actions=False):
        x_emb = nn.Embed(self.vocab_size, self.hidden, name='input_embed')(x)
        carry = init_carry(x.shape[0], self.depth, self.stack_vocab, self.n_state)
        scan = nn.scan(DeepControllerCell, variable_broadcast='params',
                       split_rngs={'params': False}, in_axes=1, out_axes=1)
        carry, (logits, actions, tops) = scan(
            vocab_size=self.vocab_size, n_state=self.n_state, hidden=self.hidden,
            layers=self.layers, hard_actions=hard_actions)(carry, x_emb)
        return logits, actions, tops, carry


def make_step(model, hard_actions):
    """Single decoding step with the trained parameters, as model.make_step."""
    cell = DeepControllerCell(vocab_size=model.vocab_size, n_state=model.n_state, hidden=model.hidden,
                              layers=model.layers, hard_actions=hard_actions)
    embed = nn.Embed(model.vocab_size, model.hidden)

    def step(params, carry, token):
        x_emb = embed.apply({'params': params['input_embed']}, token)
        carry, (logits, a, _) = cell.apply({'params': params[cell_params_key(params)]}, carry, x_emb)
        return carry, logits, a
    return step


def make_greedy_decoder(model, hard_actions):
    """As model.make_greedy_decoder: encode a prompt, then decode greedily for n_steps."""
    step = make_step(model, hard_actions)

    def decode(params, prompt, first_token, n_steps):
        _, _, _, carry = model.apply({'params': params}, prompt, hard_actions=hard_actions)

        def body(c, _):
            carry, tok = c
            carry, logits, _ = step(params, carry, tok)
            nxt = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            return (carry, nxt), nxt

        _, toks = jax.lax.scan(body, (carry, first_token), None, length=n_steps)
        return toks.T

    return jax.jit(decode, static_argnames=('n_steps',))
