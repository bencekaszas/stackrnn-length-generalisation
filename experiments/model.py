"""StackRNN with an affine or a one-hidden-layer MLP controller (Section 6 and Appendix B).

At each step the controller reads the input token x_t, the top of the stack
r_t = S_{t-1}[1] and its previous state q_{t-1}, and outputs a distribution over
the stack actions, the output logits and the next state.

affine : the input embedding, an embedding of q_{t-1} and an embedding of r_t
         are concatenated into z_t; the action logits, the output logits and the
         next state are affine functions of z_t, and the state is a softmax over
         n_state units.
mlp    : z_t = [E x_t; r_t; q_{t-1}], u_t = relu(W z_t + b); the action logits,
         the output logits and the next state q_t = tanh(W' u_t + b') are affine
         functions of u_t. The state lies in [-1, 1]^n_state, so the action logits
         are bounded for fixed weights.

Action order (as in stack_utils.py): NOOP, PUSH_0, PUSH_1, POP.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn

from stack_utils import soft_update_stack

N_ACTIONS = 4
ACT_NOOP, ACT_PUSH_0, ACT_PUSH_1, ACT_POP = 0, 1, 2, 3


class ControllerCell(nn.Module):
    """One step: read the top of the stack, choose actions, update the stack."""
    controller: str
    vocab_size: int
    n_state: int
    hidden: int = 64
    hard_actions: bool = False

    @nn.compact
    def __call__(self, carry, x_emb):
        stack, q_prev = carry
        r = stack[:, 0]  # top of the stack before this step's update

        if self.controller == 'affine':
            z = jnp.concatenate([
                x_emb,
                nn.Dense(self.hidden, name='state_embed')(q_prev),
                nn.Dense(self.hidden, name='stack_top_embed')(r),
            ], axis=-1)
            g = nn.Dense(N_ACTIONS, name='action_head')(z)
            out_logits = nn.Dense(self.vocab_size, name='output_head')(z)
            q = nn.softmax(nn.Dense(self.n_state, name='state_head')(z), axis=-1)
        elif self.controller == 'mlp':
            z = jnp.concatenate([x_emb, r, q_prev], axis=-1)
            u = nn.relu(nn.Dense(self.hidden, name='hidden')(z))
            g = nn.Dense(N_ACTIONS, name='action_head')(u)
            out_logits = nn.Dense(self.vocab_size, name='output_head')(u)
            q = jnp.tanh(nn.Dense(self.n_state, name='state_head')(u))
        else:
            raise ValueError(f'unknown controller {self.controller!r}')

        a = nn.softmax(g, axis=-1)
        if self.hard_actions:
            a = jax.nn.one_hot(jnp.argmax(a, axis=-1), N_ACTIONS)

        stack_new = jax.vmap(soft_update_stack)(stack, a)
        return (stack_new, q), (out_logits, a, r)


def init_carry(batch_size, depth, stack_vocab, n_state):
    stack = jnp.zeros((batch_size, depth, stack_vocab))
    stack = stack.at[:, :, 0].set(1.0)  # every row starts as the empty symbol
    q = jnp.zeros((batch_size, n_state), dtype=jnp.float32)
    return stack, q


class StackRNN(nn.Module):
    controller: str
    vocab_size: int
    stack_vocab: int
    depth: int
    n_state: int
    hidden: int = 64

    @nn.compact
    def __call__(self, x, hard_actions=False):
        x_emb = nn.Embed(self.vocab_size, self.hidden, name='input_embed')(x)
        carry = init_carry(x.shape[0], self.depth, self.stack_vocab, self.n_state)
        scan = nn.scan(ControllerCell, variable_broadcast='params',
                       split_rngs={'params': False}, in_axes=1, out_axes=1)
        carry, (logits, actions, tops) = scan(
            controller=self.controller, vocab_size=self.vocab_size,
            n_state=self.n_state, hidden=self.hidden,
            hard_actions=hard_actions)(carry, x_emb)
        return logits, actions, tops, carry


def cell_params_key(params):
    keys = [k for k in params.keys() if k != 'input_embed']
    assert len(keys) == 1, keys
    return keys[0]


def make_step(model, hard_actions):
    """A single decoding step with the given parameters."""
    cell = ControllerCell(controller=model.controller, vocab_size=model.vocab_size,
                          n_state=model.n_state, hidden=model.hidden,
                          hard_actions=hard_actions)
    embed = nn.Embed(model.vocab_size, model.hidden)

    def step(params, carry, token):
        x_emb = embed.apply({'params': params['input_embed']}, token)
        carry, (logits, a, _) = cell.apply({'params': params[cell_params_key(params)]}, carry, x_emb)
        return carry, logits, a
    return step


def make_greedy_decoder(model, hard_actions):
    """Encode a prompt, then decode greedily for a fixed number of steps.

    Returns a jitted function (params, prompt, first_token, n_steps) -> tokens
    of shape (batch, n_steps).
    """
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
