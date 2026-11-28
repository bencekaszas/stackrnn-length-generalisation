"""The differentiable stack (Section 3 of the paper).

The stack is an array of shape (depth, 3): row 0 is the top, and each row is a
distribution over the stack alphabet {empty, 0, 1} (index 0 is the empty symbol).
The controller outputs a distribution over the actions NOOP, PUSH_0, PUSH_1, POP.
"""
import jax.numpy as jnp

ACT_NOOP, ACT_PUSH_0, ACT_PUSH_1, ACT_POP = 0, 1, 2, 3


def soft_update_stack(stack, action_probs):
    """One step of the differentiable stack.

    stack:        (depth, 3), rows are distributions over {empty, 0, 1}, row 0 the top.
    action_probs: (4,), probabilities of NOOP, PUSH_0, PUSH_1, POP.

    The new stack is the mixture of the three stack effects:
        S_t = a^noop S_{t-1} + a^push down(S_{t-1}) + a^pop up(S_{t-1}),
    where down() shifts every row one place deeper and writes the pushed value
    v = (0, a^push_0, a^push_1) / a^push at the top (a push at full depth loses the
    bottom row), and up() shifts every row one place up and fills the bottom with
    the empty symbol.
    """
    eye = jnp.eye(stack.shape[-1])
    p_noop = action_probs[ACT_NOOP]
    p_push0 = action_probs[ACT_PUSH_0]
    p_push1 = action_probs[ACT_PUSH_1]
    p_pop = action_probs[ACT_POP]
    total_push = p_push0 + p_push1

    # PUSH: shift down and write the pushed value at the top.
    safe_push = jnp.where(total_push > 0, total_push, 1.0)
    write_vec = eye[1] * (p_push0 / safe_push) + eye[2] * (p_push1 / safe_push)
    stack_down = jnp.roll(stack, 1, axis=0).at[0].set(write_vec)

    # POP: shift up and fill the bottom with the empty symbol.
    stack_up = jnp.roll(stack, -1, axis=0).at[-1].set(eye[0])

    return p_noop * stack + total_push * stack_down + p_pop * stack_up
