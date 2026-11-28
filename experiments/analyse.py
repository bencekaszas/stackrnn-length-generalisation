"""Cumulative variance and exact retrieval probabilities (pure NumPy).

For a recorded run, the action distributions a_1, ..., a_T form a fixed
differentiable stack program, so the depth of each token in the randomised
discrete stack has an exactly computable law (Sections 3 and 4 of the paper).
For every token that the reference pushdown automaton pushes at step t and pops
at step s_pop (0-based):

    V_n = sum of sigma_s^2 over s = t+1, ..., s_pop-1, with
          sigma_s^2 = (a_s^push + a_s^pop) - (a_s^push - a_s^pop)^2,
    p   = P(token t is at depth 1 just before step s_pop | it was pushed).
"""
from collections import defaultdict

import numpy as np

ACT_NOOP, ACT_PUSH_0, ACT_PUSH_1, ACT_POP = 0, 1, 2, 3


def pairs_from_reference(ref):
    """(push step, pop step) for every token the reference pops, 0-based steps."""
    stack, pairs = [], []
    for s, r in enumerate(ref):
        if r in (ACT_PUSH_0, ACT_PUSH_1):
            stack.append(s)
        elif r == ACT_POP:
            pairs.append((stack.pop(), s))
    return pairs


def retrieval_probabilities(actions, pairs, depth):
    """Exact P(token at depth 1 just before its pop step | pushed).

    actions: (T, 4) array of action distributions (NOOP, PUSH_0, PUSH_1, POP).
    pairs:   list of (t, s_pop), 0-based; the token is pushed by the action at
             step t and should be at the top before the action at step s_pop.
    depth:   stack depth D of the model; mass pushed below depth D is lost.
    Returns an array of probabilities, one per pair.
    """
    push = actions[:, ACT_PUSH_0] + actions[:, ACT_PUSH_1]
    pop = actions[:, ACT_POP]
    noop = actions[:, ACT_NOOP]
    T = len(push)
    n_tok = len(pairs)
    K = min(depth, T + 1)  # a token can be at most T steps deep
    born = defaultdict(list)
    read = defaultdict(list)
    for i, (t, s_pop) in enumerate(pairs):
        born[t].append(i)
        read[s_pop - 1].append(i)
    # M[i, k] = P(token i at depth k), depths 1..K in columns 1..K
    M = np.zeros((n_tok, K + 1))
    active = np.zeros(n_tok, dtype=bool)
    p = np.full(n_tok, np.nan)
    for s in range(T):
        if active.any():
            idx = np.flatnonzero(active)
            A = M[idx]
            new = noop[s] * A
            new[:, 2:K + 1] += push[s] * A[:, 1:K]   # depth k-1 -> k; depth K is pushed out
            new[:, 1:K] += pop[s] * A[:, 2:K + 1]    # depth k+1 -> k; depth 1 is popped off
            M[idx] = new
        for i in born[s]:
            M[i, 1] = 1.0
            active[i] = True
        for i in read[s]:
            p[i] = M[i, 1]
            active[i] = False  # no longer needed
    return p


def retrieval_probabilities_banded(actions, ref, pairs, band=40):
    """The same probabilities as retrieval_probabilities, for long inputs.

    Tracks each token's displacement d = depth - reference depth, restricted to
    |d| <= band, instead of its absolute depth, so the cost is about
    T * (number of tokens) * (2 band + 1) rather than T * tokens * depth. Mass
    leaving the band is dropped; with V_n of order 10, |d| beyond 40 has
    negligible probability. The stack depth is taken to be unbounded.
    """
    push = actions[:, ACT_PUSH_0] + actions[:, ACT_PUSH_1]
    pop = actions[:, ACT_POP]
    noop = actions[:, ACT_NOOP]
    T, W = len(push), 2 * band + 1
    n_tok = len(pairs)
    born, read = defaultdict(list), defaultdict(list)
    for i, (t, s_pop) in enumerate(pairs):
        born[t].append(i)
        read[s_pop - 1].append(i)
    M = np.zeros((n_tok, W))       # M[i, d + band]
    ref_depth = np.zeros(n_tok, dtype=int)
    active = np.zeros(n_tok, dtype=bool)
    p = np.full(n_tok, np.nan)

    def shift(A, k):               # A[:, j] -> column j + k, dropping what leaves the band
        out = np.zeros_like(A)
        if k >= 0:
            out[:, k:] = A[:, :W - k]
        else:
            out[:, :W + k] = A[:, -k:]
        return out

    for s in range(T):
        if active.any():
            idx = np.flatnonzero(active)
            A = M[idx]
            r = 1 if ref[s] in (ACT_PUSH_0, ACT_PUSH_1) else -1   # reference depth change at step s
            # a pop from actual depth 1 removes the token: that cell is d = 1 - ref_depth
            A_pop = A.copy()
            j = 1 - ref_depth[idx] + band
            ok = (j >= 0) & (j < W)
            A_pop[np.flatnonzero(ok), j[ok]] = 0.0
            M[idx] = (noop[s] * shift(A, -r) + push[s] * shift(A, 1 - r) + pop[s] * shift(A_pop, -1 - r))
            ref_depth[idx] += r
        for i in born[s]:
            M[i] = 0.0
            M[i, band] = 1.0
            ref_depth[i] = 1
            active[i] = True
        for i in read[s]:
            p[i] = M[i, band]
            active[i] = False
    return p


def step_variances(actions):
    push = actions[:, ACT_PUSH_0] + actions[:, ACT_PUSH_1]
    pop = actions[:, ACT_POP]
    return (push + pop) - (push - pop) ** 2
