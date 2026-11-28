"""Checks analyse.py against the exact formula for sequence reversal with a constant
action error (pure NumPy; no JAX needed).

With a constant action error eps and no NO-OP, the retrieval probability of the
token pushed at time t_i is sum_k P_n(k)^2 with n = tau - t_i (Section 5 of the paper).
We build that program as an array of action distributions, run the exact
computation of analyse.py on it, and compare with the closed form.

    python test_analysis.py
"""
import numpy as np
from math import comb

from analyse import pairs_from_reference, retrieval_probabilities, step_variances
from tasks import Reversal, ACT_PUSH_0, ACT_PUSH_1, ACT_POP


def closed_form(n, eps):
    total = 0.0
    for k in range(1, n + 2):
        if (n + k - 1) % 2:
            continue
        j = (n + k - 1) // 2
        N = comb(n, j) - (comb(n, j + 1) if j + 1 <= n else 0)
        total += (N * (1 - eps) ** j * eps ** (n - j)) ** 2
    return total


def constant_error_program(tau, eps, rng):
    bits = rng.integers(1, 3, size=tau)
    acts = np.zeros((2 * tau + 1, 4))
    for s in range(tau):  # pushing phase
        acts[s, ACT_PUSH_0 if bits[s] == 1 else ACT_PUSH_1] = 1 - eps
        acts[s, ACT_POP] = eps
    for s in range(tau, 2 * tau + 1):  # popping phase
        acts[s, ACT_POP] = 1 - eps
        acts[s, ACT_PUSH_0] = eps
    return bits, acts


def main():
    rng = np.random.default_rng(0)
    task = Reversal()
    worst = 0.0
    for tau, eps in [(10, 0.2), (40, 0.08), (100, 0.08), (60, 0.3)]:
        bits, acts = constant_error_program(tau, eps, rng)
        expected = np.concatenate([bits[::-1], [task.EOS]])
        _, _, ref, _ = task.teacher_forced(bits, expected)
        pairs = pairs_from_reference(ref)
        p = retrieval_probabilities(acts, pairs, depth=2 * tau + 5)
        for (t, s_pop), pk in zip(pairs, p):
            t_i = t + 1                   # 1-based push time
            n = tau - t_i
            assert s_pop - 1 - t == 2 * n  # 2n steps between push and read
            worst = max(worst, abs(pk - closed_form(n, eps)))
        var = step_variances(acts)
        assert np.allclose(var[:2 * tau], 4 * eps * (1 - eps))
        print(f'tau={tau:3d} eps={eps}: {len(pairs)} tokens, max |exact - closed form| so far {worst:.2e}')
    assert worst < 1e-10, worst
    print('OK: analyse.py reproduces the exact formula for sequence reversal.')


if __name__ == '__main__':
    main()
