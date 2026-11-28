"""The constant-error figure of Section 5: the probability of the correct output against
the distance n = tau - t_i, for sequence reversal with |Gamma| = 2, tau = 100 and eps = 0.08.

    red    differentiable stack, averaged over 500 random inputs
    green  Monte Carlo estimate with the randomised discrete stack (8000 samples)
    black  the exact value 1/2 + 1/2 (1 - eps)^2 p, with p = sum_k P_n(k)^2
    blue   the bound 1/2 + 1/2 eta / sqrt(n eps (1 - eps))

It also writes the numbers behind the figure, including the probability that the top
of the stack is empty at t_out and the resulting symbol match probability (Section 5).

    python figure_constant_error.py [--out ../results/figures/constant_error]
"""
import argparse
import os

import numpy as np
from math import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ETA = 0.4688
rng = np.random.default_rng(0)

def simulate_binary_differentiable_stack(N, epsilon, num_trials=500):
    # The differentiable stack under the constant-error controller, averaged over random inputs.
    max_depth = 2 * N + 5
    out = np.zeros(N)
    for _ in range(num_trials):
        S = np.zeros((max_depth, 2))
        X = rng.integers(0, 2, N)
        for t in range(N):
            v_push, v_pop = 1 - epsilon, epsilon
            new_S = np.zeros_like(S)
            new_vec = np.zeros(2); new_vec[X[t]] = 1.0
            new_S[0] = v_push * new_vec + v_pop * S[1]
            new_S[1:max_depth - 1] = v_push * S[0:max_depth - 2] + v_pop * S[2:max_depth]
            S = new_S
        for d in range(N):
            target = X[N - 1 - d]
            seen = X[N - 1] if d == 0 else X[N - d]
            v_push, v_pop = epsilon, 1 - epsilon
            new_S = np.zeros_like(S)
            err = np.zeros(2); err[seen] = 1.0
            readout = v_pop * S[0]
            new_S[0] = v_push * err + v_pop * S[1]
            new_S[1:max_depth - 1] = v_push * S[0:max_depth - 2] + v_pop * S[2:max_depth]
            S = new_S
            out[d] += readout[target] + 0.5 * (1.0 - readout.sum())
    return out / num_trials

def simulate_discrete_random_walk(N, epsilon, num_trials=8000):
    out = np.zeros(N)
    for _ in range(num_trials):
        stack = []
        X = rng.integers(0, 2, N)
        for t in range(N):
            if rng.random() < 1 - epsilon:
                stack.append(X[t])
            elif stack:
                stack.pop()
        for d in range(N):
            target = X[N - 1 - d]
            seen = X[N - 1] if d == 0 else X[N - d]
            if rng.random() < 1 - epsilon:
                o = stack.pop() if stack else rng.integers(0, 2)
            else:
                stack.append(seen)
                o = rng.integers(0, 2)
            out[d] += (o == target)
    return out / num_trials

def P_n(n, k, eps):
    if (n + k - 1) % 2 or k < 1 or k > n + 1:
        return 0.0
    m = (n + k - 1) // 2
    N = comb(n, m) - (comb(n, m + 1) if m + 1 <= n else 0)
    return N * (1 - eps) ** m * eps ** (n - m)

def retrieval(n, eps):
    return sum(P_n(n, k, eps) ** 2 for k in range(1, n + 2))

def empty_top(N, d, eps):
    """P(top empty at t_out | A_{t_i} = PUSH), t_i = N - d (1-indexed), t_out = N + d."""
    h = np.zeros(2 * N + 3); h[0] = 1.0
    t_i = N - d
    for t in range(1, N + 1):
        p_push = 1.0 if t == t_i else 1 - eps
        new = np.zeros_like(h)
        new[1:] += p_push * h[:-1]
        new[:-1] += (1 - p_push) * h[1:]
        new[0] += (1 - p_push) * h[0]
        h = new
    for _ in range(d):
        new = np.zeros_like(h)
        new[1:] += eps * h[:-1]
        new[:-1] += (1 - eps) * h[1:]
        new[0] += (1 - eps) * h[0]
        h = new
    return h[0]

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(here, '..', 'results', 'figures', 'constant_error'))
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    N, eps = 100, 0.08
    n = np.arange(N)                      # n = d = tau - t_i
    p = np.array([retrieval(k, eps) for k in n])
    exact = 0.5 + 0.5 * (1 - eps) ** 2 * p     # probability of the correct output
    soft = simulate_binary_differentiable_stack(N, eps, 500)
    mc = simulate_discrete_random_walk(N, eps, 8000)
    nn = n[1:]
    bound = np.clip(0.5 + 0.5 * ETA / np.sqrt(nn * eps * (1 - eps)), 0, 1)

    plt.figure(figsize=(8, 5))
    plt.plot(n, soft, 'r-', lw=2, alpha=0.8, label='differentiable stack')
    plt.plot(n, mc, 'g-', lw=1.5, label='randomised discrete stack (Monte Carlo)')
    plt.plot(n, exact, 'k--', lw=2, label='exact formula')
    plt.plot(nn, bound, 'b:', lw=2, label=r'$\frac{1}{2} + \frac{1}{2}\,\eta/\sqrt{n\epsilon(1-\epsilon)}$')
    plt.axhline(0.5, color='gray', alpha=0.4, label='random guessing')
    plt.xlabel(r'distance $n$')
    plt.ylabel('probability of the correct output')
    plt.ylim(0.4, 1.05); plt.xlim(0, N - 1)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()
    plt.savefig(os.path.join(out, 'stack_decay_exact_100_0.08.pdf'), bbox_inches='tight')

    e = np.array([empty_top(N, int(k), eps) for k in n])
    pi_top = 0.5 + 0.5 * p - 0.5 * e          # symbol match probability at the top
    np.savetxt(os.path.join(out, 'constant_error_numbers.csv'), np.c_[n, p, exact, soft, mc, e, pi_top],
               delimiter=',', header='n,p,exact_output,soft,mc,empty_top,pi_top', comments='')
    print('max |soft-exact| =', np.abs(soft - exact).max(), ' max |mc-exact| =', np.abs(mc - exact).max())
    for k in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(k, 'p=%.4f bound=%.4f empty=%.4g pi_top=%.4f' % (p[k], ETA / np.sqrt(k * eps * (1 - eps)), e[k], pi_top[k]))
    print('first n with pi_top < 1/2:', next((int(k) for k in n if pi_top[k] < 0.5), None))
