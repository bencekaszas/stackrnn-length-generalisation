"""Sequence reversal with a constant action error (Section 5): the probability of the
correct output against the distance n = tau - t_i, for |Gamma| = 2, tau = 100, eps = 0.08.

The controller pushes with probability 1 - eps for t <= tau and pops with probability
1 - eps for t > tau, whatever it reads; a push in the output phase at step s pushes
xi_{2 tau + 1 - s}. The output for token t_i is the popped symbol if the action after
t_out = tau + n is POP and the stack is not empty, and a uniform guess otherwise.

    red    differentiable stack, averaged over --inputs random inputs: the popped mass
           (1 - eps) S_tout[1] takes the place of the popped symbol, and the remaining
           probability is spread uniformly over Gamma
    green  Monte Carlo estimate with the randomised discrete stack (--samples samples)
    black  the exact value 1/|Gamma| + (1 - 1/|Gamma|) (1 - eps)^2 p, with p = sum_k P_n(k)^2
    blue   the bound 1/2 + 1/2 eta / sqrt(n eps (1 - eps))

Pure NumPy.  python figure_constant_error.py [--out ../results/figures/constant_error]
"""
import argparse
import os
from math import comb

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_x = np.linspace(1e-6, 5, 500_001)
ETA = float(np.max(np.sqrt(_x) * np.exp(-_x) * np.i0(_x)))    # ~0.4688


def retrieval_exact(n, eps):
    """p = sum_k P_n(k)^2, with P_n(k) from the ballot numbers."""
    total = 0.0
    for k in range(1, n + 2):
        if (n + k - 1) % 2:
            continue
        j = (n + k - 1) // 2
        paths = comb(n, j) - (comb(n, j + 1) if j + 1 <= n else 0)
        total += (paths * (1 - eps) ** j * eps ** (n - j)) ** 2
    return total


def differentiable(tau, eps, n_inputs, rng, G=2):
    T, D = 2 * tau, 2 * tau + 2
    ns = np.arange(1, tau)
    acc = np.zeros(len(ns))
    for _ in range(n_inputs):
        xi = rng.integers(0, G, tau)
        values = np.concatenate([xi, xi[::-1]])        # an output-phase push at step s pushes xi_{2 tau + 1 - s}
        S = np.zeros((D, G + 1))
        S[:, G] = 1.0                                   # index G is the empty symbol
        tops = [None] * (T + 1)
        for s in range(1, T + 1):
            a_push = 1 - eps if s <= tau else eps
            v = np.zeros(G + 1)
            v[values[s - 1]] = 1.0
            new = np.empty_like(S)
            new[0] = a_push * v + (1 - a_push) * S[1]
            new[1:-1] = a_push * S[:-2] + (1 - a_push) * S[2:]
            new[-1] = a_push * S[-2] + (1 - a_push) * np.eye(G + 1)[G]
            S = new
            tops[s] = S[0].copy()
        for k, n in enumerate(ns):
            top = tops[tau + n]
            acc[k] += (1 - eps) * top[xi[tau - n - 1]] + (1 - (1 - eps) * top[:G].sum()) / G
    return acc / n_inputs


def monte_carlo(tau, eps, n_samples, rng, G=2):
    T = 2 * tau
    ns = np.arange(1, tau)
    acc = np.zeros(len(ns))
    for _ in range(n_samples):
        xi = rng.integers(0, G, tau)
        values = np.concatenate([xi, xi[::-1]])
        u = rng.random(T)
        push = np.where(np.arange(1, T + 1) <= tau, u < 1 - eps, u < eps)
        stack, top = [], [None] * (T + 1)
        for s in range(1, T + 1):
            if push[s - 1]:
                stack.append(values[s - 1])
            elif stack:
                stack.pop()
            top[s] = stack[-1] if stack else None
        for k, n in enumerate(ns):
            t_out = tau + n
            if not push[t_out] and top[t_out] is not None:      # the action at step t_out + 1 is POP
                out = top[t_out]
            else:
                out = rng.integers(0, G)
            acc[k] += out == xi[tau - n - 1]
    return acc / n_samples


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau', type=int, default=100)
    ap.add_argument('--eps', type=float, default=0.08)
    ap.add_argument('--inputs', type=int, default=500)
    ap.add_argument('--samples', type=int, default=8000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results', 'figures', 'constant_error'))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    tau, eps = args.tau, args.eps
    ns = np.arange(1, tau)
    exact = np.array([0.5 + 0.5 * (1 - eps) ** 2 * retrieval_exact(int(n), eps) for n in ns])
    red = differentiable(tau, eps, args.inputs, rng)
    green = monte_carlo(tau, eps, args.samples, rng)
    bound = 0.5 + 0.5 * ETA / np.sqrt(ns * eps * (1 - eps))

    os.makedirs(args.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ns, red, color='red', lw=1.5, label=f'Differentiable stack ({args.inputs} inputs)')
    ax.plot(ns, green, color='green', lw=1.5, label=f'Randomised discrete stack ({args.samples} samples)')
    ax.plot(ns, exact, color='black', lw=1.5, label='Exact value')
    ax.plot(ns, np.minimum(bound, 1.0), 'b:', lw=2, label=r'Bound $\frac{1}{2} + \frac{1}{2}\,\eta/\sqrt{n\epsilon(1-\epsilon)}$')
    ax.axhline(0.5, color='gray', lw=1, ls='--')
    ax.set_xlabel('Distance $n$')
    ax.set_ylabel('Probability of the correct output')
    ax.set_ylim(0.45, 1.02)
    ax.legend()
    name = f'stack_decay_exact_{tau}_{eps}'
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(args.out, f'{name}.{ext}'), bbox_inches='tight', dpi=200)
    print(f'wrote {name} to {args.out}')
    print(f'largest |red - exact| {np.abs(red - exact).max():.4f}, |green - exact| {np.abs(green - exact).max():.4f}, '
          f'|red - green| {np.abs(red - green).max():.4f}; exact below the bound for every n: {bool(np.all(exact <= bound))}')


if __name__ == '__main__':
    main()
