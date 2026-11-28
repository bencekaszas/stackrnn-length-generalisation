"""The three tasks (pure NumPy): sequence reversal, Dyck-2 and stack manipulation.

Every task generates training batches and evaluation inputs from an explicit
numpy Generator, so every run is reproducible from its seed. The model reads the
input, then the delimiter '=', and from '=' on predicts the output with the
correct outputs fed back (next-token prediction); the loss covers the predictions
from '=' up to and including EOS.

For evaluation inputs every task also returns the *reference* stack actions of a
pushdown automaton that solves it. Codes: 0 NOOP, 1 PUSH_0, 2 PUSH_1, 3 POP, and
-1 (EXCLUDE) for steps at which the stack is empty and nothing is read.
"""
import numpy as np

ACT_NOOP, ACT_PUSH_0, ACT_PUSH_1, ACT_POP = 0, 1, 2, 3
EXCLUDE = -1


class Reversal:
    name = 'reversal'
    PAD, B0, B1, EQ, EOS = 0, 1, 2, 3, 4
    vocab_size = 5
    stack_vocab = 3
    depth = 600
    affine_states = 2
    train_max_len = 60
    eval_lengths = [10, 20, 40, 60, 100, 200, 300, 400, 500]
    record_lengths = [60, 100, 200, 300, 400, 500]

    @staticmethod
    def n_eval(L):
        return 100 if L <= 100 else 50

    def train_batch(self, rng, batch_size):
        """An upper bound M ~ U{10, ..., 60} per batch, and lengths ~ U{1, ..., M} with uniform bits."""
        max_len = int(rng.integers(10, self.train_max_len + 1))
        total_len = 2 * max_len + 2
        inputs = np.full((batch_size, total_len), self.PAD, dtype=np.int32)
        targets = np.full((batch_size, total_len), self.PAD, dtype=np.int32)
        mask = np.zeros((batch_size, total_len), dtype=np.float32)
        lengths = rng.integers(1, max_len + 1, size=batch_size)
        for i, L in enumerate(lengths):
            bits = rng.integers(self.B0, self.B1 + 1, size=L)
            full = np.concatenate([bits, [self.EQ], bits[::-1], [self.EOS]])
            inputs[i, :len(full) - 1] = full[:-1]
            targets[i, :len(full) - 1] = full[1:]
            mask[i, L:L + L + 1] = 1.0  # predictions from '=' up to EOS
        return inputs, targets, mask

    def eval_examples(self, rng, L, n):
        """Prompts (n, L) and expected outputs (reversed bits + EOS)."""
        bits = rng.integers(self.B0, self.B1 + 1, size=(n, L)).astype(np.int32)
        expected = [np.concatenate([b[::-1], [self.EOS]]).astype(np.int32) for b in bits]
        return bits, expected

    def teacher_forced(self, prompt, expected):
        """Input sequence with the correct outputs fed back, its next-token
        targets, the reference actions and the index of the delimiter step."""
        L = len(prompt)
        seq = np.concatenate([prompt, [self.EQ], expected[:-1]]).astype(np.int32)  # length 2L+1
        targets = np.concatenate([seq[1:], [self.EOS]]).astype(np.int32)
        ref = np.full(len(seq), EXCLUDE, dtype=np.int32)
        ref[:L] = np.where(prompt == self.B0, ACT_PUSH_0, ACT_PUSH_1)
        ref[L:2 * L] = ACT_POP
        return seq, targets, ref, L


class Dyck2:
    name = 'dyck2'
    PAD, OPEN1, CLOSE1, OPEN2, CLOSE2, EQ, EOS = 0, 1, 2, 3, 4, 5, 6
    vocab_size = 7
    stack_vocab = 3
    depth = 300
    affine_states = 1
    train_max_len = 60
    eval_lengths = [20, 40, 60, 100, 200, 300, 400, 500]
    record_lengths = [60, 100, 200, 300, 400, 500]

    @staticmethod
    def n_eval(L):
        return 50

    def dyck_string(self, rng, length, max_depth=None):
        """A random prefix (open w.p. 1/2, each type w.p. 1/2; forced open on an
        empty stack, forced close at max_depth = depth - 10 unclosed brackets)."""
        if max_depth is None:
            max_depth = self.depth - 10
        prefix, acts, stack = [], [], []
        close_of = {self.OPEN1: self.CLOSE1, self.OPEN2: self.CLOSE2}
        for _ in range(length):
            if len(stack) == 0 or (len(stack) < max_depth and rng.random() > 0.5):
                tok = self.OPEN1 if rng.random() > 0.5 else self.OPEN2
                prefix.append(tok)
                acts.append(ACT_PUSH_0 if tok == self.OPEN1 else ACT_PUSH_1)
                stack.append(tok)
            else:
                prefix.append(close_of[stack.pop()])
                acts.append(ACT_POP)
        suffix = [close_of[t] for t in reversed(stack)]
        return prefix, suffix, acts

    def train_batch(self, rng, batch_size):
        """A prefix length ~ U{10, ..., 60} per batch."""
        length = int(rng.integers(10, self.train_max_len + 1))
        total_len = 2 * length + 2
        inputs = np.full((batch_size, total_len), self.PAD, dtype=np.int32)
        targets = np.full((batch_size, total_len), self.PAD, dtype=np.int32)
        mask = np.zeros((batch_size, total_len), dtype=np.float32)
        for i in range(batch_size):
            prefix, suffix, _ = self.dyck_string(rng, length)
            full = prefix + [self.EQ] + suffix + [self.EOS]
            P, S = len(prefix), len(suffix)
            inputs[i, :len(full)] = full
            targets[i, :len(full) - 1] = full[1:]
            mask[i, P:P + S + 1] = 1.0  # predictions from '=' (first closing bracket) up to EOS
        return inputs, targets, mask

    def eval_examples(self, rng, L, n):
        prompts, expected = [], []
        for _ in range(n):
            prefix, suffix, _ = self.dyck_string(rng, L)
            prompts.append(prefix)
            expected.append(np.array(suffix + [self.EOS], dtype=np.int32))
        return np.array(prompts, dtype=np.int32), expected

    def teacher_forced(self, prompt, expected):
        P = len(prompt)
        suffix = list(expected[:-1])
        seq = np.array(list(prompt) + [self.EQ] + suffix, dtype=np.int32)
        targets = np.concatenate([seq[1:], [self.EOS]]).astype(np.int32)
        ref = np.full(len(seq), EXCLUDE, dtype=np.int32)
        depth = 0
        for s, tok in enumerate(prompt):
            if tok in (self.OPEN1, self.OPEN2):
                ref[s] = ACT_PUSH_0 if tok == self.OPEN1 else ACT_PUSH_1
                depth += 1
            else:
                ref[s] = ACT_POP
                depth -= 1
        for s in range(P, len(seq)):  # '=' and the fed-back closing brackets
            if depth > 0:
                ref[s] = ACT_POP
                depth -= 1
        return seq, targets, ref, P


class StackManipulation:
    """Stack manipulation (Deletang et al., 2023, Appendix A.3).

    The input is a binary string, the initial content of a stack given bottom to
    top, followed by instructions POP, PUSH 0, PUSH 1; the output is the final
    stack, top to bottom, then EOS. A POP on an empty stack is ignored. For an
    input of length l, the initial stack has length k ~ U{1, ..., l - 1} with
    uniform bits, and the l - k instructions are uniform. The output bits use the
    same tokens as the bits of the initial stack.

    Reference actions: a bit of the initial stack or a PUSH c pushes its symbol,
    a POP pops (EXCLUDE when the stack is empty), and '=' and every fed-back
    output bit pop while the stack is not empty.
    """
    name = 'stack_manipulation'
    PAD, B0, B1, POP, PUSH0, PUSH1, EQ, EOS = 0, 1, 2, 3, 4, 5, 6, 7
    vocab_size = 8
    stack_vocab = 3
    depth = 600
    affine_states = 2
    train_max_len = 60
    eval_lengths = [10, 20, 40, 60, 100, 200, 300, 400, 500]
    record_lengths = [60, 100, 200, 300, 400, 500]

    @staticmethod
    def n_eval(L):
        return 100 if L <= 100 else 50

    def sample(self, rng, length):
        """Input of the given length and the final stack, top to bottom."""
        k = int(rng.integers(1, length)) if length > 1 else 1
        stack = list(rng.integers(self.B0, self.B1 + 1, size=k))
        actions = list(rng.integers(self.POP, self.PUSH1 + 1, size=length - k))
        final = list(stack)
        for a in actions:
            if a == self.POP:
                if final:
                    final.pop()
            else:
                final.append(self.B0 if a == self.PUSH0 else self.B1)
        return np.array(stack + actions, dtype=np.int32), np.array(final[::-1], dtype=np.int32)

    def train_batch(self, rng, batch_size):
        """Input length l ~ U{10, ..., 60} per batch, as for Dyck-2."""
        length = int(rng.integers(10, self.train_max_len + 1))
        total_len = 2 * length + 2
        inputs = np.full((batch_size, total_len), self.PAD, dtype=np.int32)
        targets = np.full((batch_size, total_len), self.PAD, dtype=np.int32)
        mask = np.zeros((batch_size, total_len), dtype=np.float32)
        for i in range(batch_size):
            prompt, final = self.sample(rng, length)
            full = np.concatenate([prompt, [self.EQ], final, [self.EOS]])
            inputs[i, :len(full) - 1] = full[:-1]
            targets[i, :len(full) - 1] = full[1:]
            mask[i, length:length + len(final) + 1] = 1.0  # predictions from '=' up to EOS
        return inputs, targets, mask

    def eval_examples(self, rng, L, n):
        """Prompts (n, L) and expected outputs (final stack top to bottom + EOS)."""
        prompts, expected = [], []
        for _ in range(n):
            prompt, final = self.sample(rng, L)
            prompts.append(prompt)
            expected.append(np.concatenate([final, [self.EOS]]).astype(np.int32))
        return np.array(prompts, dtype=np.int32), expected

    def teacher_forced(self, prompt, expected):
        P = len(prompt)
        seq = np.concatenate([prompt, [self.EQ], expected[:-1]]).astype(np.int32)
        targets = np.concatenate([seq[1:], [self.EOS]]).astype(np.int32)
        ref = np.full(len(seq), EXCLUDE, dtype=np.int32)
        depth = 0
        for s, tok in enumerate(prompt):
            if tok in (self.B0, self.PUSH0):
                ref[s], depth = ACT_PUSH_0, depth + 1
            elif tok in (self.B1, self.PUSH1):
                ref[s], depth = ACT_PUSH_1, depth + 1
            elif depth > 0:  # POP on a non-empty stack
                ref[s], depth = ACT_POP, depth - 1
        for s in range(P, len(seq)):  # '=' and the fed-back output bits
            if depth > 0:
                ref[s], depth = ACT_POP, depth - 1
        return seq, targets, ref, P


TASKS = {'reversal': Reversal, 'dyck2': Dyck2, 'stack_manipulation': StackManipulation}
