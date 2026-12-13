import itertools
import unittest
from collections import Counter

import numpy as np
import TEntroPy as te


def reference_te(X, Y, lag):
    """Independent empirical TE estimator: Y -> X."""

    T = len(X) - lag

    triples = Counter()
    forward = Counter()
    xy = Counter()
    present = Counter()

    for t in range(T):
        a = int(X[t + lag])
        b = int(X[t])
        c = int(Y[t])

        triples[a, b, c] += 1
        forward[a, b] += 1
        xy[b, c] += 1
        present[b] += 1

    raw = 0.0

    for (a, b, c), count in triples.items():
        raw += (count / T) * np.log2(
            (count * present[b]) /
            (forward[a, b] * xy[b, c])
        )

    maximal = 0.0

    for (a, b), count in forward.items():
        maximal -= (count / T) * np.log2(
            count / present[b]
        )

    return raw, maximal


def optimized_te(X, Y, B, lag):
    triples = np.array(list(itertools.product(
        range(B), repeat=3
    )))

    pairs = np.array(list(itertools.product(
        range(B), repeat=2
    )))

    uniq = np.arange(B)

    probs = te.get_probabilities(
        X, Y, triples, pairs, uniq, lag
    )

    raw = te.get_transfer_entropy(
        triples, pairs, uniq, *probs
    )

    maximal = te.get_maximal_TE(
        pairs, uniq, probs[1], probs[3]
    )

    return raw, maximal, probs


class TestDiscreteTE(unittest.TestCase):

    def test_reference_equivalence(self):

        rng = np.random.default_rng(42)
        T = 787

        for B in [3, 5, 10, 20, 55]:

            X = rng.integers(0, B, T)
            Y = rng.integers(0, B, T)

            delayed = np.roll(X, 1)
            delayed[0] = 0

            constant = np.zeros(T, dtype=np.int64)

            persistent = np.zeros(T, dtype=np.int64)

            for t in range(1, T):
                if rng.random() < 0.95:
                    persistent[t] = persistent[t-1]
                else:
                    persistent[t] = rng.integers(0, B)

            cases = {
                "independent": (X, Y),
                "directional": (X, delayed),
                "identical": (X, X),
                "constant_target": (constant, X),
                "constant_source": (X, constant),
                "both_constant": (constant, constant),
                "persistent": (
                    persistent,
                    np.roll(persistent, 1)
                ),
                "sparse": (
                    rng.choice([0, B-1], T),
                    rng.choice([0, B-1], T)
                )
            }

            for name, (x, y) in cases.items():
                for lag in [1, 2, 5]:
                    with self.subTest(
                        bins=B, case=name, lag=lag
                    ):
                        expected = reference_te(
                            x, y, lag
                        )

                        raw, maximal, probs = optimized_te(
                            x, y, B, lag
                        )

                        np.testing.assert_allclose(
                            [raw, maximal],
                            expected,
                            rtol=1e-10,
                            atol=1e-12
                        )

                        for p in probs:
                            self.assertAlmostEqual(
                                p.sum(), 1.0, places=12
                            )

    def test_directionality(self):

        rng = np.random.default_rng(42)
        source = rng.integers(0, 3, 5000)

        target = np.roll(source, 1)
        target[0] = 0

        forward, _, _ = optimized_te(
            target, source, 3, 1
        )

        reverse, _, _ = optimized_te(
            source, target, 3, 1
        )

        self.assertGreater(forward, reverse)

    def test_constant_target(self):

        X = np.zeros(100, dtype=np.int64)
        Y = np.arange(100) % 3

        raw, maximal, _ = optimized_te(X, Y, 3, 1)

        self.assertAlmostEqual(raw, 0.0)
        self.assertAlmostEqual(maximal, 0.0)


if __name__ == "__main__":
    unittest.main()
