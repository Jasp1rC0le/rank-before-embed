import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rank_before_embed import certify


def reference(b, x, q, w, k, gap, noise=0):
    s = np.asarray(b) + w * (x @ q) + noise
    rows = np.argsort(-s, kind="stable")[:k]
    return tuple(int(i) for i in rows if gap is None or s[i] >= s[rows[0]] - gap)


class Bound(unittest.TestCase):
    def test_empty_single_and_zero_k(self):
        self.assertEqual(certify([], np.empty((0, 2)), weight=1, k=3).indices, ())
        self.assertEqual(certify([1], [[1]], weight=9, k=2).indices, (0,))
        self.assertEqual(certify([1, 0], [[1], [1]], weight=9, k=0).indices, ())

    def test_order_and_radius(self):
        x = np.eye(2)
        self.assertIsNone(certify([.7, .6], x, weight=.2, k=2).indices)
        self.assertEqual(certify([.7, .6], x, weight=.2, k=2,
                                radius=.25).indices, (0, 1))

    def test_independent_intervals_are_loose(self):
        x = np.array([[1, 0], [.99995, .01], [.9998, -.02]])
        decision = certify([.4, .3, .1], x, weight=.5, k=3, gap=.16)
        self.assertEqual(decision.indices, (0, 1))
        self.assertGreater(decision.slack, 0)

    def test_challenges_change_the_answer(self):
        x = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
        cases = [
            ([.9, .5, .49], 2, None, "top_k", .12),
            ([.9, .5, .49], 3, None, "order", .12),
            ([.9, .89, .81], 3, .1, "retain", .02),
            ([.9, .89, .79], 3, .1, "exclude", .02),
        ]
        for b, k, gap, why, w in cases:
            decision = certify(b, x, weight=w, k=k, gap=gap)
            self.assertIsNone(decision.indices)
            self.assertEqual(decision.reason, why)
            q = decision.challenge(x)
            self.assertAlmostEqual(np.linalg.norm(q), 1)
            self.assertNotEqual(reference(b, x, q, w, k, gap),
                                reference(b, x, np.zeros(2), w, k, gap))

    def test_gap_and_ties(self):
        x = np.zeros((3, 1))
        for b in [[1, .5, .5], [1, 1, .5]]:
            self.assertIsNone(certify(b, x, weight=.1, k=2).indices)
        self.assertIsNone(certify([1, .5, .4], x, weight=.1, k=3, gap=.5).indices)
        self.assertEqual(certify([1, .5, .5], x, weight=.1, k=1).indices, (0,))
        self.assertEqual(certify([.5, .3, 1], x, weight=.2, k=5, gap=0).indices, (2,))

    def test_numerical_inputs(self):
        x = np.array([[1.], [1.]])
        self.assertIsNone(certify([1, .9999999], x, weight=.3, k=1,
                                  score_error=1e-6).indices)
        with self.assertRaises(ValueError):
            certify([0., np.nan], x, weight=.2, k=1)
        with self.assertRaises(ValueError):
            certify([1., 2.], x, weight=.2, k=1, gap=-1)
        with self.assertRaises(ValueError):
            certify([0.], x, weight=.2, k=1)
        with self.assertRaises(ValueError):
            certify([0., 1.], x, weight=math.inf, k=1)
        with self.assertRaises(ValueError):
            certify([0., 1.], [[1], [np.inf]], weight=.1, k=1)
        self.assertIsNone(certify([1e100, 2.], x, weight=.2, k=1).indices)

    def test_1d_exhaustive(self):
        # In one dimension every inequality is linear over [-r,r].
        from itertools import product
        for b in product([.05, .43, .91], repeat=3):
            for v in product([-1., .35, 1.], repeat=3):
                x = np.asarray(v).reshape(3, 1)
                for k, gap in [(1, None), (2, .46), (4, .39)]:
                    dec = certify(b, x, weight=.23, k=k, gap=gap)
                    ends = [reference(b, x, np.array([q]), .23, k, gap)
                            for q in (-1., 0., 1.)]
                    if dec.indices is not None:
                        self.assertEqual({dec.indices}, set(ends))
                    elif dec.reason != 'borderline':
                        self.assertGreater(len(set(ends)), 1)

    def test_random_spherical_queries_and_rounding(self):
        rng = np.random.default_rng(91346)
        hits = witnesses = 0
        for trial in range(1200):
            n, d = int(rng.integers(2, 11)), int(rng.choice([2, 5, 16, 128]))
            x = rng.normal(size=(n, d))
            x += rng.normal(size=d) * rng.choice([0, 1, 4, 50])
            x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
            b = rng.uniform(-1, 1, n)
            k = int(rng.integers(1, n+3))
            gap = None if trial % 3 == 0 else rng.uniform(0, 1)
            w, r = rng.uniform(.01, .8), rng.uniform(.1, 2)
            err = 1e-5
            dec = certify(b, x, weight=w, k=k, gap=gap, radius=r, score_error=err)
            if dec.indices is not None:
                hits += 1
                for _ in range(20):
                    q = rng.normal(size=d)
                    q *= r / np.linalg.norm(q)
                    self.assertEqual(dec.indices, reference(b, x, q, w, k, gap,
                                     rng.uniform(-err, err, n)))
            elif dec.reason != "borderline":
                witnesses += 1
                q = dec.challenge(x, radius=r)
                self.assertNotEqual(reference(b, x, q, w, k, gap),
                                    reference(b, x, np.zeros(d), w, k, gap))
        self.assertGreater(hits, 100)
        self.assertGreater(witnesses, 100)


if __name__ == "__main__":
    unittest.main()
