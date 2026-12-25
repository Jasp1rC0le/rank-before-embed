"""Certify the ordered, score-windowed result of an additive hybrid ranker.

Only candidate positions are certified. Never use a certificate as a score.
The caller must supply a complete, permission-filtered candidate universe.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import operator

import numpy as np


@dataclass(frozen=True)
class Decision:
    """An invariant list, or an instruction to run the original dense path.

    pair=(a, b) tests score[a] - score[b] >= boundary (strict for exclusion).
    slack is the smallest nominal worst-case slack before numeric allowances.
    """
    indices: tuple | None
    reason: str
    pair: tuple | None = None
    boundary: float | None = None
    slack: float | None = None

    def challenge(self, vectors, radius=1.0):
        """Construct the direction minimizing the limiting inequality, if any."""
        if self.pair is None:
            return None
        x = np.asarray(vectors, dtype=np.float64)
        a, b = self.pair
        delta = x[b] - x[a]
        norm = np.linalg.norm(delta)
        if norm == 0 or not math.isfinite(norm):
            return None
        return delta * (radius / norm)


def certify(base, vectors, *, weight, k, gap=None, radius=1.0, score_error=0.0):
    """Test invariance for every unknown vector q with ||q||_2 <= radius.

    score[i] = base[i] + weight * dot(vectors[i], q), up to score_error
    for each row. Order high to low. Apply top k and optionally discard
    scores strictly below best - gap. The answer is a list of row indices.
    If any test is inconclusive, indices is None. Recompute with your exact
    baseline in that case. Invalid arguments are caller errors.

    Use a nonnegative weight and a bound on the *actual* query norm.
    Do not use for approximate candidate generation or score-dependent
    eligibility. The default score_error assumes mathematical real scores.
    """
    k = operator.index(k)
    if k < 0:
        raise ValueError("k must be nonnegative")
    w, radius, error = map(float, (weight, radius, score_error))
    gap = None if gap is None else float(gap)
    for arg in (w, radius, error, gap):
        if arg is not None and (not math.isfinite(arg) or arg < 0):
            raise ValueError("invalid bound, weight or gap")
    b = np.asarray(base, dtype=np.float64)
    x = np.asarray(vectors, dtype=np.float64)
    if b.ndim != 1 or x.ndim != 2 or len(b) != len(x) or not x.shape[1]:
        raise ValueError("expected (n,) and (n, d) with positive d")
    if not np.isfinite(b).all() or not np.isfinite(x).all():
        raise ValueError("scores and vectors must be finite")
    n, d = x.shape
    if n == 0 or k == 0:
        return Decision((), "empty")
    if n == 1:
        return Decision((0,), "singleton")
    # Bound the arithmetic in the certificate itself. Fail closed outside
    # this numerical envelope instead of letting an overflow choose a result.
    max_x = float(np.max(np.abs(x)))
    max_b = float(np.max(np.abs(b)))
    if max(max_b, max_x, w, radius, error, gap or 0) > 1e10 or d > 1_000_000:
        return Decision(None, "outside_numeric_envelope")
    order = np.argsort(-b, kind="stable")
    m = min(k, n)
    if gap is not None:
        m = int(np.count_nonzero(b[order[:m]] >= b[order[0]] - gap))
    head, tail = order[:m], order[m:]
    # Build the facets of this particular output, not every pairwise order.
    constraints = [(int(a), int(c), 0.0, "order")
                   for a, c in zip(head, head[1:])]
    if gap is not None and m > 1:
        constraints.append((int(head[-1]), int(head[0]), -gap, "retain"))
    if m < k and gap is not None:
        constraints.extend((int(head[0]), int(t), gap, "exclude") for t in tail)
    else:
        constraints.extend((int(head[-1]), int(t), 0.0, "top_k") for t in tail)
    # Each inequality has one shared unknown q. Separate intervals would
    # replace ||x_i - x_j|| by ||x_i|| + ||x_j|| and lose that correlation.
    i, j, cutoff, _ = zip(*constraints)
    i = np.asarray(i)
    j = np.asarray(j)
    spread = np.linalg.norm(x[i] - x[j], axis=1)
    slack = (b[i] - b[j]) - cutoff - (w * radius) * spread
    critical = int(np.argmin(slack))
    a, c, boundary, why = constraints[critical]
    margin = float(slack[critical])
    # Conservative absolute floor for FP64 subtraction, norm and comparisons.
    scale = max(1., 2 * max_b, gap or 0., 2 * w * radius * math.sqrt(d) * max_x)
    guard = 32 * (d + 8) * np.finfo(np.float64).eps * scale
    guard += 2 * error
    if margin > guard:
        return Decision(tuple(map(int, head)), "certified", (a, c), boundary, margin)
    return Decision(None, why if margin < -guard else "borderline",
                    (a, c), boundary, margin)
