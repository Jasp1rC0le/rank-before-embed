"""Try a certified answer, a fallback and a concrete counterexample."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rank_before_embed import certify


def show(base, docs):
    result = certify(base, docs, weight=.35, k=1)
    if result.indices is not None:
        print('Guaranteed winner:', result.indices[0], 'without running an encoder')
        return
    print('Need the query. Constraint:', result.reason)
    q = result.challenge(docs)
    if q is not None:
        scores = np.array(base) + .35 * (np.array(docs) @ q)
        print('An admissible direction:', np.round(q, 5))
        print('Winner at zero:', np.argmax(base), 'winner in this direction:', np.argmax(scores))


if __name__ == '__main__':
    show([.60, .48], [[1., 0.], [.96, .28]])
    show([.60, .48], [[1., 0.], [0., 1.]])
