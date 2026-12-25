# Rank Before Embed

[简体中文](README.zh-CN.md) · [Derivation](PROOF.md) · [Reproduce the measurements](BENCHMARKS.md)

**Can the query embedding still change the answer?** For a small, complete set of candidates, sometimes the answer is provably no. This NumPy function checks that before paying for an encoder call. It returns an ordered list of positions, or asks the caller to run the original ranking path.

On a CPU sentence-ranking experiment with Chinese XQuAD, this saved **680 of 1,152** query encodings per pass with a dense weight of 0.15. In a randomized three-way comparison, the measured ranking stage was **2.34×** faster than always encoding, and **1.75×** faster than a safe independent-interval test. At weight 0.50 it was **1.7% slower** than always encoding. These numbers measure a workload, not an intrinsic speedup of the embedding model.

An independent [macOS arm64 run](BENCHMARKS.md#independent-macos-run) measured **2.28×** against full scoring and **1.72×** against the independent guard at the same weight.

## See the difference

Two passages have base scores 0.60 and 0.48. The unknown query is a unit vector. A naive independent bound allows each dense contribution to move by ±0.35, far larger than the lead of 0.12.

Both passages are scored against the **same** query. If their document vectors are only 0.283 apart, the largest possible change to the *difference* is about 0.099. The leader cannot lose.

```python
from rank_before_embed import certify

near = [[1., 0.], [.96, .28]]
a = certify([.60, .48], near, weight=.35, k=1)
assert a.indices == (0,)

far = [[1., 0.], [0., 1.]]
b = certify([.60, .48], far, weight=.35, k=1)
assert b.indices is None
print(b.reason, b.challenge(far))  # top_k [-0.70710678  0.70710678]
```

The second example gives a geometric counterexample. A query pointing in that direction reverses the ranking. It need not correspond to a real text.

```sh
python -m pip install "numpy>=1.24"
python examples/demo.py
python -m unittest discover -s tests -v
```

Python 3.10+ is required. To use the module outside this checkout, install with `python -m pip install .`.

## Where it fits

Start with an already-authorized, **complete** set of candidates, for example every revision matching a support ticket. Assume

```text
score[i] = base[i] + weight * dot(document[i], query)
```

The base can include lexical scores, business-independent metadata or static priors. It must already include its own coefficient. Nothing may use the missing query vector to decide which candidates are eligible.

```python
def rank_or_encode(base, vectors, encode, original_ranker):
    decision = certify(base, vectors, weight=.35, k=3, gap=.20,
                       radius=1.001, score_error=.0002)
    if decision.indices is not None:
        return decision.indices
    return original_ranker(base, vectors, encode())
```

- `k` caps the length. `gap` optionally retains only scores at least `best - gap`. Leave it unset for ordinary top-k.
- `radius` must bound the actual query norm. `score_error` must bound the absolute deviation of **each final score** from the specified affine model. The example values are workload-specific.
- A certificate covers ordering, membership and the cutoff. It gives no actual similarity scores. If you need those scores, compute them.
- A failed certificate falls back to the full model. Do not return lexical order on failure.

After sorting the base scores, at most **n pair comparisons** suffice for n candidates. Each comparison needs the Euclidean distance between two document vectors. The decision is conservative near ties. [Why the inequalities work](PROOF.md).

## Measured limits

| Dense weight | Full CPU mean | Independent guard | Pair guard | Speedup vs full |
| ---: | ---: | ---: | ---: | ---: |
| 0.15 | 2.697 ms | 2.018 ms | 1.152 ms | 2.34× |
| 0.25 | 2.692 ms | 2.653 ms | 1.804 ms | 1.49× |
| 0.35 | 2.676 ms | 2.684 ms | 2.426 ms | 1.10× |
| 0.50 | 2.697 ms | 2.702 ms | 2.744 ms | 0.98× |

Same 1,152 multi-sentence questions, two passes, top-1, a local quantized BGE encoder. No output mismatches against full hybrid ranking. For top-3 with a score window, both tested XQuAD configurations fell back every time. Full results, per-mode counts and costs are in [BENCHMARKS.md](BENCHMARKS.md).

Use this only where an encoder call is expensive compared with reading and comparing the candidate vectors. It cannot certify an ANN shortlist, an unknown corpus, a nonlinear cross-encoder, access rights or the factual accuracy of an answer. There is no change to language model decoding.

## Files

- [rank_before_embed.py](rank_before_embed.py) contains the decision and counterexample functions.
- [tests/test_rank.py](tests/test_rank.py) contains exhaustive one-dimensional cases and randomized checks with score perturbations.
- [examples/](examples/) contains a minimal demonstration and offline benchmark scripts.
- [results/](results/) contains aggregate measurements. The repository contains no model weights, dataset text or user queries.
