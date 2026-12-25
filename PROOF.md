# When an ordered hybrid result is invariant

## Problem

There are $n$ already-eligible documents. Each has a known base $b_i$ and a known document vector $x_i$. A single uncomputed query vector $q$ satisfies $\|q\|_2\le R$. Fix a nonnegative weight $w$.

$$
s_i(q)= b_i + w\,x_i^\top q.
$$

Sort by descending score, take up to $k$ rows, and optionally keep only those at most $g$ below the best, including equality. The output is an **ordered list of indices**. Stable ties use input order.

Compute the tentative list $h_1,\ldots,h_m$ at $q=0$. The zero vector is a device for choosing a candidate answer. A guarantee over the whole ball also holds for a unit sphere inside it.

## A single comparison

Write each required comparison as $s_i-s_j\ge c$ or its strict version. Its worst-case slack over the ball is

$$
L(i,j,c)=b_i-b_j-c-wR\|x_i-x_j\|_2.
$$

The lower bound follows from Cauchy–Schwarz. It is attained at $q=R(x_j-x_i)/\|x_j-x_i\|$ when the vectors differ. For identical vectors the difference is constant.

This is often tighter than a separate upper and lower interval for each document. Those independent bounds use $wR(\|x_i\|+\|x_j\|)$, which assumes each document can see a different adversarial query.

## Enough comparisons for the entire output

If $k=0$ or $n=0$, the answer is empty. If there is only one row and $k>0$, it always wins. For other cases check the following comparisons.

| Requirement | Inequality | Number |
| --- | --- | ---: |
| Order within the returned list | $s_{h_t}\ge s_{h_{t+1}}$ for adjacent rows | $m-1$ |
| Keep the weakest returned row, if a finite window applies and $m>1$ | $s_{h_m}-s_{h_1}\ge -g$ | at most 1 |
| If the list is full | $s_{h_m}\ge s_j$ for each outside row $j$ | $n-m$ |
| If the window shortened the list | $s_{h_1}-s_j>g$ for each outside row $j$ | $n-m$ |

Only one of the last two lines is needed. Use a strict order inequality if the other row wins an exact tie. At most $n$ comparisons are needed. The code conservatively declines every limiting near-tie, including some invariant ones.

**Sufficiency.** The first line keeps the selected order. Under that order the second line keeps every selected row in the window. With $m=k$, the weakest winner beats every outsider. With $m<k$, any outsider must be strictly outside the window. These conditions give precisely the tentative output.

**Necessity in real arithmetic.** If the same ordered list is returned everywhere in the ball, each applicable comparison must hold everywhere. A strictly negative minimum slack for a required inequality gives an explicit query that invalidates that output. For the strict exclusion test, zero slack also violates the inequality. A direction that invalidates one required comparison suffices even when it changes other comparisons.

For strictly positive slacks the result is invariant. A reported counterexample lives in the mathematical ball. A text encoder may not reach that vector. Fallback is always safe and can be conservative.

## Numerical contract

The proof above uses exact real numbers. The implementation works in float64 on the arrays supplied to it. The caller provides an absolute error allowance $\epsilon$ per final score. Each pair loses up to $2\epsilon$ of slack. The implementation also adds an engineering safety margin for its own arithmetic and refuses inputs beyond a documented numeric envelope in the source. This is not an interval-arithmetic proof for arbitrary hardware.

For the CPU experiment, queries and stored vectors are normalized float32 arrays of length 512. Both are checked against 1.001 in float64. With the ordinary float32 round-to-nearest dot product model a deliberately loose forward-error factor is $\gamma_{1024}=1024u/(1-1024u)$ with $u=2^{-24}$. The sum of absolute products is at most the product of the norms. The experiment reserves 0.0002 **per score** for dot-product and final-score rounding, for weights at most 1 and bases in the unit interval.

Re-establish the bounds for a different kernel, reduced precision, quantization, clipping, stochastic scoring or fused normalization. Query normalization is an external contract. A skipped encoder cannot check its own output. Do not apply this method when that contract is unknown or an encoder failure must be surfaced.

## Complexity and scope

The implementation sorts the known base in $O(n\log n)$, then checks $O(n)$ pairs of $d$-dimensional vectors in $O(nd)$ time. Its NumPy implementation materializes up to $O(nd)$ temporary values. It is designed for small fixed candidate sets. It does not solve approximate candidate generation, predict which query will arrive, or change the semantics of an existing ranker.

## Related work

- [Exact and/or Fast Nearest Neighbors](https://matthewfl.com/papers/mfl.durme.nearest-neighbors-with-certificates.pdf) uses geometric certificates for nearest-neighbor search with a known query.
- [Exact Adaptive Hybrid Retrieval Without Fixed Top-L Cutoffs](https://arxiv.org/abs/2608.07152) studies exact ordered retrieval with weighted reciprocal rank fusion and adaptive depths.
- [Lexically-Accelerated Dense Retrieval](https://eprints.gla.ac.uk/296333/2/296333.pdf) explores using lexical candidates to reduce dense retrieval work.

Here the unknown is the query embedding itself. The contribution of this implementation is the decision procedure for an ordered prefix with an optional relative window, a witness for unstable comparisons and the evaluation of whether an encoder call can be skipped. The inequality is standard. No claim of priority is made.
