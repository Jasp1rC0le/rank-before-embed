"""Top-1 timing with a cheap, safe independent-interval baseline.

Same question, same vectors, same gather, randomized order. Include guard cost
and any required encoder fallback. Candidate norms are free for the baseline.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from benchmark import ABS_ERROR, RADIUS, LocalModel, certify
from xquad import workload


def independent(b, widths):
    best = int(np.argmax(b))
    lower = b[best] - widths[best]
    upper = b + widths
    upper[best] = -np.inf
    return best if lower > np.max(upper) + 1e-10 else None


def run(args):
    model = LocalModel(args.model_dir, args.threads)
    rows, _ = workload(args.dataset, model)
    for i in range(10):
        model.encode(rows[i][0])
    reports = []
    for weight in (0.15, 0.25, 0.35, 0.5):
        records = []
        rng = random.Random(113)
        for repeat in range(args.repeats):
            indices = list(range(len(rows)))
            rng.shuffle(indices)
            for ix in indices:
                text, lexical, vectors = rows[ix]
                b = (1-weight)*lexical
                widths = RADIUS*weight*np.linalg.norm(vectors.astype(float),axis=1)+ABS_ERROR

                def full():
                    return int(np.argmax(b + weight * (vectors @ model.encode(text)))), False

                def simple():
                    r = independent(b, widths)
                    return (r, True) if r is not None else full()

                def paired():
                    c = certify(b, vectors, weight=weight, k=1, radius=RADIUS,
                                score_error=ABS_ERROR)
                    return (c.indices[0], True) if c.indices is not None else full()

                methods = dict(full=full, independent=simple, paired=paired)
                sequence = list(methods)
                rng.shuffle(sequence)
                rec = {'index':ix,'repeat':repeat}
                for method in sequence:
                    fn = methods[method]
                    start = time.perf_counter_ns()
                    winner, skipped = fn()
                    ms = (time.perf_counter_ns()-start)/1e6
                    rec[method] = (winner, int(skipped), ms)
                if len({rec[k][0] for k in sequence}) != 1:
                    raise AssertionError(('ranking mismatch',weight,ix))
                records.append(rec)

        def summary(method):
            skips = sum(t[method][1] for t in records)
            ms = np.array([t[method][2] for t in records])
            return dict(count=len(ms), omitted=skips, mismatches=0,
                        mean_ms=round(float(ms.mean()),4),p95_ms=round(float(np.quantile(ms,.95)),4),
                        sum_ms=round(float(ms.sum()),4))
        d = {k:summary(k) for k in ('full','independent','paired')}
        d.update(weight=weight,
                 speedup_over_full=round(d['full']['sum_ms']/d['paired']['sum_ms'],4),
                 speedup_over_intervals=round(d['independent']['sum_ms']/d['paired']['sum_ms'],4))
        # Cluster time observations by question; never count repeats as new questions.
        costs = np.zeros((len(rows),3))
        for r in records:
            costs[r['index']] += [r[m][2] for m in ('full','independent','paired')]
        gen = np.random.default_rng(53)
        ratios = []
        for _ in range(2000):
            f, a, b = costs[gen.integers(len(rows),size=len(rows))].sum(axis=0)
            ratios.append([f/b,a/b])
        ranges = np.round(np.quantile(ratios,[.025,.975],axis=0).T,4)
        d['paired_question_bootstrap_95'] = dict(full=ranges[0].tolist(),
                                                  independent=ranges[1].tolist())
        print(weight, d['speedup_over_full'], d['speedup_over_intervals'],flush=True)
        reports.append(d)
    print('RESULT '+json.dumps(dict(questions=len(rows), repeats=args.repeats,
                                     threads=args.threads, comparisons=reports),
                               separators=(',',':')))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--repeats', type=int, default=2)
    run(p.parse_args())
