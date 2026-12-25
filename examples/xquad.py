"""Additional sentence-ranking stress test, using the Chinese XQuAD split.

This is an agreement benchmark against full hybrid scoring, not a QA metric.
No answer annotations or customer data are used. The dataset is not bundled.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata

import numpy as np
from benchmark import LocalModel, certify, rank, RADIUS, ABS_ERROR

CHECKSUM = "691d0b3359bc6b8faa8de931dfdfe21d50a65861ae348e32a0d1a0190b0c8835"


def grams(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return set(re.findall(r'(?=([\u3400-\u9fff]{2}))', text)) | set(
        re.findall(r'[a-z0-9]+', text))


def workload(path, model):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError('unexpected input revision')
    data = json.loads(raw)['data']
    cases = []
    sizes = Counter()
    for article in data:
        for para in article['paragraphs']:
            pieces = [p.strip() for p in re.split(r'[。？！!?]+', para['context']) if p.strip()]
            sizes[len(pieces)] += len(para['qas'])
            if len(pieces) < 2:
                continue
            vecs = np.stack([model.encode(p) for p in pieces])
            tokens = list(map(grams, pieces))
            for example in para['qas']:
                q = example['question']
                query = grams(q)
                overlap = np.array([len(t & query) / max(1, len(query)) for t in tokens])
                cases.append(('为这个句子生成表示以用于检索相关文章：' + q, overlap, vecs))
    return cases, sizes


def run(args):
    model = LocalModel(args.model_dir, args.threads)
    examples, counts = workload(args.dataset, model)
    for i in range(12):
        model.encode(examples[i][0])
    results = []
    for k, gap, weight in ((1,.20,.35), (3,.30,.35), (3,.30,.65), (1,.20,.15)):
        stats = Counter()
        elapsed = []
        repeats = []
        for n in range(args.repeats):
            indices = list(range(len(examples)))
            random.Random(709 + n).shuffle(indices)
            block = []
            for step, ix in enumerate(indices):
                text, overlap, vectors = examples[ix]
                base = (1 - weight) * overlap

                def full():
                    return rank(base + weight * (vectors @ model.encode(text)), k, gap)

                def guarded():
                    decision = certify(base, vectors, k=k, weight=weight, gap=gap,
                                       radius=RADIUS, score_error=ABS_ERROR)
                    if decision.indices is not None:
                        return decision.indices, True
                    return full(), False

                def timed(action):
                    start = time.perf_counter_ns()
                    r = action()
                    return r, (time.perf_counter_ns()-start)/1e6

                if (step + n) % 2:
                    truth, us = timed(full)
                    (result, success), gs = timed(guarded)
                else:
                    (result, success), gs = timed(guarded)
                    truth, us = timed(full)
                if result != truth:
                    raise AssertionError(('different ranked output', ix, k, gap, weight))
                interval_vectors = np.eye(len(vectors)) * np.sqrt(2) * RADIUS
                independent = certify(base, interval_vectors, k=k, weight=weight, gap=gap,
                                      radius=RADIUS, score_error=ABS_ERROR)
                stats['skipped'] += int(success)
                stats['independent_skipped'] += int(independent.indices is not None)
                stats['lexical_only_mismatches'] += int(rank(base,k,gap) != truth)
                block.append((us,gs))
            elapsed.extend(block)
            f, g = np.sum(block, axis=0)
            repeats.append(round(float(f/g),4))
        full_ms, guard_ms = np.array(elapsed).T
        report = dict(k=k,gap=gap,weight=weight,count=len(elapsed),mismatches=0,**stats,
                      elapsed_full_ms=round(float(full_ms.sum()),4),
                      elapsed_guarded_ms=round(float(guard_ms.sum()),4),
                      speedup=round(float(full_ms.sum()/guard_ms.sum()),4),
                      repeat_speedup=repeats,
                      mean_ms=np.round([full_ms.mean(),guard_ms.mean()],4).tolist(),
                      p95_ms=np.round(np.quantile(elapsed,.95,axis=0),4).tolist())
        results.append(report)
        print(k,weight,report['skipped'],report['count'],report['speedup'],flush=True)
    print('RESULT '+json.dumps(dict(questions=sum(counts.values()), size_histogram=counts,
             included=len(examples),threads=args.threads,repeats=args.repeats,workloads=results),
             separators=(',',':')))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--repeats', type=int, default=2)
    run(p.parse_args())
