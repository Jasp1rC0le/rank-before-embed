"""Paired, offline benchmark. All snippets are generated fictional support notes.

Requires local public BGE assets. Nothing here fetches a model or queries a server.
"""
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rank_before_embed import certify

FILES = {
    'model_quantized.onnx': '15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc',
    'tokenizer.json': '48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26',
}
TOPICS = ('蓝牙', '耳机', '音箱', '麦克风', '路由器', '相机', '键盘', '显示器')
ACTIONS = ('安装', '设置', '重置', '断开', '重启', '更换', '维护', '升级')
PARTS = ('步骤', '记录', '说明', '检查', '版本', '条件', '操作', '建议')
TEMPLATES = (
    '{id} 上的{topic}{action}{part}，操作前先检查设备状态。详情参见操作手册，完成后请核对指示灯。',
    '查看{id} 的{topic}设置。在{action}页面选择设备，然后打开{part}。',
    '{id}：{topic}没有响应。请查阅{action}{part}并记录错误提示。',
    '{id} {action}{topic}时遇到疑问，先阅读{part}，然后返回帮助页。',
)
RADIUS = 1.001
ABS_ERROR = 0.0002


class LocalModel:
    def __init__(self, root, threads):
        for name, expected in FILES.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError('unexpected model file: ' + name)
        self.tok = Tokenizer.from_file(str(root / 'tokenizer.json'))
        if not hasattr(self.tok, 'encode') and hasattr(self.tok, 'compile'):
            self.tok = self.tok.compile()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.net = ort.InferenceSession(str(root / 'model_quantized.onnx'),
                                       providers=['CPUExecutionProvider'], sess_options=options)

    def encode(self, text):
        ids = np.asarray([self.tok.encode(text).ids], dtype=np.int64)
        args = {'input_ids': ids, 'attention_mask': np.ones_like(ids),
                'token_type_ids': np.zeros_like(ids)}
        v = self.net.run(None, args)[0][0, 0]
        unit = v / np.linalg.norm(v)
        if not np.isfinite(unit).all() or np.linalg.norm(unit.astype(np.float64)) > RADIUS:
            raise ValueError('model violated the norm contract')
        return unit


def corpus(index, seed):
    # The candidates have ALREADY been filtered by a literal support ticket.
    # No empty sets, singletons, precomputed query embeddings or answer cache.
    rng = random.Random(seed + 65537 * index)
    n = (2, 4, 8, 16)[index % 4]
    group = ('parallel', 'varied', 'ties')[(index // 4) % 3]
    target = tuple(rng.choice(x) for x in (TOPICS, ACTIONS, PARTS))
    ticket = f'TK{seed % 121:03d}{index:04d}'
    query = f'请查找 {ticket} 的' + ''.join(target)
    order = rng.sample(range(3), 3)
    docs = []
    for j in range(n):
        if group == 'parallel':
            fields = list(target)
            for i in order[:min(j, 3)]:
                fields[i] = rng.choice([s for s in (TOPICS, ACTIONS, PARTS)[i] if s != fields[i]])
            template = TEMPLATES[0]
        else:
            fields = [wanted if j == 0 or (group == 'ties' and j == 1) or rng.random() < .35
                      else rng.choice(v) for v, wanted in zip((TOPICS, ACTIONS, PARTS), target)]
            template = TEMPLATES[j % len(TEMPLATES)]
        doc = template.format(id=ticket, topic=fields[0], action=fields[1], part=fields[2])
        docs.append(doc + str(j+1) + '号附件。')
    rng.shuffle(docs)
    lexical = np.array([sum(t in d for t in target) / len(target) for d in docs])
    return group, query, docs, lexical


def rank(s, k, gap):
    order = np.argsort(-s, kind='stable')[:k]
    return tuple(int(i) for i in order if s[i] >= s[order[0]] - gap)


def run(args):
    model = LocalModel(args.model_dir, args.threads)
    workloads = ((1, .20, .35), (3, .30, .35), (3, .30, .65), (1, .20, .15))
    report = {'groups': args.groups, 'seed': args.seed, 'repeats': args.repeats,
              'backend': 'CPUExecutionProvider', 'threads': args.threads,
              'python': platform.python_version(), 'numpy': np.__version__,
              'onnxruntime': ort.__version__, 'tokenizers': tokenizers.__version__}
    cases = []
    for i in range(args.groups):
        name, prompt, docs, lexical = corpus(i, args.seed)
        matrix = np.stack([model.encode(d) for d in docs])
        cases.append((name, '为这个句子生成表示以用于检索相关文章：' + prompt, matrix, lexical))
    for i in range(10):
        model.encode(cases[i % len(cases)][1])

    summaries = []
    for k, gap, weight in workloads:
        aggregate = []
        for rep in range(args.repeats):
            ids = list(range(len(cases)))
            random.Random(args.seed + rep).shuffle(ids)
            for step, i in enumerate(ids):
                family, text, vectors, lex = cases[i]
                base = (1-weight)*lex

                def full():
                    return rank(base + weight * (vectors @ model.encode(text)), k, gap)

                def guarded():
                    cert = certify(base, vectors, weight=weight, k=k, gap=gap,
                                   radius=RADIUS, score_error=ABS_ERROR)
                    return cert.indices if cert.indices is not None else full(), cert

                def measure(f):
                    start = time.perf_counter_ns()
                    val = f()
                    return val, (time.perf_counter_ns()-start)/1e6
                if (step + rep) % 2:
                    (got, cert), guarded_ms = measure(guarded)
                    expected, full_ms = measure(full)
                else:
                    expected, full_ms = measure(full)
                    (got, cert), guarded_ms = measure(guarded)
                if expected != got:
                    raise AssertionError(('different ranked output', i, k, gap, weight))
                # An independent interval comparator with the very same code
                # is represented by orthogonal one-hot vectors separated by 2.
                # All original passage vectors have norm <= RADIUS.
                comparator = np.eye(len(vectors)) * np.sqrt(2) * RADIUS
                independent = certify(base, comparator, weight=weight, k=k, gap=gap,
                                      radius=RADIUS, score_error=ABS_ERROR)
                aggregate.append(dict(family=family, n=len(vectors), i=i, rep=rep,
                                      full_ms=full_ms, guarded_ms=guarded_ms,
                                      skipped=cert.indices is not None,
                                      interval=independent.indices is not None,
                                      lexical_miss=rank(base, k, gap) != expected))

        def summary(rows):
            a = np.array([v['full_ms'] for v in rows])
            b = np.array([v['guarded_ms'] for v in rows])
            pairs = np.column_stack([a, b]).reshape(args.repeats, -1, 2)
            by_rep = pairs.sum(axis=1)
            return dict(count=len(rows), mismatches=0,
                        skipped=sum(t['skipped'] for t in rows),
                        independent_skipped=sum(t['interval'] for t in rows),
                        lexical_only_mismatches=sum(t['lexical_miss'] for t in rows),
                        elapsed_full_ms=round(float(a.sum()), 4),
                        elapsed_guarded_ms=round(float(b.sum()), 4),
                        mean_full_ms=round(float(a.mean()), 4),
                        mean_guarded_ms=round(float(b.mean()), 4),
                        p95_full_ms=round(float(np.quantile(a,.95)), 4),
                        p95_guarded_ms=round(float(np.quantile(b,.95)), 4),
                        speedup=round(float(a.sum()/b.sum()), 4),
                        repeat_speedup=np.round(by_rep[:,0]/by_rep[:,1], 4).tolist())
        row = {'k':k, 'gap':gap, 'weight':weight, 'total':summary(aggregate),
               'by_family':{t:summary([v for v in aggregate if v['family']==t])
                            for t in ('parallel','varied','ties')},
               'by_n':{n:summary([v for v in aggregate if v['n']==n])
                       for n in (2,4,8,16)}}
        print('mode',k,weight, row['total'],flush=True)
        summaries.append(row)
    report['workloads'] = summaries
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--groups', type=int, default=120)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed', type=int, default=319)
    args = p.parse_args()
    if args.groups < 12 or args.groups % 12 or args.repeats < 1:
        p.error('use a positive multiple of 12 groups and at least one repeat')
    result = run(args)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+'\n',encoding='utf-8')
    else:
        print('RESULT '+json.dumps(result,separators=(',',':')))
