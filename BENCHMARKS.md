# Reproducing the measurements

All numbers below measure **per-query ranking after candidate selection**. The candidate vectors and lexical scores are available before timing starts. Every full path creates the query embedding, scores every eligible row and selects the output. A guarded path pays for its decision and any full fallback. No query cache is used. This measures neither answer quality nor token generation.

## Inputs and environment

- Public [XQuAD](https://github.com/google-deepmind/xquad) by Artetxe, Ruder and Yogatama, Chinese subset, [pinned revision](https://github.com/google-deepmind/xquad/blob/99910ec0f10151652f6726282ca922dd8eb0207a/xquad.zh.json). The [dataset card](https://huggingface.co/datasets/google/xquad) lists CC BY-SA 4.0. No dataset text is redistributed here.
- Public [Xenova/bge-small-zh-v1.5 ONNX conversion](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781) of [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5). The scripts verify SHA-256 of both tokenizer and model. They use the normalized first-token representation and a Chinese retrieval instruction on queries only.
- Reference run on an AMD Ryzen 9 9950X3D CPU, Linux x86-64 under WSL2, Python 3.12.3, NumPy 2.5.5, ONNX Runtime 1.32.0 CPU provider, tokenizers 1.0.1. Four intra-op threads, one inter-op thread and one OpenBLAS thread. Graph startup, loading weights, indexing and network time are excluded. The model ran offline.
- Timings are wall-clock observations on one system. Counts are repeated measurements of the same inputs. System load and platform can change timing.

## Set up

The downloads below are optional and separate from all runtime code. The demo and core tests require only NumPy. The benchmarks need the model files. Use an isolated Python environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[bench]'
mkdir -p assets
base=https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/75c43b069aac4d136ba6bc1122f995fedcfd2781
curl -fL "$base/onnx/model_quantized.onnx" -o assets/model_quantized.onnx
curl -fL "$base/tokenizer.json" -o assets/tokenizer.json
curl -fL https://raw.githubusercontent.com/google-deepmind/xquad/99910ec0f10151652f6726282ca922dd8eb0207a/xquad.zh.json -o assets/xquad.zh.json
```

## Run offline

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m unittest discover -s tests -v
python examples/benchmark.py --model-dir assets --groups 240 --seed 17941 --repeats 4
python examples/xquad.py --model-dir assets --dataset assets/xquad.zh.json --repeats 2
python examples/control.py --model-dir assets --dataset assets/xquad.zh.json --repeats 2
```

The final line of each benchmark begins with `RESULT` followed by JSON. Scripts abort on the first ordering or membership mismatch. Do not tune dense weights to improve skip rate. Choose them from relevance evaluation, then measure whether a guard helps that existing scorer.

## Three-way top-1 control

Split each XQuAD paragraph on Chinese or ASCII sentence-ending punctuation, without splitting on a period. Each question ranks **all sentences of its given paragraph**. Of 1,190 questions, 38 have only one sentence and are excluded. The remaining 1,152 have 2–17 candidates each. No answer labels are used. The lexical score is unique query-term coverage using Chinese character bigrams and lowercase ASCII alphanumeric runs. The base score is coverage times one minus the dense weight.

[control.py](examples/control.py) shuffles the three methods per question. The simple guard precomputes a separate bound for each document using its norm. It skips the encoder only if the best base score's lower bound beats all other upper bounds. Document norm calculation is outside the timed interval, which favors this baseline. The pair guard pays for the vector comparisons.

| Dense weight | Independent skips / pass | Pair skips / pass | Pair speedup vs full | Pair speedup vs independent | 95% interval vs independent |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.15 | 291 | 680 | 2.34× | 1.75× | 1.66–1.86× |
| 0.25 | 19 | 401 | 1.49× | 1.47× | 1.41–1.54× |
| 0.35 | 0 | 130 | 1.10× | 1.11× | 1.08–1.13× |
| 0.50 | 0 | 2 | 0.98× | 0.98× | 0.97–0.99× |

Speedup is the ratio of total wall times on the same requests. Bootstrap intervals resample questions as clusters, keeping the two passes together, with 2,000 resamples. They reflect variation across questions on this run. They are not predictions for another machine. The pair guard's p95 at 0.15 was 2.979 ms compared with the full path's 3.077 ms. Mean gains do not imply similar tail gains. See [all control metrics](results/xquad-control.json).

## Independent macOS run

A fresh virtual environment on macOS arm64 used the same model and dataset hashes, CPU provider and thread settings. Python 3.12.14 was used with the same NumPy, tokenizers and ONNX Runtime versions. The full and guarded winners agreed on every comparison within that system. [Raw aggregates](results/xquad-control-macos.json).

| Dense weight | Pair skips / pass | Speedup vs full | Speedup vs independent |
| ---: | ---: | ---: | ---: |
| 0.15 | 679 | 2.28× | 1.72× |
| 0.25 | 401 | 1.48× | 1.46× |
| 0.35 | 130 | 1.09× | 1.10× |
| 0.50 | 2 | 0.98× | 0.98× |

The lowest-weight setting skipped one fewer question per pass on macOS. We did not establish the cause of the difference. These runs compare each guard to its corresponding local reference. They do not establish bitwise identity across platforms.

## Score-window control

[xquad.py](examples/xquad.py) alternates the order of the paired measurements and tests an optional window below the leader. It uses the same questions twice. The independent count in this script is a conservative norm-ball interval diagnostic, separate from the timed, per-document control above.

| k | Window | Dense weight | Pair skips / 2,304 | Full vs guarded mean | Speedup | Lexical-only differences |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.20 | 0.35 | 260 | 2.666 / 2.400 ms | 1.11× | 162 |
| 3 | 0.30 | 0.35 | 0 | 2.697 / 2.739 ms | 0.98× | 1,052 |
| 3 | 0.30 | 0.65 | 0 | 2.705 / 2.749 ms | 0.98× | 1,488 |
| 1 | 0.20 | 0.15 | 1,360 | 2.682 / 1.136 ms | 2.36× | 156 |

The guarded path had zero ordered-list differences in 9,216 comparisons. Both top-3 runs had zero skips. A larger requested list makes strict order and membership harder to certify. See [window metrics](results/xquad-window.json).

## Synthetic support notes

[benchmark.py](examples/benchmark.py) uses fictional notes with 2, 4, 8 or 16 candidates per ticket. The three families use parallel descriptions, varied descriptions and intentionally tied lexical scores. Each of 240 groups appears four times per configuration. The measured speedups were **1.59×, 1.02×, 0.98× and 1.94×** in the same row order as the table above. All 3,840 rankings matched. This benchmark is intentionally structured and cannot predict skip rates in a general search engine. See [synthetic metrics](results/synthetic.json).
