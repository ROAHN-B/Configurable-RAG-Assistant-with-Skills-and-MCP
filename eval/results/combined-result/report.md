# Evaluation: demo-semantic

## Retrieval ablation

| Setup | recall@1 | recall@3 | recall@5 | recall@10 | MRR | p50 | p95 |
|---|---|---|---|---|---|---|---|
| Dense only | 0.46 | 0.77 | 0.77 | 0.92 | 0.667 | 120 ms | 131 ms |
| Sparse (BM25) only | 0.42 | 0.69 | 0.88 | 1.00 | 0.678 | 81 ms | 95 ms |
| Hybrid (RRF) | 0.50 | 0.81 | 0.81 | 1.00 | 0.730 | 127 ms | 147 ms |
| Hybrid + rerank | 0.46 | 0.85 | 0.96 | 1.00 | 0.731 | 1230 ms | 1937 ms |

## Answers

| Metric | Value |
|---|---|
| Questions (errors) | 31 (0) |
| Correctness | 100% |
| Faithfulness | 100% |
| Citation precision | 97% |
| Citation recall | 98% |
| Refusal rate on unanswerable | 100% |
| False refusal rate | 0% |
| Full answer latency p50 / p95 | 3.2 s / 5.8 s |
| Cost per query (estimated) | $0.00064 |
