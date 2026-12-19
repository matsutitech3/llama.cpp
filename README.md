# QSA gather attention: preliminary benchmark results

_Updated 2026-12-19 15:16 JST. Fork branch `exp-smalln` of llama.cpp, OpenCL backend, Snapdragon X2 Elite Extreme (Adreno X2-90), Qwen4-35B-A3B iq4_nl, hybrid prefill, repack on, ub 1024._

![prefill speed](speed.png)

| KV depth | gather off | gather on | speedup | rounds |
|---|---|---|---|---|
| 8192 | 286.2 | 291.0 | +1.7% | 1/1 |
| 16384 | 252.2 | 279.1 | +10.6% | 1/1 |
| 32768 | 207.0 | 258.9 | +25.1% | 1/1 |

**Status:** preliminary - first round of an interrupted run (build cpu57, one round, 2 repetitions each). The full automated loop is not running yet.

## Jobs

| job | status | time | result |
|---|---|---|---|
| pp2048 depth 8192 gather 0 round 1 | done | 0.0 min | 286.2 tok/s (sd 1.6) |
| pp2048 depth 16384 gather 0 round 1 | done | 0.0 min | 252.2 tok/s (sd 0.1) |
| pp2048 depth 32768 gather 0 round 1 | done | 0.0 min | 207.0 tok/s (sd 0.2) |
| pp2048 depth 8192 gather 1 round 1 | done | 0.0 min | 291.0 tok/s (sd 10.0) |
| pp2048 depth 16384 gather 1 round 1 | done | 0.0 min | 279.1 tok/s (sd 3.3) |
| pp2048 depth 32768 gather 1 round 1 | done | 0.0 min | 258.9 tok/s (sd 0.1) |

Raw results: [state.jsonl](state.jsonl). Each bench job is one llama-bench run with 2 repetitions (64k depth: 1).
