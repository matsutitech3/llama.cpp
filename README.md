# QSA gather attention benchmark (live)

_Updated 2026-12-19 15:39 JST. Fork branch `exp-smalln` of llama.cpp, OpenCL backend, Snapdragon X2 Elite Extreme (Adreno X2-90), Qwen4-35B-A3B iq4_nl, hybrid prefill, repack on, ub 1024._

![prefill speed](speed.png)

| KV depth | gather off | gather on | speedup | rounds |
|---|---|---|---|---|
| 8192 | 287.5 | 293.1 | +2.0% | 2/2 |
| 16384 | 256.3 | 283.5 | +10.6% | 1/2 |
| 32768 | 212.9 | 261.8 | +23.0% | 1/1 |

**Progress:** 19 / 27 jobs done (70%). Running: pp2048 depth 16384 gather 0 round 2. Estimated remaining: 23 min. State: running.

## Correctness gates

- Flash-attention tests: 767/767 passed; gather path used in the tests: **False**
- Greedy text, log prompt: **differs** from character 2 (dense: "451 of the log: the quick brown fox jumps over the lazy dog while the supercomputer schedules job 3157 on node 9 and rep", gather: "450 log entries were written. The log file is 108000 bytes. The log file is 108000 bytes. The log file is 108000 bytes. ")
- Greedy text, nat prompt: **differs** from character 73 (dense: "They are llama.cpp benchmark and diagnostic scripts for this ARM laptop: bolt-bench.ps1 measures prefill and decode spee", gather: "They are llama.cpp benchmark and diagnostic scripts for this ARM laptop:    bolt-bench / bolt-tune: measure and tune Bol")
- Flash-attention tests: 767/767 passed; gather path used in the tests: **True**

## Jobs

| job | status | time | result |
|---|---|---|---|
| FA tests (sparse GQA 4/8), gather on | done | 1.0 min | 767/767 passed |
| greedy text, log prompt, gather 0 | done | 1.5 min | 288 chars, prompt 281.6 tok/s |
| greedy text, log prompt, gather 1 | done | 1.4 min | 202 chars, prompt 298.1 tok/s |
| compare text, log prompt (gather 0 vs 1) | done | 0.0 min | identical: False |
| greedy text, nat prompt, gather 0 | done | 1.6 min | 299 chars, prompt 271.3 tok/s |
| greedy text, nat prompt, gather 1 | done | 1.5 min | 297 chars, prompt 281.3 tok/s |
| compare text, nat prompt (gather 0 vs 1) | done | 0.0 min | identical: False |
| pp2048 depth 8192 gather 0 round 1 | done | 1.1 min | 286.5 tok/s (sd 0.6) |
| pp2048 depth 8192 gather 1 round 1 | done | 1.1 min | 292.8 tok/s (sd 2.5) |
| pp2048 depth 16384 gather 0 round 1 | done | 1.7 min | 256.3 tok/s (sd 0.1) |
| FA tests, packed K/V layout (gather path), gather on | done | 1.0 min | 767/767 passed |
| pp2048 depth 16384 gather 1 round 1 | done | 1.6 min | 283.4 tok/s (sd 2.7) |
| pp2048 depth 32768 gather 0 round 1 | done | 2.9 min | 212.9 tok/s (sd 0.7) |
| KLD baseline logits, dense (gather 0) | done | 2.7 min | 38 chars, prompt 0.0 tok/s |
| KLD gather (1) vs dense baseline | done | 2.6 min | 1545 chars, prompt 0.0 tok/s |
| pp2048 depth 32768 gather 1 round 1 | done | 2.6 min | 261.8 tok/s (sd 1.2) |
| KLD reference logits, non-decomposed FA (DECOMPOSE=0) | pending | | |
| KLD dense (decomposed, gather 0) vs reference | pending | | |
| KLD gather 1 vs reference | pending | | |
| pp2048 depth 8192 gather 1 round 2 | done | 1.1 min | 293.4 tok/s (sd 0.4) |
| pp2048 depth 8192 gather 0 round 2 | done | 1.1 min | 288.4 tok/s (sd 0.5) |
| pp2048 depth 16384 gather 1 round 2 | done | 1.6 min | 283.5 tok/s (sd 0.0) |
| pp2048 depth 16384 gather 0 round 2 | running | | |
| pp2048 depth 32768 gather 1 round 2 | pending | | |
| pp2048 depth 32768 gather 0 round 2 | pending | | |
| pp2048 depth 65536 gather 0 | pending | | |
| pp2048 depth 65536 gather 1 | pending | | |

Raw results: [state.jsonl](state.jsonl). Each bench job is one llama-bench run with 2 repetitions (64k depth: 1).
