# Optimization campaign

Each candidate is built into the fork (`exp-smalln`), switched by an environment flag, and evaluated by the benchmark loop on the Snapdragon X2 Elite Extreme laptop: backend-op correctness tests vs the CPU, a model-level KL-divergence check, a microbenchmark and a pp2048 depth benchmark with the flag off vs on (same binary).

![campaign](campaign.png)

Gather baseline mean KLD vs dense: 0.005851

| candidate | flag | gate | KLD | micro speedup | end-to-end gain | verdict |
|---|---|---|---|---|---|---|
| **ix1** Register-tiled lightning indexer (4 heads, 32x32 tile) (`f4d7171`) | `GGML_OCL_INDEXER_REG=1` | 18/18 | 0.0060 (top1 98.334%) | 6.07x | 32k +10.7%, 64k +23.8% | KEEP |
