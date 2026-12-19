# Optimization campaign

Each candidate is built into the fork (`exp-smalln`), switched by an environment flag, and evaluated by the benchmark loop on the Snapdragon X2 Elite Extreme laptop: backend-op correctness tests vs the CPU, a model-level KL-divergence check, a microbenchmark and a pp2048 depth benchmark with the flag off vs on (same binary).

![campaign](campaign.png)

Gather baseline mean KLD vs dense: 0.005851

| candidate | flag | gate | KLD | micro speedup | end-to-end gain | verdict |
|---|---|---|---|---|---|---|
| **ix1** Register-tiled lightning indexer (4 heads, 32x32 tile) (`f4d7171`) | `GGML_OCL_INDEXER_REG=1` | 18/18 | 0.0060 (top1 98.334%) | 6.07x | 32k +10.7%, 64k +23.8% | KEEP |
| **gt1** Fused gather attention (qk+online softmax+pv, no score buffer) (`HEAD`) | `GGML_OPENCL_QSA_FUSED=1` | 45/45 | 0.0061 (top1 98.327%) | pending | 16k +0.2%, 32k +0.0% | REVERT (no measurable gain) |
| **gt2** Gather P*V with half4 FMAs (f32 flush every 16 keys) (`HEAD`) | `GGML_OPENCL_QSA_PV16=1` | 45/45 | 0.0063 (top1 98.297%) | pending | 16k -60.9% | REVERT (slower) |
