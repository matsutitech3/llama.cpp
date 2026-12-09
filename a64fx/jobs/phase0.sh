#!/bin/bash
#PJM -L "node=1"
#PJM -L "rscgrp=small"
#PJM -L "elapse=02:00:00"
#PJM -L "freq=2200,eco_state=0"
#PJM --llio localtmp-size=40Gi
#PJM -j
#PJM -S
# Phase 0 on one A64FX node: measure before changing any kernel.
#   1 streaming ceiling (bw)      2 compute ceiling (peak)     3 GGUF inventory / HBM budget
#   4 per-shape matmul GB/s, TOPS (opbench) x {repack on/off} x {touch threads/main}
#   5 whole-model decode/prefill (llama-bench, PLE table lazy on SSD) + per-op profile
#   6 PLE row-read latency from the SSD (ssdprobe)
# Submit:  pjsub -g <group> -x MODEL=/path/Qwen4-35B-A3B-Q4_0.gguf,SRC=$HOME/llama.cpp a64fx/jobs/phase0.sh
# Assumptions stated: boost 2.2 GHz, eco_state=0 (max performance); 48 compute cores, 4 CMGs x 12.
set -u
# Fugaku wrapper: node-local SSD via LLIO local temp
export MODEL_DIR_FAST=${MODEL_DIR_FAST:-$PJM_LOCALTMP}
exec bash "${SRC:-$HOME/llama.cpp}/a64fx/jobs/phase0-body.sh"
