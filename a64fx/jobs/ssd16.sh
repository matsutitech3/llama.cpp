#!/bin/bash
#PJM -L "node=16"
#PJM -L "rscgrp=small"
#PJM -L "elapse=00:30:00"
#PJM -L "freq=2200,eco_state=0"
#PJM --llio sharedtmp-size=40Gi
#PJM --llio localtmp-size=40Gi
#PJM --mpi "max-proc-per-node=1"
#PJM -j
#PJM -S
# PLE n-gram table on the SSD that 16 nodes share: per-token row-read latency with
# 1, 4 and 16 nodes reading at once. Run after phase0.sh (uses its inventory.txt).
# Submit: pjsub -g <group> -x MODEL=...,SRC=...,INV=<phase0 OUT>/inventory.txt a64fx/jobs/ssd16.sh
set -u
: "${MODEL:?}" "${SRC:?}" "${INV:?}"
: "${BUILD:=$SRC/build-a64fx}"
: "${OUT:=$SRC/a64fx/results/ssd16-${PJM_JOBID:-manual}}"
: "${HEADS:=16}"
mkdir -p "$OUT"
read -r OFF BYTES ROW < <(awk '/# PLE table/{for(i=1;i<=NF;i++){split($i,a,"="); if(a[1]=="file_offset")o=a[2]; if(a[1]=="bytes")b=a[2]; if(a[1]=="row_bytes")r=a[2]}} END{print o, b, r}' "$INV")
P=$BUILD/bin/a64fx-ssdprobe

# shared copy: one file on the job's shared SSD area, read by all nodes
cp "$MODEL" "$PJM_SHAREDTMP/model.gguf"
for n in 1 4 16; do
  for mode in direct mmap; do
    mpiexec -n $n -of-proc "$OUT/shared-n$n-$mode" $P "$PJM_SHAREDTMP/model.gguf" "$OFF" "$BYTES" "$ROW" "$HEADS" 3000 $mode
  done
done
# node-local copy: each node reads its own copy (one SSD per 16 nodes still serves all of them)
mpiexec -n 16 sh -c "cp '$MODEL' \$PJM_LOCALTMP/model.gguf"
for mode in direct mmap; do
  mpiexec -n 16 -of-proc "$OUT/local-n16-$mode" sh -c "$P \$PJM_LOCALTMP/model.gguf $OFF $BYTES $ROW $HEADS 3000 $mode"
done
echo "results: $OUT (one file per rank)"
