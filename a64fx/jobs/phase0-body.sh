#!/bin/bash
# Phase 0 body, shared by the Slurm (FX700) and pjsub (Fugaku) wrappers. See README.
set -u
: "${MODEL:?set MODEL=path to the Q4_0 GGUF (or a header-only GGUF with HEADER_ONLY=1)}"
: "${HEADER_ONLY:=0}"   # 1: MODEL is only a GGUF header (metadata); run parts 1-4 with --as-q4_0, skip whole-model and SSD parts
: "${SRC:=$HOME/llama.cpp}"                 # fork checkout, branch a64fx-base
: "${BUILD:=$SRC/build-a64fx}"
: "${JOBID:=${SLURM_JOB_ID:-${PJM_JOBID:-manual}}}"
: "${OUT:=$SRC/a64fx/results/phase0-${JOBID}}"
: "${TOOLCHAIN_SETUP:=}"                     # e.g. "module load gcc/13" or a spack load line
: "${NCPU:=48}"
: "${MODEL_DIR_FAST:=${PJM_LOCALTMP:-}}"         # real local SSD dir; empty = read MODEL in place (never use tmpfs: it is HBM)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
[ -n "$TOOLCHAIN_SETUP" ] && eval "$TOOLCHAIN_SETUP"
export CC=${CC:-gcc} CXX=${CXX:-g++}
echo "== host $(hostname)  $(date)  CC=$($CC --version | head -1)"
lscpu | grep -Ei "model name|^CPU\(s\)|NUMA|Flags" | tee "$OUT/lscpu.txt"
numactl -H 2>/dev/null | head -20 | tee "$OUT/numa.txt"
grep -m1 Features /proc/cpuinfo | tee -a "$OUT/lscpu.txt"
free -g | tee "$OUT/mem.txt"

export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active

# ---- build (llama.cpp CPU backend for SVE-512; A64FX has no NEON dotprod and no i8mm)
if [ ! -x "$BUILD/bin/llama-bench" ]; then
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
        -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+sve -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
  cmake --build "$BUILD" -j $NCPU --target llama-bench ggml
fi
B=$SRC/a64fx/bench
OPT="-O3 -mcpu=a64fx -fopenmp"
$CC  $OPT $B/bw.c   -o "$BUILD/bin/a64fx-bw"
$CC  $OPT $B/peak.c -o "$BUILD/bin/a64fx-peak"
$CC  -O2 -pthread $B/ssdprobe.c -o "$BUILD/bin/a64fx-ssdprobe"
$CXX $OPT -std=c++17 -I"$SRC/ggml/include" $B/opbench.cpp -o "$BUILD/bin/a64fx-opbench" \
     "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" "$BUILD/ggml/src/libggml-base.a" -lpthread -lm -ldl
cd "$BUILD/bin"

# ---- 1 streaming ceiling (4 GiB per array, 10 reps, 12 threads per CMG)
./a64fx-bw 4 10 12 | tee "$OUT/bw.csv"

# ---- 2 compute ceiling (INT8 SDOT/UDOT, FP16, FP32; chains 1..24)
./a64fx-peak 20 | tee "$OUT/peak.csv"

# ---- 3 inventory and HBM budget
[ "$HEADER_ONLY" = 1 ] && OPBENCH_ARGS="${OPBENCH_ARGS:-} --as-q4_0"
./a64fx-opbench -m "${OPBENCH_MODEL:-$MODEL}" ${OPBENCH_ARGS:-} --inventory | tee "$OUT/inventory.txt"

# ---- 4 per-shape kernels: decode (n=1) and prefill (n=512); 48 threads and one CMG
for rp in 1 0; do for tc in threads main; do
  ./a64fx-opbench -m "${OPBENCH_MODEL:-$MODEL}" ${OPBENCH_ARGS:-} -t 48,12 -n 1,512 --repack $rp --touch $tc --reps 30 \
     | grep -v '^#' > "$OUT/opbench-repack$rp-$tc.csv"
done; done

if [ "$HEADER_ONLY" = 1 ]; then echo "== HEADER_ONLY: skipped whole-model and SSD parts. done $(date)  results in $OUT"; exit 0; fi
# ---- 5 whole model. The PLE n-gram table stays on the SSD (lazy mmap); everything else in HBM.
# Model file served from node-local SSD (LLIO local temp), as in production.
M="$MODEL"
if [ -n "$MODEL_DIR_FAST" ]; then
  fstype=$(df -T "$MODEL_DIR_FAST" | awk 'NR==2{print $2}')
  if [ "$fstype" = tmpfs ]; then echo "MODEL_DIR_FAST is tmpfs (HBM); reading MODEL in place"
  else cp "$MODEL" "$MODEL_DIR_FAST/model.gguf" && M="$MODEL_DIR_FAST/model.gguf"; fi
fi
df -T "$M" | tee "$OUT/model-fs.txt"
for rp in 1 0; do
  ./llama-bench -m "$M" -lzm on -t 48 -fa 1 -p 0 -n 64 -d 0,8192 --repack $rp -r 3 -o csv \
     > "$OUT/bench-tg-repack$rp.csv" 2> "$OUT/bench-tg-repack$rp.err"
  ./llama-bench -m "$M" -lzm on -t 48 -fa 1 -p 512 -n 0 -ub 512 --repack $rp -r 2 -o csv \
     > "$OUT/bench-pp-repack$rp.csv" 2> "$OUT/bench-pp-repack$rp.err"
done
# per-op profile (thread 0 wall per op, incl. barrier wait), dumped every 64 graphs
GGML_OP_PROF=64 ./llama-bench -m "$M" -lzm on -t 48 -fa 1 -p 0 -n 128 -r 1 --repack 1 \
     > /dev/null 2> "$OUT/opprof-tg-repack1.txt"
GGML_OP_PROF=4  ./llama-bench -m "$M" -lzm on -t 48 -fa 1 -p 512 -n 0 -r 1 --repack 1 \
     > /dev/null 2> "$OUT/opprof-pp-repack1.txt"

# ---- 6 PLE table reads from SSD: demand faults (what -lzm on does) and O_DIRECT
read -r PLE_OFF PLE_BYTES PLE_ROW < <(awk '/# PLE table/{for(i=1;i<=NF;i++){split($i,a,"="); if(a[1]=="file_offset")o=a[2]; if(a[1]=="bytes")b=a[2]; if(a[1]=="row_bytes")r=a[2]}} END{print o, b, r}' "$OUT/inventory.txt")
HEADS=${PLE_HEADS:-16}
if [ -n "${PLE_OFF:-}" ]; then
  for mode in mmap direct; do
    ./a64fx-ssdprobe "$M" "$PLE_OFF" "$PLE_BYTES" "$PLE_ROW" "$HEADS" 3000 $mode | tee -a "$OUT/ssd-local.csv"
  done
fi
echo "== done $(date)  results in $OUT"
