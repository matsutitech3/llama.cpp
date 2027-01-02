#!/bin/bash
#SBATCH -p fx700 --exclude=fx03,fx18,fx30
# job.sh build | job.sh run "S L ROOTS R C GB GH SEED VAL" ...    4 ranks x 12 threads per node, one rank per core memory group
. /usr/share/Modules/init/bash; module load FJSVstclanga; cd ~/hpbfs || exit 1
if [ "$1" = build ]; then
  hostname; lscpu | grep -iE 'mhz|model name'; cat /sys/kernel/mm/transparent_hugepage/enabled; ls /sys/class/infiniband; cat /sys/class/infiniband/*/ports/1/rate; mpiFCC --version 2>&1 | head -2; free -g | head -2
  rm -f hpbfs; mpiFCC -Nclang -std=c++17 -O3 -ffast-math -mcpu=a64fx -fopenmp -Rpass=loop-vectorize hpbfs_mpi.cpp -o hpbfs > build.txt 2>&1; grep -E 'error' build.txt | head; grep -c 'vectorized loop' build.txt; ls -l hpbfs; exit
fi
shift; N=$SLURM_JOB_NUM_NODES; echo "nodes $N: $SLURM_JOB_NODELIST"; export OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=12
for c in "$@"; do echo "=== $c"; s=$SECONDS; timeout -k 10 540 mpiexec -n $((4*N)) --map-by ppr:1:numa:pe=12 --bind-to core -x OMP_PLACES -x OMP_PROC_BIND -x OMP_NUM_THREADS ./hpbfs $c; echo "exit $? wall $((SECONDS-s)) s"; done
