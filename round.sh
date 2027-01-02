#!/bin/bash
# login node, started by the results loop: one build, then independent jobs of this round; waits and prints the logs. Job names hpb-*: no lane counts them
cd ~/hpbfs || exit 1; echo "== round 1, commit $(git rev-parse --short HEAD), $(date '+%F %T')"
sub() { local n=$1 nn=$2 t=$3; shift 3; sbatch --parsable -J hpb-$n -N $nn -t $t -o $HOME/hpbfs/log-$n-%j.txt $DEP job.sh "$@"; }
B=$(sub build 1 6 build); echo "build $B"; DEP="-d afterok:$B --kill-on-invalid-dep=yes"; J="$B"
J="$J $(sub n1 1 15 run '20 1024 16 2 2 1 0.5 1 1' '23 1024 64 2 2 1 0.5 1 1')"
J="$J $(sub n2 2 15 run '24 1024 64 2 4 1 0.5 1 1')"
J="$J $(sub n4 4 15 run '25 1024 64 4 4 1 0.5 1 1')"
J="$J $(sub n4L 4 20 run '25 256 16 4 4 1,0.3,0.1,3 0.5,0.1,0.03,2 1 0' '25 2048 16 4 4 1 0.5,0.1,0.03,2 1 0')"
J="$J $(sub n8 8 15 run '26 1024 64 4 8 1 0.5 1 1')"
echo "jobs $J"
for i in $(seq 360); do squeue -h -j "$(echo $J | tr ' ' ',')" 2>/dev/null | grep -q . || break; sleep 20; done
for j in $J; do for f in log-*-$j.txt; do echo "##### $f"; cat "$f" 2>/dev/null; done; done; sacct -n -X -j "$(echo $J | tr ' ' ',')" -o JobID,JobName,State,Elapsed,NodeList; echo "== done $(date '+%F %T')"
