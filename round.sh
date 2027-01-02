#!/bin/bash
# login node, started by the results loop: submits this round's jobs, if any, and prints every log once its job has ended
cd ~/hpbfs || exit 1; echo "== watch, commit $(git rev-parse --short HEAD), $(date '+%F %T')"; cat build.txt 2>/dev/null | grep -E "error" | head; grep -c "vectorized loop" build.txt 2>/dev/null; grep "vectorized loop" build.txt | grep -E ":(1[6-9][0-9]|2[0-9][0-9]):" | head -20
. ./jobs-now.sh 2>/dev/null
mkdir -p seen
for i in $(seq 400); do for f in log-*.txt; do j=${f##*-}; j=${j%.txt}; [ -f seen/$j ] && continue; squeue -h -j $j 2>/dev/null | grep -q . && continue; touch seen/$j; echo "##### $f"; cat "$f"; sacct -n -X -j $j -o JobID,JobName,State,Elapsed,NodeList; done
  squeue -h -u $USER -o '%j' | grep -q '^hpb-' || break; sleep 20; done
echo "== done $(date '+%F %T')"
