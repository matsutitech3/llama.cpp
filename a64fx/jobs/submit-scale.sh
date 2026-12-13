#!/bin/bash
# Run on the login node:  bash a64fx/jobs/submit-scale.sh   (build, then the two parts in parallel on separate nodes)
cd ~/llama-sdot || exit 1
. a64fx/jobs/sb.sh   # sb = sbatch -o "$HOME/<script>-%j.log"
J=a64fx/jobs
bj=$(sb --parsable $J/sdot-build.sh) || exit 1
u=$(sb --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=ub $J/sdot-scale.sh)
b=$(sb --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=batch $J/sdot-scale.sh)
echo "build=$bj ub=$u batch=$b"
