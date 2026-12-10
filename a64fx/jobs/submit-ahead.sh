#!/bin/bash
# Run on the login node:  bash a64fx/jobs/submit-ahead.sh   (build, then the two parts in parallel on separate nodes)
cd ~/llama-sdot || exit 1
J=a64fx/jobs
bj=$(sbatch --parsable $J/sdot-build.sh) || exit 1
s=$(sbatch --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=stats $J/sdot-ahead.sh)
a=$(sbatch --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=ab $J/sdot-ahead.sh)
echo "build=$bj stats=$s ab=$a"
