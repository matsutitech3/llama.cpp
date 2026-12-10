#!/bin/bash
# Login node:  bash a64fx/jobs/submit-verify.sh   (build, then 5 parts in parallel on separate nodes)
cd ~/llama-sdot || exit 1
J=a64fx/jobs
bj=$(sbatch --parsable $J/sdot-build.sh) || exit 1
for p in test spec prof dprof bench; do
  eval "$p=\$(sbatch --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=$p $J/sdot-verify.sh)"
done
echo "build=$bj test=$test spec=$spec prof=$prof dprof=$dprof bench=$bench"
