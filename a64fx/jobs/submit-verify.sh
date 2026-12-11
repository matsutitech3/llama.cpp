#!/bin/bash
# Login node:  bash a64fx/jobs/submit-verify.sh   (build, then parts in parallel (PARTS="..." overrides) on separate nodes)
cd ~/llama-sdot || exit 1
J=a64fx/jobs
bj=$(sbatch --parsable $J/sdot-build.sh) || exit 1
ids="build=$bj"
for p in ${PARTS:-test numa numA numP faA specK ppV1 ppP trace3}; do
  id=$(sbatch --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=$p $J/sdot-verify.sh)
  ids="$ids $p=$id"
done
echo "$ids"
