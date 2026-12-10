#!/bin/bash
# Run on the login node after fetch-drafters.sh:  bash a64fx/jobs/submit-spec.sh   (build, then mtp and dflash in parallel on separate nodes)
cd ~/llama-sdot || exit 1
J=a64fx/jobs
bj=$(sbatch --parsable $J/sdot-build.sh) || exit 1
m=$(sbatch --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=mtp $J/sdot-spec.sh)
d=$(sbatch --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=dflash $J/sdot-spec.sh)
echo "build=$bj mtp=$m dflash=$d"
