#!/bin/bash
# Run on the login node after fetch-drafters.sh:  bash a64fx/jobs/submit-spec.sh   (build, then mtp and dflash in parallel on separate nodes)
cd ~/llama-sdot || exit 1
. a64fx/jobs/sb.sh   # sb = sbatch -o "$HOME/<script>-%j.log"
J=a64fx/jobs
# NOBUILD=1: reuse the existing binaries (no build job, no dependency)
dep=""; bj="none"
if [ -z "${NOBUILD:-}" ]; then bj=$(sb --parsable $J/sdot-build.sh) || exit 1; dep="--dependency=afterok:$bj"; fi
m=$(sb --parsable $dep --export=ALL,SDOT_NOBUILD=1,PART=mtp $J/sdot-spec.sh)
d=$(sb --parsable $dep --export=ALL,SDOT_NOBUILD=1,PART=dflash $J/sdot-spec.sh)
echo "build=$bj mtp=$m dflash=$d"
