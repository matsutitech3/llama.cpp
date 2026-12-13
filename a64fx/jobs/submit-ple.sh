#!/bin/bash
# Run on the login node:  bash a64fx/jobs/submit-ple.sh
cd ~/llama-sdot || exit 1
. a64fx/jobs/sb.sh   # sb = sbatch -o "$HOME/<script>-%j.log"
J=a64fx/jobs
bj=$(sb --parsable $J/sdot-build.sh) || exit 1
p=$(sb --parsable --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1 $J/sdot-ple.sh)
echo "build=$bj ple=$p"
