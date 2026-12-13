#!/bin/bash
# Run on the login node:  bash a64fx/jobs/submit-all.sh
# One build job, then five independent jobs on separate nodes (they wait for the build and never rebuild).
cd ~/llama-sdot || exit 1
. a64fx/jobs/sb.sh   # sb = sbatch -o "$HOME/<script>-%j.log"
J=a64fx/jobs
bj=$(sb --parsable $J/sdot-build.sh) || exit 1
D="--dependency=afterok:$bj"
t=$(sb --parsable $D -J sdot-test    --export=ALL,SDOT_NOBUILD=1,PART=test  $J/sdot-quick.sh)
s=$(sb --parsable $D -J sdot-speed   --export=ALL,SDOT_NOBUILD=1,PART=speed $J/sdot-quick.sh)
p=$(sb --parsable $D -J sdot-prof    --export=ALL,SDOT_NOBUILD=1,PART=prof  $J/sdot-quick.sh)
q=$(sb --parsable $D -J sdot-ppl512  --export=ALL,SDOT_NOBUILD=1            $J/sdot-ppl.sh)
r=$(sb --parsable -J sdot-storage $J/sdot-storage.sh)
echo "build=$bj test=$t speed=$s prof=$p ppl=$q storage=$r"
