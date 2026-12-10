#!/bin/bash
# Run on the login node:  bash a64fx/jobs/submit-all.sh
# One build job, then five independent jobs on separate nodes (they wait for the build and never rebuild).
cd ~/llama-sdot || exit 1
J=a64fx/jobs
bj=$(sbatch --parsable $J/sdot-build.sh) || exit 1
D="--dependency=afterok:$bj"
t=$(sbatch --parsable $D -J sdot-test    --export=ALL,SDOT_NOBUILD=1,PART=test  $J/sdot-quick.sh)
s=$(sbatch --parsable $D -J sdot-speed   --export=ALL,SDOT_NOBUILD=1,PART=speed $J/sdot-quick.sh)
p=$(sbatch --parsable $D -J sdot-prof    --export=ALL,SDOT_NOBUILD=1,PART=prof  $J/sdot-quick.sh)
q=$(sbatch --parsable $D -J sdot-ppl512  --export=ALL,SDOT_NOBUILD=1            $J/sdot-ppl.sh)
r=$(sbatch --parsable -J sdot-storage $J/sdot-storage.sh)
echo "build=$bj test=$t speed=$s prof=$p ppl=$q storage=$r"
