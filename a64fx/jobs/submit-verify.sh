#!/bin/bash
# Login node:  bash a64fx/jobs/submit-verify.sh   (build, then parts in parallel (PARTS="..." overrides) on separate nodes)
cd ~/llama-sdot || exit 1
. a64fx/jobs/sb.sh   # sb = sbatch -o "$HOME/<script>-%j.log"
J=a64fx/jobs
bj=$(sb --parsable $J/sdot-build.sh) || exit 1
ids="build=$bj"
for p in ${PARTS:-test numa numA numP faA specK ppV1 ppP trace3}; do
  tl=""; case "$p" in *+*) tl="-t 00:${p#*+}:00"; p=${p%+*};; esac   # "part+M": M-minute limit (default: the script's 45)
  nn=1; case "$p" in *@*) nn=${p#*@}; p=${p%@*};; esac   # "part@N": N nodes (e.g. a table server + client)
  nt=""; [ "$nn" -gt 1 ] && nt="--ntasks=$nn --ntasks-per-node=1"
  id=$(sb --parsable -N $nn $nt $tl --dependency=afterok:$bj --export=ALL,SDOT_NOBUILD=1,PART=$p $J/sdot-verify.sh)
  ids="$ids $p=$id"
done
echo "$ids"
