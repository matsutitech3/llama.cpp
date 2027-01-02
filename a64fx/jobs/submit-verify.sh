#!/bin/bash
# Login node:  bash a64fx/jobs/submit-verify.sh   (build, then parts in parallel (PARTS="..." overrides) on separate nodes)
export SRC=${SRC:-$HOME/llama-sdot}; cd "$SRC" || exit 1   # SRC: the pipe lane builds ~/llama-pipe (branch a64fx-pipe)
JP=${JOBPFX:-sdot}   # job name prefix: sdot (base lane) or pipe (pipe lane); the autoloop counts each lane by it
. a64fx/jobs/sb.sh   # sb = sbatch -o "$HOME/<script>-%j.log"
J=a64fx/jobs
bj=$(sb --parsable -J $JP-build $J/sdot-build.sh) || exit 1
ids="build=$bj"
for p in ${PARTS:-test numa numA numP faA specK ppV1 ppP trace3}; do
  tl=""; case "$p" in *+*) tl="-t ${p#*+}"; p=${p%+*};; esac   # "part+M": M-minute limit (default: the script's 45)
  nn=1; case "$p" in *@*) nn=${p#*@}; p=${p%@*};; esac   # "part@N": N nodes (e.g. a table server + client)
  case "$p" in gp[A-Z]*)   # prompts on GPUs (GPU-PREFILL-PLAN.md): part@N = N L40S of one node, its own build there, so it does not wait for ours. RDV: the name under which two parts of one entry with the same last letter find each other (~/gpl-rdv)
    id=$(sb --parsable -J $JP-verify --gres=gpu:$nn --cpus-per-task=$((nn * 16)) $tl --export=ALL,RDV=$bj-${p: -1},PART=$p $J/gpu-verify.sh); ids="$ids $p=$id"; continue ;; esac
  nt=""; [ "$nn" -gt 1 ] && nt="--ntasks=$nn --ntasks-per-node=1"
  id=$(sb --parsable -J $JP-verify -N $nn $nt $tl --dependency=afterok:$bj --kill-on-invalid-dep=yes --export=ALL,SDOT_NOBUILD=1,RDV=$bj-${p: -1},PART=$p $J/sdot-verify.sh)
  ids="$ids $p=$id"
done
echo "$ids"
