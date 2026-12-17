#!/bin/bash
# sbatch with the log in $HOME: -o "$HOME/<script name>-%j.log" (#SBATCH directives cannot expand $HOME).
#   source it:  . a64fx/jobs/sb.sh; sb [sbatch options] a64fx/jobs/X.sh      (submit-*.sh do this)
#   or run it:  bash a64fx/jobs/sb.sh [sbatch options] a64fx/jobs/X.sh       (direct submission of a single job)
# Plain "sbatch a64fx/jobs/X.sh" still works; Slurm then writes slurm-<jobid>.out in the submit directory.
# SDOT_EXCLUDE=fx09,fx30 keeps jobs off nodes that misbehaved (Slurm --exclude). Default fx03: ~10% slower SDOT kernel than fx04
# (bench-kern 36% vs 40% of peak), tg128 89.7 vs ~93.6, pp512 ~22% low in dsTR. SDOT_EXCLUDE= (empty) allows every node.
SDOT_EXCLUDE=${SDOT_EXCLUDE-fx03}
sb() {
    local s="${@: -1}"
    sbatch -o "$HOME/$(basename "$s" .sh)-%j.log" ${SDOT_EXCLUDE:+--exclude=$SDOT_EXCLUDE} "$@"
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then sb "$@"; fi
