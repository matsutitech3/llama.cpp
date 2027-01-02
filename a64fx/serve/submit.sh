#!/bin/bash
# submit.sh NAME [HOURS]     starts a production configuration on R-CCS Cloud and says where to look; submit.sh without a name lists them
cd "$(dirname "$0")/../.." || exit 1; export SRC=$PWD; . a64fx/serve/profiles.sh; [ $# -ge 1 ] || { echo "$(profiles) $(splits)" | tr ' ' '\n'; exit 0; }
if split "$1"; then T=${2:-2}; R=$HOME/.prod/$1; mkdir -p -m 700 $R; rm -f $R/stop $R/info; sbatch --export=ALL,SRC=$SRC -t $T:00:00 -N $((RN + WN * WG)) a64fx/serve/split.sh "$1"; echo "address and key file: $R/info (there once it is ready); logs in $R; stop: touch $R/stop"; exit; fi
profile "$1" || exit 1; T=${2:-2}; R=$HOME/.prod/$1; mkdir -p -m 700 $R; rm -f $R/stop $R/gone $R/d $R/gpu $R/info; O="--export=ALL,SRC=$SRC -t $T:00:00"
[ $CARDS -gt 0 ] && sbatch $O --gres=gpu:$CARDS a64fx/serve/gpu.sh "$1"; sbatch $O -N $NODES a64fx/serve/node.sh "$1"
echo "address and key file: $R/info (there once it is ready); logs in $R; stop: touch $R/stop"
