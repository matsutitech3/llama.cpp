#!/bin/bash
#SBATCH -J a64fx-phase0
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o a64fx-phase0-%j.log
# FX700 (R-CCS cloud, Slurm), one A64FX node. Partition/account: add -p/-A on the sbatch line.
#   sbatch --export=ALL,MODEL=/path/Qwen4-35B-A3B-Q4_0.gguf,SRC=$HOME/llama.cpp a64fx/jobs/phase0-slurm.sh
# Optional: MODEL_DIR_FAST=<local NVMe dir> to serve the PLE table from a local SSD.
# FX700 clock is fixed by the SKU (1.8 or 2.0 GHz, no 2.2 GHz boost); peak.csv measures it.
set -u
cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq 2>/dev/null | sed 's/^/cpuinfo_max_freq kHz: /'
exec bash "${SRC:-$HOME/llama.cpp}/a64fx/jobs/phase0-body.sh"
