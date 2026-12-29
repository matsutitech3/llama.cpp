#!/bin/bash
# Part gpI, on a compute node (the fetch lane of the loop is for downloads only): which partitions have GPUs (L40S wanted: prefill on a GPU, answers on A64FX; asked for by the user 12-29 08:32), what this account may use, and the
# networks. Reads only; no job is started
echo "== partitions"; sinfo -o "%P %a %l %D %t %c %m %G %f" | cut -c1-200
echo "== nodes with GPUs"; scontrol show node 2>/dev/null | awk '/^NodeName=/{n=$1} /Gres=/{g=$1} /CfgTRES=/{if (g ~ /gpu/ || $0 ~ /gpu/) print n, g, $1}' | cut -c1-200
echo "== partitions, limits"; scontrol show partition 2>/dev/null | grep -E "PartitionName|MaxTime|AllowGroups|AllowAccounts|MaxNodes|Nodes=" | paste -sd' ' - | sed 's/PartitionName=/\n&/g' | tr -s ' ' | cut -c1-400
echo "== associations of this account"; sacctmgr -n -P show assoc user=$USER format=account,partition,qos,grptres,maxjobs 2>/dev/null | head -20
echo "== modules"; { module avail 2>&1 || true; } | grep -iE "cuda|nvhpc|gcc|cmake" | tr -s ' ' | head -20; ls -d /usr/local/cuda* /opt/nvidia* 2>/dev/null
echo "== networks of this node"; ip -br addr 2>/dev/null | awk '{print $1, $2}'; ls /sys/class/infiniband 2>/dev/null
echo "== Qwen4 files here"; ls -la ~/models/ 2>/dev/null | cut -c1-160; find ~/models -maxdepth 2 -iname "*qwen4*gguf" -size +1G -printf "%s %p\n" 2>/dev/null | sed "s#$HOME#~#"; df -h ~ | tail -1; echo "== done"
