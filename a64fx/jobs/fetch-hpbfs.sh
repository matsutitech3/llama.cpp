#!/bin/bash
# Login node, started by autoloop.sh from fetches.txt: takes branch hpbfs of this fork into ~/hpbfs and runs its round.sh, which submits jobs named
# hpb-* and prints their logs. It shares nothing with the llama.cpp lanes: own directory, own branch, own job names
[ -d ~/hpbfs/.git ] || git clone -q --branch hpbfs --single-branch "$(git -C ~/llama-sdot remote get-url origin)" ~/hpbfs || exit 1
git -C ~/hpbfs fetch -q origin hpbfs && git -C ~/hpbfs reset -q --hard origin/hpbfs || exit 1
exec bash ~/hpbfs/round.sh
