#!/bin/bash
# Automated job loop for the R-CCS Cloud login node (no copy/paste needed):
#   * waits until none of our jobs is queued or running, then fast-forwards ~/llama-sdot to origin/a64fx-base
#   * submits every entry of a64fx/jobs/autoqueue.txt not submitted yet ("<tag> <part> [<part> ...]", one build + parts)
#   * copies the log of every finished part into ~/llama-sdot-results (branch a64fx-results) and pushes it, with a
#     heartbeat (status.txt) every few minutes, so Claude can read the results with git fetch
# Run once per login (either):
#   crontab:  */3 * * * * bash $HOME/llama-sdot/a64fx/jobs/autoloop.sh --once >> $HOME/autoloop/cron.log 2>&1
#   daemon:   setsid nohup bash ~/llama-sdot/a64fx/jobs/autoloop.sh >> ~/autoloop/daemon.log 2>&1 < /dev/null &
#             (crontab is not allowed on R-CCS Cloud; setsid keeps it alive after logout unless logind kills user processes)
# Stop: touch ~/autoloop/stop     (remove the file to allow it again)
REPO=$HOME/llama-sdot
RES=$HOME/llama-sdot-results
ST=$HOME/autoloop
mkdir -p "$ST"
exec 9> "$ST/lock"
flock -n 9 || { echo "$(date '+%F %T') another instance holds $ST/lock (or a child of a killed one does): exiting"; exit 0; }   # one instance

log() { echo "$(date '+%F %T') $*"; }

setup_res() {
    [ -d "$RES/.git" ] && return 0
    git clone -q --branch a64fx-results --single-branch "$(git -C "$REPO" remote get-url origin)" "$RES" || return 1
    git -C "$RES" config user.name "autoloop-$(hostname -s)"
    git -C "$RES" config user.email "autoloop@localhost"
}

# only this loop's own jobs (all named sdot-*): other loops on the account (FP8 Part 3 p3-*, the threadpool effort tp-*) must not
# hold back the next queue entry
jobs_active() { squeue -u "$USER" -h -o '%j' 2>/dev/null | grep -c "^${1:-sdot}-" ; }   # per lane: sdot-* (base), pipe-* (pipe)

push_res() {   # commit whatever changed and push; a failed push is retried next round (the commit stays)
    cd "$RES" || return
    git add -A >/dev/null 2>&1
    git diff --cached --quiet || git commit -qm "$1" >/dev/null 2>&1
    git pull -q --rebase origin a64fx-results >/dev/null 2>&1
    local err; err=$(git push -q origin HEAD:a64fx-results 2>&1) || log "push failed: $(echo "$err" | grep -v '^$' | tail -n 2 | tr '\n' ' ')"
}

one_round() {
    [ -f "$ST/stop" ] && { log "stop file present"; return 1; }
    setup_res || { log "cannot clone the results branch"; return 0; }
    cd "$REPO" || return 1
    local act; act=$(jobs_active)

    # 1. collect finished parts
    local changed=0
    for f in "$ST"/sub-*; do
        [ -f "$f" ] || continue
        local tag=${f##*/sub-}
        [ -f "$ST/done-$tag" ] && continue
        local ids; ids=$(cat "$f")
        local pending=0 commit; commit=$(cat "$ST/commit-$tag" 2>/dev/null)
        for kv in $ids; do
            local part=${kv%%=*} id=${kv#*=}
            [ "$part" = build ] && continue
            [ -f "$ST/got-$tag-$part" ] && continue
            # its build failed: this job, submitted here under this id, can never start and would hold up the lane
            if squeue -h -j "$id" -t PD -o '%r %j' 2>/dev/null | grep -qE '^DependencyNeverSatisfied (sdot|pipe|sync|aux)-verify$'; then log "build of $tag failed: cancelling $part ($id)"; scancel "$id"; sleep 2; fi
            if squeue -h -j "$id" 2>/dev/null | grep -q .; then pending=1; continue; fi
            mkdir -p "$RES/logs"
            local L=$HOME/sdot-verify-$id.log out=$RES/logs/$tag-$part.log
            if [ -f "$L" ]; then
                if ! cp "$L" "$out" || [ "$(stat -c %s "$L")" != "$(stat -c %s "$out")" ]; then log "cannot copy $L (home directory full?): again next round"; pending=1; continue; fi
            else echo "no log $L (job $id); build log tail:" > "$out"; fi
            if ! grep -q "== done" "$out" 2>/dev/null; then
                local bid; bid=$(echo "$ids" | tr ' ' '\n' | sed -n 's/^build=//p')
                { echo "##### build log tail ($bid)"; tail -n 40 "$HOME/sdot-build-$bid.log" 2>/dev/null; } >> "$out"
            fi
            printf "%s\t%s\t%s\t%s\t%s\n" "$tag" "$part" "$id" "$commit" "$(date '+%F %T')" >> "$RES/index.tsv"
            touch "$ST/got-$tag-$part"; changed=1
            log "collected $tag $part ($id)"
        done
        [ $pending = 0 ] && touch "$ST/done-$tag"
    done
    [ $changed = 1 ] && push_res "results $(date '+%F %T')"

    # 2. two lanes, each submitting its next entry when its own jobs are done: a64fx/jobs/autoqueue.txt entries build ~/llama-sdot
    #    (branch a64fx-base, jobs sdot-*); a64fx/jobs/pipequeue.txt entries build ~/llama-pipe (branch a64fx-pipe, jobs pipe-*).
    #    Both queue files are read from a64fx-base; entries are "<tag> <part> ..." with tags unique across both
    local fe; if ! fe=$(git fetch -q origin a64fx-base 2>&1); then   # a full home directory leaves lock files behind: older than 30 min they belong to nobody
        log "fetch failed: $(echo "$fe" | grep -v '^$' | head -n 2 | tr '\n' ' ')"; FETCH_ERR=$(echo "$fe" | grep -v '^$' | head -n 1 | cut -c1-160)
        find "$REPO/.git" -name '*.lock' -mmin +30 -delete 2>/dev/null; git fetch -q origin a64fx-base 2>/dev/null && FETCH_ERR=
    else FETCH_ERR=; fi
    if [ "$(jobs_active sdot)" = 0 ]; then git merge -q --ff-only origin/a64fx-base >/dev/null 2>&1; fi
    local lane
    for lane in sdot pipe sync aux; do   # aux: branch a64fx-pipe as well, in ~/llama-aux, auxqueue.txt: short tests beside the long entries | sync: branch a64fx-sync (upstream merged in, tested before it goes into a64fx-base), ~/llama-sync, syncqueue.txt
        [ "$(jobs_active $lane)" = 0 ] || continue
        local qf=autoqueue.txt; [ $lane != sdot ] && qf=${lane}queue.txt
        git show origin/a64fx-base:a64fx/jobs/$qf > "$ST/queue-$lane.txt" 2>/dev/null || continue
        while read -r tag parts; do
            [ -z "$tag" ] && continue
            case "$tag" in \#*) continue ;; esac
            [ -f "$ST/sub-$tag" ] && continue
            case "$parts" in need=*) local nf=${parts%% *}; [ -s "$HOME/${nf#need=}" ] || continue; parts=${parts#* } ;; esac   # "<tag> need=<file under ~> <part> ...": waits for the file (a download)
            local src=$REPO br=a64fx-$lane; [ $lane = aux ] && br=a64fx-pipe
            if [ $lane != sdot ]; then
                src=$HOME/llama-$lane
                [ -d "$src/.git" ] || git clone -q --branch $br "$(git -C "$REPO" remote get-url origin)" "$src" || { log "clone of $br failed"; break; }
                git -C "$src" fetch -q origin $br && git -C "$src" reset -q --hard origin/$br
            fi
            local out; out=$(cd "$src" && SRC="$src" JOBPFX=$lane PARTS="$parts" bash a64fx/jobs/submit-verify.sh 2>&1 | tail -n 1)
            case "$out" in build=*) ;; *) log "submit $tag failed: $out"; continue ;; esac
            echo "$out" > "$ST/sub-$tag"; git -C "$src" rev-parse --short=7 HEAD > "$ST/commit-$tag"
            log "submitted $tag ($lane): $out"
            break   # one entry per lane at a time: its parts run in parallel; the lane's next entry waits for it
        done < "$ST/queue-$lane.txt"
    done

    # server jobs booked for a time: a64fx/jobs/bookings.txt, "<tag> <begin> <end>" (demo.sh book), each submitted once
    git show origin/a64fx-base:a64fx/jobs/bookings.txt > "$ST/bookings.txt" 2>/dev/null && while read -r tag b e; do
        case "$tag" in ""|\#*) continue ;; esac
        [ -f "$ST/book-$tag" ] && continue
        if [ "$b" = check ]; then   # rehearsal of demo.ps1's login-node side, in the background; log in the results branch
            touch "$ST/book-$tag"; mkdir -p "$RES/logs"
            setsid nohup bash "$REPO/a64fx/jobs/demo-check.sh" "$RES/logs/$tag.log" > /dev/null 2>&1 < /dev/null 9>&- &
            log "started $tag"; continue
        fi
        local id; id=$(bash "$REPO/a64fx/jobs/demo.sh" book "$b" "$e" 2>&1 < /dev/null | tail -n 1)
        case "$id" in [0-9]*) echo "$id" > "$ST/book-$tag"; log "booked $tag: job $id, $b to $e"; rm -f "$ST/hb" ;; *) log "booking $tag failed: $id" ;; esac
    done < "$ST/bookings.txt"

    # downloads (fetches.txt), each started once in the background on this node; the log goes to the results branch
    while read -r tag sc; do
        case "$tag" in ""|\#*) continue ;; esac
        [[ "$sc" =~ ^fetch-[a-z0-9-]+\.sh$ ]] && [ -f "$REPO/a64fx/jobs/$sc" ] || continue
        [ -f "$ST/fetch-$tag" ] && continue
        touch "$ST/fetch-$tag"; mkdir -p "$RES/logs"
        setsid nohup bash "$REPO/a64fx/jobs/$sc" > "$RES/logs/$tag-fetch.log" 2>&1 < /dev/null 9>&- &
        log "started $tag $sc"
    done < <(cat "$REPO/a64fx/jobs/fetches.txt" 2>/dev/null)

    # 3. heartbeat every ~6 minutes
    local now; now=$(date +%s)
    local last; last=$(cat "$ST/hb" 2>/dev/null || echo 0)
    if [ $((now - last)) -ge 360 ]; then
        { echo "time    $(date '+%F %T')"; echo "host    $(hostname -s)"; echo "head    $(git -C "$REPO" rev-parse --short=7 HEAD)"; echo "pipe    $(git -C $HOME/llama-pipe rev-parse --short=7 HEAD 2>/dev/null || echo none)";
          echo "home    $(df -h --output=avail,pcent "$HOME" 2>/dev/null | tail -n 1 | xargs) free, used; quota $(lfs quota -h -u "$USER" "$HOME" 2>/dev/null | awk 'NF>=4{q=$2" of "$3} END{print q}')"; [ -n "$FETCH_ERR" ] && echo "fetch   $FETCH_ERR"
          echo "queue:"; squeue -u "$USER" -o '%.10i %.9P %.20j %.2t %.10M %.20S %R' 2>/dev/null; cat "$ST"/book-* 2>/dev/null | sed 's/^/booked job /'; } > "$RES/status.txt"
        echo "$now" > "$ST/hb"
        push_res "heartbeat $(date '+%F %T')"
    fi
    return 0
}

if [ "$1" = "--once" ]; then one_round; exit 0; fi
SELF=$(readlink -f "$0"); SELF_SUM=$(md5sum < "$SELF")
while one_round; do
    sleep 120 9>&-   # the lock's fd must not outlive the daemon in a child: a killed daemon's sleep held it for up to 2 min
    # the repo was fast-forwarded in one_round: pick up a changed autoloop.sh by re-executing it (state lives in files)
    if [ -f "$SELF" ] && [ "$(md5sum < "$SELF")" != "$SELF_SUM" ]; then log "autoloop.sh changed: re-exec"; exec bash "$SELF"; fi
done
