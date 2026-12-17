#!/bin/bash
# Print the results Claude has not received yet (the parts listed in a64fx/jobs/pending.txt), on the login node.
#   bash a64fx/jobs/collect-pending.sh          print what is there now
#   bash a64fx/jobs/collect-pending.sh --wait   first wait until none of your jobs is queued or running
# For each part: its newest log for that commit, or why there is none (queued / running / never submitted / build failed).
cd "$(dirname "$0")/../.." || exit 1
git pull -q origin a64fx-base 2>/dev/null
LIST=a64fx/jobs/pending.txt
[ "$1" = "--wait" ] && while squeue -h -u "$USER" | grep -q .; do sleep 30; done

echo "== repo at $(git log --oneline -1 | cut -c1-60)"
echo "== your jobs in the queue:"; squeue -u "$USER" -o "%.10i %.14j %.8T %.10M %R" | sed 's/^/   /'
HEAD7=$(git rev-parse --short=7 HEAD)
missing=""
while read -r P C; do
  case "$P" in ""|\#*) continue;; esac
  # the commit it was pushed in, or the current one (a part resubmitted after newer pushes logs the newer commit)
  # C may list several commits (c1,c2): a part submitted before or after a later push of the same part
  pat="-e part\ $P\ commit\ $HEAD7"; for c in ${C//,/ }; do pat="$pat -e part\ $P\ commit\ $c"; done
  L=$(eval grep -l $pat ~/sdot-verify-*.log 2>/dev/null | tail -n 1)
  if [ -n "$L" ]; then
    echo "##### $P (commit $C) $L"
    cat "$L"
    grep -q "^== done" "$L" || echo "##### NOTE: $P log has no '== done' line: still running, killed, or failed part-way"
  else
    echo "##### $P (commit $C): NO LOG"
    missing="$missing $P"
  fi
done < "$LIST"

if [ -n "$missing" ]; then
  echo "== missing:$missing"
  # newest build log: did the build at that commit fail?
  B=$(ls -t ~/sdot-build-*.log 2>/dev/null | head -n 1)
  if [ -n "$B" ]; then
    echo "== newest build log $B (last lines):"; tail -n 8 "$B" | sed 's/^/   /'
    grep -qiE "error|FAILED" "$B" && echo "   (the build log contains errors)"
  fi
  echo "== newest verify logs (part / commit in their first line):"
  ls -t ~/sdot-verify-*.log 2>/dev/null | head -n 6 | while read -r f; do echo "   $f: $(head -n 1 "$f" | cut -c1-110)"; done
  echo "If a part is missing and nothing is queued, it was not submitted (or its job failed before writing a log):"
  echo "   SDOT_EXCLUDE=fx01,fx09,fx30 PARTS=\"$(echo $missing)\" bash a64fx/jobs/submit-verify.sh"
fi
