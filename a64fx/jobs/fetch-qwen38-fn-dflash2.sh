#!/bin/bash
# Login node, started once by the autoloop (fetches.txt): the DFlash-2 drafter of Qwen3.8-Flash-Next, Q8_0 (652 MB), into ~/models/qwen38-fn, for the comparison of drafts that the user asked for on 2026-12-31 (chat).
# Watches the quota: starts only if 50 GiB stay free afterwards, looks again every minute and stops with less than 30 GiB left (other jobs of the account write too); a new start resumes.
# Every file is checked against the SHA-256 on its page of 12-31. Prints the headers, then ends
R=incoai/Qwen3.8-Flash-Next-DFlash2-GGUF; D=$HOME/models/qwen38-fn; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
left() { lfs quota -u "$USER" "$HOME" 2>/dev/null | tr -d '*' | awk 'NF>=4 && $2 ~ /^[0-9]+$/ {l = $4 > 0 ? $4 : $3; print int((l - $2) / 1048576); exit}'; }   # GiB up to the limit
q=$(left); say "quota: ${q:-?} GiB left"; [ -n "$q" ] || { say "the quota cannot be read: nothing fetched"; exit 1; }
for x in "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf 541f4d6ee230747a34d4a2c6890e6e08cc8b19c461226dc1829701a544e46e8a 640000000 665000000"; do
  read f want lo hi <<< "$x"; u="https://huggingface.co/$R/resolve/main/$f"; [ -f "$f" ] && { say "$f is there"; continue; }
  h=$(curl -sI -m 60 "$u" | tr -d '\r'); sum=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ee][Tt]ag: *"\?\([0-9a-f]\{64\}\).*/\1/p'); sz=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ss]ize: *//p')
  [ "$sum" = "$want" ] || { say "$f: the server's checksum is not the approved one (${sum:-none}): nothing fetched"; exit 1; }
  [ "${sz:-0}" -gt $lo ] && [ "$sz" -lt $hi ] || { say "$f: ${sz:-?} bytes, not the size that was approved: nothing fetched"; exit 1; }
  have=$(stat -c %s "$f.part" 2>/dev/null || echo 0); need=$(( (sz - have) / 1073741824 + 1 )); q=$(left)
  [ -n "$q" ] && [ $((q - need)) -ge 50 ] || { say "$f needs $need GiB, ${q:-?} GiB of quota left: fewer than 50 would remain, nothing fetched"; exit 1; }
  say "$f: $sz bytes, $need GiB to go, $q GiB of quota left"
  for try in $(seq 40); do
    nice curl -sSL -C - --speed-limit 100000 --speed-time 60 -o "$f.part" "$u" 2>"$f.err" & c=$!; n=0
    while kill -0 $c 2>/dev/null; do sleep 5; n=$((n + 1)); [ $((n % 12)) = 0 ] || continue; q=$(left)
      [ -z "$q" ] || [ "$q" -ge 30 ] || { kill $c; wait $c 2>/dev/null; say "only $q GiB of quota left: stopped, $f.part is kept"; exit 1; }; [ $((n % 120)) != 0 ] || say "$(stat -c %s "$f.part") bytes, $q GiB of quota left"; done
    wait $c; [ "$(stat -c %s "$f.part" 2>/dev/null)" = "$sz" ] && break; tail -n 1 "$f.err"; sleep 20
  done
  got=$(nice sha256sum "$f.part" | cut -d' ' -f1); [ "$got" = "$want" ] || { say "$f: SHA-256 is $got, wanted $want: not used"; exit 1; }
  mv "$f.part" "$f"; rm -f "$f.err"; say "$f ready"
done
T="$HOME/llama-sdot/a64fx/tools/gguf-kv.py"
nice python3 "$T" Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf '^(?!tokenizer)' 2>&1 | cut -c1-200
say "quota: $(left) GiB left"; ls -la; echo "== done"
