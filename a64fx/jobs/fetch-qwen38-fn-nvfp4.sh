#!/bin/bash
# Login node, started once by the autoloop (fetches.txt): Qwen3.8-Flash-Next, NVFP4 (100 GB) and its MTP head (2.36 GB), into ~/models/qwen38-fn. Approved by the user 2026-12-31 (chat),
# "but watch for quota": starts only if 50 GiB stay free afterwards, looks again every minute and stops with less than 30 GiB left (other jobs of the account write too); a new start resumes.
# Every file is checked against the SHA-256 on its page of 12-31. Prints the headers, then ends
R=WhiskyAKM/Qwen3.8-Flash-Next-NVFP4-GGUF; D=$HOME/models/qwen38-fn; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
left() { lfs quota -u "$USER" "$HOME" 2>/dev/null | tr -d '*' | awk 'NF>=4 && $2 ~ /^[0-9]+$/ {l = $4 > 0 ? $4 : $3; print int((l - $2) / 1048576); exit}'; }   # GiB up to the limit
q=$(left); say "quota: ${q:-?} GiB left"; [ -n "$q" ] || { say "the quota cannot be read: nothing fetched"; exit 1; }
for x in "mtp-nvfp4.gguf a8903bd212d88cf762ec3ac7c9532d3144a35c13fad523bc9be70285032edf87 2355000000 2365000000" "qwen3.8-flash-next-nvfp4.gguf ae8eb5df1191b5dde4e26b0104a67a5bd2635d59f3608c74cf7b10dc5343bf5b 99000000000 101000000000"; do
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
for f in mtp-nvfp4.gguf qwen3.8-flash-next-nvfp4.gguf; do echo "== $f"; nice python3 "$T" $f '^(?!tokenizer)' 2>&1 | cut -c1-200; nice python3 "$T" $f --tensors '(^|\.)(0|2|3|47|48)\.|^[a-z_]+\.weight|ple' '^nothing$' 2>/dev/null | cut -c1-140 | head -n 170; done
say "quota: $(left) GiB left"; ls -la; echo "== done"
