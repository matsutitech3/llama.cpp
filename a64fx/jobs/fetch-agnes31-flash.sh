#!/bin/bash
# Login node, started once by the autoloop (fetches.txt): Agnes 3.1 Flash (Agnes AI, Apache 2.0), Q4_K_M with 8-bit shared experts, attention and hyper-connections, 38.7 GB, into ~/models/agnes31. Approved by
# the user 2027-01-01 (chat), to be deleted once the file converted from it works. First only the header: stops if it is not a qwen4exp file with 48 layers. Stops if less than 15 GiB of quota would stay
# free. Checked against the SHA-256 on its page of 2027-01-01. Then: which tensors of the looped layers 16 .. 27 (4 layers, 3 times) are the same bytes
R=Preyazz/Agnes-3.1-Flash-GGUF; D=$HOME/models/agnes31; mkdir -p "$D"; cd "$D" || exit 1; T="$HOME/llama-sdot/a64fx/tools"
say() { echo "$(date '+%F %T') $*"; }
left() { lfs quota -u "$USER" "$HOME" 2>/dev/null | tr -d '*' | awk 'NF>=4 && $2 ~ /^[0-9]+$/ {l = $4 > 0 ? $4 : $3; print int((l - $2) / 1048576); exit}'; }   # GiB up to the limit
q=$(left); say "quota: ${q:-?} GiB left"; [ -n "$q" ] || { say "the quota cannot be read: nothing fetched"; exit 1; }
G=Agnes-3.1-Flash-Q4_K_M.gguf
if [ ! -f $G ]; then curl -sSL -m 120 -r 0-25165823 -o head.tmp "https://huggingface.co/$R/resolve/main/$G" || exit 1; else head -c 25165824 $G > head.tmp; fi
python3 $T/gguf-kv.py head.tmp --tensors '^(blk[.](0|2|3|16|47|48)[.]|[a-z_]+[.])' '^general[.](arch|name|file)|block_count|expert|embedding_length|context_length|loop|hyper|nextn|head_count' > head.txt 2>&1; rm -f head.tmp; cut -c1-150 head.txt | head -n 230
grep -q '^general.architecture = qwen4exp' head.txt && grep -qE 'block_count = (48|49)$' head.txt || { say "not a file for us: nothing fetched"; exit 1; }
for x in "Agnes-3.1-Flash-Q4_K_M.gguf 061654ce221a73874615d5ede66f7c393c60d05d060743d656fd8f16dec060ed 38500000000 39000000000"; do
  read f want lo hi <<< "$x"; u="https://huggingface.co/$R/resolve/main/$f"; [ -f "$f" ] && { say "$f is there"; continue; }
  h=$(curl -sI -m 60 "$u" | tr -d '\r'); sum=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ee][Tt]ag: *"\?\([0-9a-f]\{64\}\).*/\1/p'); sz=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ss]ize: *//p')
  [ "$sum" = "$want" ] || { say "$f: the server's checksum is not the approved one (${sum:-none}): nothing fetched"; exit 1; }
  [ "${sz:-0}" -gt $lo ] && [ "$sz" -lt $hi ] || { say "$f: ${sz:-?} bytes, not the size that was approved: nothing fetched"; exit 1; }
  have=$(stat -c %s "$f.part" 2>/dev/null || echo 0); need=$(( (sz - have) / 1073741824 + 1 )); q=$(left)
  [ -n "$q" ] && [ $((q - need)) -ge 15 ] || { say "$f needs $need GiB, ${q:-?} GiB of quota left: fewer than 15 would remain, nothing fetched"; exit 1; }
  say "$f: $sz bytes, $need GiB to go, $q GiB of quota left"
  for try in $(seq 40); do
    nice curl -sSL -C - --speed-limit 100000 --speed-time 60 -o "$f.part" "$u" 2>"$f.err" & c=$!; n=0
    while kill -0 $c 2>/dev/null; do sleep 5; n=$((n + 1)); [ $((n % 12)) = 0 ] || continue; q=$(left)
      [ -z "$q" ] || [ "$q" -ge 12 ] || { kill $c; wait $c 2>/dev/null; say "only $q GiB of quota left: stopped, $f.part is kept"; exit 1; }; [ $((n % 120)) != 0 ] || say "$(stat -c %s "$f.part") bytes, $q GiB of quota left"; done
    wait $c; [ "$(stat -c %s "$f.part" 2>/dev/null)" = "$sz" ] && break; tail -n 1 "$f.err"; sleep 20
  done
  got=$(nice sha256sum "$f.part" | cut -d' ' -f1); [ "$got" = "$want" ] || { say "$f: SHA-256 is $got, wanted $want: not used"; exit 1; }
  mv "$f.part" "$f"; rm -f "$f.err"; say "$f ready"
done
python3 $T/gguf-twins.py $G 16 4 3
say "quota: $(left) GiB left"; ls -la; echo "== done"
