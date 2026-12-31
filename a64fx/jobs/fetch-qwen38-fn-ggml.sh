#!/bin/bash
# Login node, started once by the autoloop (fetches.txt): Qwen3.8-Flash-Next, NVFP4 of ggml-org (129 GB, two parts) and its MTP head, Q8_0 (4.14 GB), into ~/models/qwen38-fn. Approved by the user
# 2026-12-31 (chat), in place of the files of f015. First only the header: stops if the NVFP4 tensors have no scales or the hyper-connections are NVFP4 too. Then waits (up to 12 h) until 50 GiB of
# quota stay free afterwards (part rmB removes the old files), looks again every minute and stops with less than 30 GiB left. Every file is checked against the SHA-256 on its page of 12-31
# f017 stopped at the MTP head: its checksum had been taken from a stored copy of the page (October). The publisher's live listing and the server agree on b6a0b61c..., unchanged since 2026-11-08 (f018)
R=ggml-org/Qwen3.8-Flash-Next-GGUF; D=$HOME/models/qwen38-fn; mkdir -p "$D"; cd "$D" || exit 1; T="$HOME/llama-sdot/a64fx/tools/gguf-kv.py"
say() { echo "$(date '+%F %T') $*"; }
left() { lfs quota -u "$USER" "$HOME" 2>/dev/null | tr -d '*' | awk 'NF>=4 && $2 ~ /^[0-9]+$/ {l = $4 > 0 ? $4 : $3; print int((l - $2) / 1048576); exit}'; }   # GiB up to the limit
q=$(left); say "quota: ${q:-?} GiB left"; [ -n "$q" ] || { say "the quota cannot be read: nothing fetched"; exit 1; }
G=Qwen3.8-Flash-Next-NVFP4-00002-of-00002.gguf; curl -sSL -m 120 -r 0-8388607 -o head.tmp "https://huggingface.co/$R/resolve/main/$G" || exit 1
tl() { python3 "$T" head.tmp --tensors "$1" '^nothing$' 2>/dev/null | cut -c1-140; }
echo "== header"; tl '[.](3|47)[.]'; tl '^[a-z_]+[.](weight|scale)|ple_'
ns=$(tl '[.]scale$' | sed -n 's/^tensors matching: //p'); hc=$(tl 'hc_' | grep -c 'type=40$'); rm -f head.tmp; say "scale tensors: ${ns:-0}; hyper-connections in NVFP4: $hc"
[ "${ns:-0}" -gt 0 ] && [ "$hc" = 0 ] || { say "not a file for us: nothing fetched"; exit 1; }
for i in $(seq 720); do q=$(left); [ $((q - 125)) -ge 50 ] && break; [ $((i % 60)) = 1 ] && say "waiting for space: $q GiB left, 175 needed"; sleep 60; done
for x in "mtp-Qwen3.8-Flash-Next-Q8_0.gguf b6a0b61c66ee705e510c1c100a754dec67cf8dfbaea14cfd14ef1abcf6ac2bb9 4100000000 4180000000" "Qwen3.8-Flash-Next-NVFP4-00001-of-00002.gguf d5a0ebeade26420e23d6b30d8a3314231909180da8234f4300c643fe439c34bb 10000000 12000000" "Qwen3.8-Flash-Next-NVFP4-00002-of-00002.gguf 5c747412c02c0cb3a440dbb66b39a906012184520c730fe580658b121c0c8746 128000000000 130000000000"; do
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
say "quota: $(left) GiB left"; ls -la; echo "== done"
