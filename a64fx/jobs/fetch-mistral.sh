#!/bin/bash
# Login node (reaches huggingface.co), started once by the autoloop (fetches.txt): Mistral 5 Nano preview, ggml-org's GGUF of the native
# MXFP4 weights (53.4 GB) and its MTP head (3.5 GB), with the licence, into ~/models/nemochonk. Approved by the user 2026-12-26.
# Resumes after an interruption; every file is checked against the SHA-256 that Hugging Face lists for it
R=ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF; D=$HOME/models/nemochonk; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
df -h "$D" | tail -1; quota -s 2>/dev/null | tail -2
free=$(df -Pk "$D" | awk 'NR==2{print $4}'); [ "$free" -gt 75000000 ] || { say "less than 75 GB free: nothing fetched"; exit 1; }
curl -sL -m 60 -o LICENSE.md "https://huggingface.co/$R/resolve/main/LICENSE.md"
for f in NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; do
  u="https://huggingface.co/$R/resolve/main/$f"
  h=$(curl -sI -m 60 "$u" | tr -d '\r'); want=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ee][Tt]ag: *"\?\([0-9a-f]\{64\}\).*/\1/p'); sz=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ss]ize: *//p')
  [ -n "$want" ] || { say "$f: no checksum from the server"; echo "$h" | head -3; exit 1; }
  if [ ! -f "$f" ]; then
    say "$f: $sz bytes"
    for try in $(seq 40); do
      nice curl -sSL -C - --speed-limit 100000 --speed-time 60 -o "$f.part" "$u" 2>"$f.err"; [ "$(stat -c %s "$f.part" 2>/dev/null)" = "$sz" ] && break; tail -1 "$f.err"; sleep 20
    done
    got=$(nice sha256sum "$f.part" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { say "$f: SHA-256 is $got, wanted $want: not used"; exit 1; }
    mv "$f.part" "$f"; rm -f "$f.err"
  fi
  say "$f ready, SHA-256 $want"
done
ls -la; echo "== done"
