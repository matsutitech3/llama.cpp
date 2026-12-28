#!/bin/bash
# Login node (reaches huggingface.co), started once by the autoloop (fetches.txt): Inkling 2 Mini (looped MoE, 26.4B, Apache 2.0), ggml-org's IQ4_NL file (17.63 GB, revision pinned),
# into ~/models/inkling2-mini. Approved by the user 2026-12-29 01:02 (chat). The other files (NVFP4, Q8_0, BF16, vision): not fetched
# Resumes after an interruption; checked against the SHA-256 that Hugging Face lists for it
R=ggml-org/Inkling-2-Mini-GGUF; V=0bdc580634ceac4c4d921f452777bf44228de9af; D=$HOME/models/inkling2-mini; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
df -h "$D" | tail -1; quota -s 2>/dev/null | tail -2
free=$(df -Pk "$D" | awk 'NR==2{print $4}'); [ "$free" -gt 40000000 ] || { say "less than 40 GB free: nothing fetched"; exit 1; }
curl -fsSL -m 60 -o README.md "https://huggingface.co/$R/resolve/$V/README.md"
f=Inkling-2-Mini-IQ4_NL.gguf; u="https://huggingface.co/$R/resolve/$V/$f"
h=$(curl -sI -m 60 "$u" | tr -d '\r'); want=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ee][Tt]ag: *"\?\([0-9a-f]\{64\}\).*/\1/p'); sz=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ss]ize: *//p')
[ -n "$want" ] || { say "$f: no checksum from the server"; echo "$h" | head -3; exit 1; }
[ "$sz" -lt 18500000000 ] || { say "$f is $sz bytes, more than was approved: not fetched"; exit 1; }
if [ ! -f "$f" ]; then
  say "$f: $sz bytes"
  for try in $(seq 40); do
    nice curl -sSL -C - --speed-limit 100000 --speed-time 60 -o "$f.part" "$u" 2>"$f.err"; [ "$(stat -c %s "$f.part" 2>/dev/null)" = "$sz" ] && break; tail -1 "$f.err"; sleep 20
  done
  got=$(nice sha256sum "$f.part" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { say "$f: SHA-256 is $got, wanted $want: not used"; exit 1; }
  mv "$f.part" "$f"; rm -f "$f.err"
fi
say "$f ready, SHA-256 $want"; cat README.md; ls -la; echo "== done"
