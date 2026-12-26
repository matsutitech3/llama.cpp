#!/bin/bash
# Login node, started once by the autoloop (fetches.txt): DeepSeek V4.1 Flash (1214), experts in the native MXFP4, other matrices q8_0, Engram
# table q4_K: 8 parts, 408.5 GB, into ~/models/deepseek41. Approved by the user 2026-12-26. Resumes after an interruption; every part is
# checked against the SHA-256 that Hugging Face lists for it
R=heabsy/DeepSeek-V4.1-Flash-1214-GGUF; V=MXFP4-T4; D=$HOME/models/deepseek41; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
df -h "$D" | tail -1; lfs quota -h -u "$USER" "$D" 2>/dev/null | head -5
free=$(df -Pk "$D" | awk 'NR==2{print $4}'); [ "$free" -gt 500000000 ] || { say "less than 500 GB free: nothing fetched"; exit 1; }
curl -sL -m 60 -o LICENSE "https://huggingface.co/$R/resolve/main/LICENSE"
L=$(curl -sL -m 60 "https://huggingface.co/api/models/$R/tree/main/$V" | python3 -c '
import json, re, sys
f = [(x["path"], x["size"]) for x in json.load(sys.stdin) if re.fullmatch(r"MXFP4-T4/DeepSeek-V4\.1-Flash-1214-[A-Za-z0-9-]*\d{5}-of-00008\.gguf", x["path"])]
assert len(f) == 8 and sum(s for _, s in f) < 420e9, (len(f), sum(s for _, s in f))
print(*(p.split("/")[1] for p, _ in sorted(f)))') || { say "the file list is not the expected 8 parts of 408.5 GB: nothing fetched"; exit 1; }
for f in $L; do
  u="https://huggingface.co/$R/resolve/main/$V/$f"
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
