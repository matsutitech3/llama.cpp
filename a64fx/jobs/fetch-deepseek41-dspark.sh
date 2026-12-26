#!/bin/bash
# Login node (reaches huggingface.co), started once by the autoloop (fetches.txt): the DSpark drafter of DeepSeek V4.1 Flash (1214), BF16,
# 8.5 GB, into ~/models/deepseek41 beside the model. Approved by the user 2026-12-27 (chat). Prints its header, then ends
# Resumes after an interruption; every file is checked against the SHA-256 that Hugging Face lists for it
R=heabsy/DeepSeek-V4.1-Flash-1214-GGUF; D=$HOME/models/deepseek41; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
df -h "$D" | tail -1; quota -s 2>/dev/null | tail -2
free=$(df -Pk "$D" | awk 'NR==2{print $4}'); [ "$free" -gt 30000000 ] || { say "less than 30 GB free: nothing fetched"; exit 1; }
[ -s LICENSE ] || curl -sL -m 60 -o LICENSE "https://huggingface.co/$R/resolve/main/LICENSE"
for f in dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf; do
  u="https://huggingface.co/$R/resolve/main/$f"
  h=$(curl -sI -m 60 "$u" | tr -d '\r'); want=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ee][Tt]ag: *"\?\([0-9a-f]\{64\}\).*/\1/p'); sz=$(echo "$h" | sed -n 's/^[Xx]-[Ll]inked-[Ss]ize: *//p')
  [ -n "$want" ] || { say "$f: no checksum from the server"; echo "$h" | head -3; exit 1; }
  [ "$sz" = 8506279712 ] || { say "$f: $sz bytes, not the 8506279712 that were approved: nothing fetched"; exit 1; }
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
T="$HOME/llama-sdot/a64fx/tools/gguf-kv.py"
nice python3 "$T" dspark-*.gguf '^(?!tokenizer)' 2>&1 | cut -c1-300
nice python3 "$T" dspark-*.gguf --tensors '.' '^nothing$' 2>/dev/null | cut -c1-160
ls -la dspark-*; echo "== done"
