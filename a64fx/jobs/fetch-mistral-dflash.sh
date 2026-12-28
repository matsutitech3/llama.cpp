#!/bin/bash
# Login node (reaches huggingface.co), started once by the autoloop (fetches.txt): the DFlash-2 drafter of Mistral 5 Nano (NemoChonk), TensorFold's
# BF16 safetensors (1.84 GB, revision pinned), into ~/models/nemochonk/dflash2. Approved by the user 2026-12-28 (chat)
# Resumes after an interruption; the weights are checked against the SHA-256 that Hugging Face lists for them
R=TensorFold/NemoChonk-Nano-95B-A7B-DFlash2; V=58774b4a72a121a0ed1dfdb33de1504649b11a3f; D=$HOME/models/nemochonk/dflash2; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
df -h "$D" | tail -1; quota -s 2>/dev/null | tail -2
free=$(df -Pk "$D" | awk 'NR==2{print $4}'); [ "$free" -gt 20000000 ] || { say "less than 20 GB free: nothing fetched"; exit 1; }
for f in LICENSE.md README.md config.json; do curl -fsSL -m 60 -o $f "https://huggingface.co/$R/resolve/$V/$f" || { say "$f not fetched"; exit 1; }; done
f=model.safetensors; u="https://huggingface.co/$R/resolve/$V/$f"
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
# what the converter and the graph have to know
cat config.json; python3 - <<'P'
import json, struct
f = open("model.safetensors", "rb"); h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]).decode())
print("metadata", h.pop("__metadata__", None))
for k in sorted(h): print("  ", k, h[k]["dtype"], h[k]["shape"])
P
which python3 uv; python3 -V; python3 -c "import numpy; print('numpy', numpy.__version__)"; python3 -c "import torch; print('torch', torch.__version__)"
ls -la; echo "== done"
