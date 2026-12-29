#!/bin/bash
# Login node (reaches huggingface.co), started once by the autoloop (fetches.txt): the DSpark drafter of Inkling 2 Mini, unsloth's Q8_0 GGUF (504 MB), into ~/models/inkling2-mini.
# Approved by the user 2026-12-29 14:21 (chat). One file only; the revision and the SHA-256 that Hugging Face lists are printed and checked
R=unsloth/Inkling-2-Mini-GGUF; D=$HOME/models/inkling2-mini; mkdir -p "$D"; cd "$D" || exit 1
say() { echo "$(date '+%F %T') $*"; }
free=$(df -Pk "$D" | awk 'NR==2{print $4}'); [ "$free" -gt 20000000 ] || { say "less than 20 GB free: nothing fetched"; exit 1; }
V=$(curl -fsSL -m 60 "https://huggingface.co/api/models/$R" | python3 -c 'import json, sys; print(json.load(sys.stdin)["sha"])') || exit 1
case $V in *[!0-9a-f]*|"") say "no revision"; exit 1 ;; esac
L=$(curl -fsSL -m 60 "https://huggingface.co/api/models/$R/tree/$V?recursive=true" | python3 -c '
import json, sys
for f in json.load(sys.stdin):
    if "dspark" in f["path"].lower(): print(f["path"], f["size"], (f.get("lfs") or {}).get("oid", "-"))')
say "$R at $V, drafter files:"; echo "$L"
set -- $(echo "$L" | grep -i "q8_0" | grep -vi "old" | grep -E "^[A-Za-z0-9._/-]+\.gguf(_file)? [0-9]+ [0-9a-f]{64}$"); [ $# = 3 ] || { say "not exactly one Q8_0 file: nothing fetched"; exit 1; }
p=$1 sz=$2 want=$3 f=dspark-Inkling-2-Mini-Q8_0.gguf; [ "$sz" -lt 600000000 ] || { say "$p is $sz bytes, more than was approved: not fetched"; exit 1; }
if [ ! -f "$f" ]; then
  say "$p: $sz bytes"
  for try in $(seq 40); do nice curl -sSL -C - --speed-limit 100000 --speed-time 60 -o "$f.part" "https://huggingface.co/$R/resolve/$V/$p" 2>"$f.err"; [ "$(stat -c %s "$f.part" 2>/dev/null)" = "$sz" ] && break; tail -1 "$f.err"; sleep 20; done
  got=$(nice sha256sum "$f.part" | cut -d' ' -f1); [ "$got" = "$want" ] || { say "$f: SHA-256 is $got, wanted $want: not used"; exit 1; }
  mv "$f.part" "$f"; rm -f "$f.err"
fi
say "$f ready, SHA-256 $want"; python3 - "$f" <<'P'
# names, shapes and metadata: what the graph has to know
import struct, sys
f = open(sys.argv[1], "rb"); u = lambda c: struct.unpack("<" + c, f.read(struct.calcsize(c)))[0]; st = lambda: f.read(u("Q")).decode("utf-8", "replace")
f.read(4); u("I"); nt, nk = u("Q"), u("Q"); T = "BbHhIif?"
def val(t):
    if t == 8: return st()
    if t == 9: e, n = u("I"), u("Q"); a = [val(e) for _ in range(n)]; return a if n <= 32 else "%d values" % n
    return u(T[t]) if t < 8 else u({10: "Q", 11: "q", 12: "d"}[t])
for _ in range(nk): k = st(); print(" ", k, "=", str(val(u("I")))[:200])
for _ in range(nt): n = st(); d = [u("Q") for _ in range(u("I"))]; print("   ", n, d, "type", u("I")); u("Q")
P
ls -la; echo "== done"
