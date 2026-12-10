#!/usr/bin/env python3
# List files of a Hugging Face model repo with size and last-commit date (Python 3.6 compatible).
# usage: hf-ls.py REPO [REGEX]      e.g. hf-ls.py ggml-org/Qwen4-35B-A3B-GGUF mtp
import json, re, sys, urllib.request
repo = sys.argv[1]
pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else ".", re.I)
url = "https://huggingface.co/api/models/%s/tree/main?recursive=true&expand=true" % repo
try:
    items = json.loads(urllib.request.urlopen(url, timeout=30).read().decode())
except Exception as e:
    sys.exit("cannot reach huggingface.co from this node: %s" % e)
for it in items:
    if it.get("type") == "file" and pat.search(it["path"]):
        lc = it.get("lastCommit") or {}
        print("%10.2f MB  %s  %s  %s" % (it.get("size", 0) / 1e6, (lc.get("date") or "?")[:16], it["path"], (lc.get("title") or "")[:50]))
