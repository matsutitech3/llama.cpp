#!/bin/bash
# What demo.ps1 does, up to the tunnel, run on the login node by autoloop.sh ("<tag> check" in bookings.txt): demo.sh start, chat requests
# through the address it returns, demo.sh stop (its own job only; a booking that waits is left alone). Never writes the key.
OUT=$1; T=$SECONDS; DS=$HOME/llama-sdot/a64fx/jobs/demo.sh; TMP=$(mktemp -d)
say() { echo "$(date '+%T') $*" >> "$OUT"; }
echo "== demo check on $(hostname -s) $(date '+%F %T')" > "$OUT"
L=$(timeout 3600 bash -l "$DS" start 1 2>> "$OUT" | grep '^DEMO ' | tail -n 1)
if [ -z "$L" ]; then say "FAILED: no server"; tail -n 25 "$(ls -t "$HOME"/srv-qwen4-*.log 2>/dev/null | head -n 1)" 2>/dev/null | grep -v -i 'api.key' | cut -c1-200 >> "$OUT"
else
  read -r _ A P K J E <<< "$L"; say "ready after $((SECONDS - T)) s: $A:$P, job $J, until $E"
  for i in 1 2 3; do
    curl --noproxy '*' -s -m 180 "http://$A:$P/v1/chat/completions" -H "Authorization: Bearer $K" -H 'Content-Type: application/json' -d '{"model":"qwen4-35b-a3b","max_tokens":300,"messages":[{"role":"user","content":"Explain in one paragraph what an A64FX processor is."}]}' > "$TMP/a"
    R=$(python3 -c 'import sys,json; j=json.load(open(sys.argv[1])); t=j["timings"]; m=j["choices"][0]["message"]; print("%d tokens, %.1f tok/s: %s" % (t["predicted_n"], t["predicted_per_second"], ((m.get("content") or m.get("reasoning_content") or "")[:80]).replace("\n"," ")))' "$TMP/a" 2>/dev/null)
    say "answer $i: ${R:-FAILED $(head -c 200 "$TMP/a")}"
  done
  say "without the key: HTTP $(curl --noproxy '*' -s -m 10 -o /dev/null -w '%{http_code}' "http://$A:$P/v1/chat/completions" -d '{}')"
fi
bash -l "$DS" status 2>&1 | grep srv- | sed 's/^/   /' >> "$OUT"
bash -l "$DS" stop 2>> "$OUT"; sleep 5; bash -l "$DS" status 2>&1 | grep srv- | sed 's/^/   after stop: /' >> "$OUT"
say "== done"; rm -rf "$TMP"
