#!/bin/bash
# make-kit.sh <binaries-dir> <out-dir> -- one zip with everything: binaries, scripts, core switch and docs.
# <binaries-dir> holds the .exe files; llama-quantize.exe must be the known-good one (see docs/oryon/BUILD.md).
set -e
B=$(cd "${1:?binaries dir}" && pwd); O=$(mkdir -p "${2:?out dir}" && cd "$2" && pwd)
R=$(cd "$(dirname "$0")/../../.." && pwd); REV=$(git -C "$R" rev-parse --short HEAD)
T=$(mktemp -d); K="$T/oryon-kit-$REV"; mkdir -p "$K/docs"
(cd "$B" && for f in llama-server llama-bench llama-perplexity llama-completion llama-quantize llama-swap-tensor; do test -f $f.exe || { echo "missing $f.exe"; exit 1; }; done && zip -q -9 "$K/oryon-win-arm64-$REV.zip" llama-server.exe llama-bench.exe llama-perplexity.exe llama-completion.exe llama-quantize.exe llama-swap-tensor.exe)
cp -r "$R"/scripts/oryon/{oryon-*.ps1,cpu-classes.ps1,core-switch,model} "$K/"
test -d "$R/docs/oryon/manual" && cp -r "$R/docs/oryon/manual" "$K/"
cp "$R"/docs/oryon/*.md "$K/docs/"; cp -r "$R/docs/oryon/img" "$K/docs/"
rm -f "$O/oryon-kit-$REV.zip"; (cd "$T" && zip -q -r "$O/oryon-kit-$REV.zip" "oryon-kit-$REV"); rm -rf "$T"
(cd "$O" && sha256sum "oryon-kit-$REV.zip")
