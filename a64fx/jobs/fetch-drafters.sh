#!/bin/bash
# Run on the login node (it reaches huggingface.co): fetch the post-Dec-7 MTP head and the DFlash2 drafters into ~/models.
set -u
mkdir -p ~/models/drafters && cd ~/models/drafters || exit 1
get() { local url=$1 out=$2; if [ -s "$out" ]; then echo "have $out"; else curl -fL --retry 3 -C - -o "$out" "$url" && echo "got $out"; fi; }
get https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q4_0.gguf       ggml-mtp-Qwen4-35B-A3B-Q4_0.gguf
get https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf   unsloth-dflash-Qwen4-35B-A3B-Q8_0.gguf
get https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf unsloth-dflash-Qwen4-35B-A3B-Q4_K_M.gguf
ls -l ~/models/drafters
