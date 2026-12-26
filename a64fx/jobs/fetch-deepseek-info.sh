#!/bin/bash
# Login node, started once by the autoloop: DeepSeek V4.1 Flash hyperparameters and tensor types (reads the GGUF headers only)
cd "$HOME/models/deepseek41" || exit 1
T="$HOME/llama-sdot/a64fx/tools/gguf-kv.py"
F=$(ls *00001-of-*.gguf | head -1)
nice python3 "$T" "$F" '^general\.(name|file_type|size_label)' '^deepseek41\.(block|embedding|expert|feed|context|vocab|attention|hyper|rope|per_layer|ple|engram|swiglu)' '^split' 2>&1 | cut -c1-420 | grep -v token_map
echo "== tensors of all parts: layers 0, 1, 2, 3, 8, 20 and the last, and those outside the layers"
for p in *.gguf; do nice python3 "$T" "$p" --tensors '^(?!blk\.)|^blk\.(0|1|2|3|8|20|42|45|60)\.' '^nothing$' 2>/dev/null | grep -v '^gguf v' | cut -c1-200; done
echo "== done"
