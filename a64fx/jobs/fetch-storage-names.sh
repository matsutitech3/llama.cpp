#!/bin/bash
# Login node: what the other model files of this project are, and what fills the results clone and the cache; read only, about a minute. Names outside this project are not printed
cd "$HOME" || exit 1
echo "== models"; find models -type f -size +100M -printf '%s %AY-%Am-%Ad %p\n' 2>/dev/null | grep -viE 'deepseek-v4' | sort -rn | awk '{p=$3; k=tolower(p) ~ /qwen|nemochonk|muse|inkling|agnes|dflash|dspark|kld/; printf "%8.1f GB  read %s  %s\n", $1/1073741824, $2, k ? p : "(another file)"}'
echo "== kld"; du -sh models/kld 2>/dev/null
echo "== results clone"; git -C llama-sdot-results count-objects -vH 2>/dev/null; git -C llama-sdot-results branch --show-current; git -C llama-sdot-results worktree list 2>/dev/null | wc -l; find llama-sdot-results/.git -name 'tmp_*' -printf '%s\n' 2>/dev/null | awk '{n++; s+=$1} END{printf "%d temporary files, %.1f GB\n", n, s/1073741824}'
echo "== cache"; du -xk --max-depth=1 .cache 2>/dev/null | sort -rn | awk '$1 > 100000 {n=$2; sub(/.*\//, "", n); printf "%8.1f GB  %s\n", $1/1048576, n ~ /^(\.cache|huggingface|pip|uv|ccache|vscode-cpptools|conda|torch|go-build|npm|bazel|JetBrains|llama\.cpp)$/ ? n : "(another)"}'
echo "== done"
