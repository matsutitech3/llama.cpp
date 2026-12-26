#!/bin/bash
# Login node, started once by the autoloop: sizes in the home directory, read only (nothing is deleted). Only names of this project appear in
# the log, which goes to GitHub; everything else is summed up. The full listing stays in ~/storage-report.txt
cd "$HOME" || exit 1
lfs quota -h -u "$USER" "$HOME" 2>/dev/null | tail -1
nice du -xk --max-depth=2 . 2>/dev/null | sort -rn > "$HOME/storage-report.txt"; find . -maxdepth 1 -type f -printf '%k\t%p\n' 2>/dev/null | sort -rn | head -40 >> "$HOME/storage-report.txt"
chmod 600 "$HOME/storage-report.txt"
echo "== folders of this project"
awk '$1 > 100000' "$HOME/storage-report.txt" | grep -E '^[0-9]+\s+\./(models|llama-[a-z0-9-]+|autoloop|dsp?[a-z0-9]+-[0-9]+|\.cache)(/(deepseek41|nemochonk|drafters|build[a-z0-9-]*|\.git))?$' | awk '{printf "%8.1f GB  %s\n", $1/1048576, $2}'
echo "== models"
find models -type f -size +100M -printf '%s %TY-%Tm-%Td %AY-%Am-%Ad %p\n' 2>/dev/null | grep -iE 'qwen4|nemochonk|deepseek-v4' | sort -rn | awk '{printf "%8.1f GB  written %s  read %s  %s\n", $1/1073741824, $2, $3, $4}'
find models -type f -size +100M -printf '%s %p\n' 2>/dev/null | grep -viE 'qwen4|nemochonk|deepseek-v4' | awk '{n++; s+=$1} END{printf "%8.1f GB  in %d other model files (named in ~/storage-report.txt only)\n", s/1073741824, n}'
find models -type f -size +100M -printf '%s %TY-%Tm-%Td %p\n' 2>/dev/null | sort -rn >> "$HOME/storage-report.txt"
echo "== our job files directly in the home directory"
for p in 'sdot-verify-*.log' 'sdot-build*-*.log'; do find . -maxdepth 1 -name "$p" -printf '%k\n' | awk -v p="$p" '{n++; s+=$1} END{printf "%8.2f GB  %d files %s\n", s/1048576, n, p}'; done
echo "== all of the rest, by size (names in ~/storage-report.txt)"
find . -mindepth 1 -maxdepth 1 ! -name models ! -name 'llama-*' ! -name 'sdot-*' -printf '%f\0' | xargs -0 -I{} nice du -xsk "./{}" 2>/dev/null | sort -rn | awk '{s+=$1; if ($1 > 1048576) printf "%8.1f GB  other item %d\n", $1/1048576, ++n} END{printf "%8.1f GB  together\n", s/1048576}'
echo "== done"
