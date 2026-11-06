#!/usr/bin/env bash
# Download the embedding model and reranker (ADR-0006) from the official BAAI repositories at
# pinned revisions.
#
# Safety rules (ADR-0006 section 2):
#   - Only data files are fetched: safetensors weights, JSON configs and tokenizer files.
#     No pickle weights (pytorch_model.bin) and no code from the model repositories.
#   - Every file is checked against scripts/models.sha256. The weight checksums there are the
#     SHA-256 values Hugging Face publishes for the pinned revisions.
#
# Usage: scripts/fetch_models.sh            (from the repo root)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/models"
SUMS="$ROOT/scripts/models.sha256"

fetch_model() { # fetch_model <repo> <revision> <files...>
  local repo="$1" rev="$2"; shift 2
  local dir="$DEST/${repo//\//_}"
  mkdir -p "$dir"
  for f in "$@"; do
    local out="$dir/$f"
    mkdir -p "$(dirname "$out")"
    if [ ! -s "$out" ]; then
      echo "get: $repo@${rev:0:8} $f"
      curl -fsSL --retry 3 --proto '=https' --tlsv1.2 -o "$out.part" "https://huggingface.co/$repo/resolve/$rev/$f"
      mv "$out.part" "$out"
    fi
  done
  echo "$repo@$rev" > "$dir/REVISION"
}

fetch_model BAAI/bge-base-en-v1.5 a5beb1e3e68b9ab74eb54cfd186867f64f240e1a \
  config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json \
  vocab.txt modules.json 1_Pooling/config.json
fetch_model BAAI/bge-reranker-base 2cfc18c9415c912f9d8155881c133215df768a70 \
  config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json
# Candidate B3 reranker, tested on the tuning set (ADR-0007 section 3, revisited).
fetch_model BAAI/bge-reranker-large 55611d7bca2a7133960a6d3b71e083071bbfc312 \
  config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json

# Verify every fetched file against the committed checksums.
cd "$DEST"
fail=0
while read -r sum path; do
  [ -z "$sum" ] && continue
  got="$(shasum -a 256 "$path" | cut -d' ' -f1)"
  if [ "$got" != "$sum" ]; then echo "CHECKSUM MISMATCH: $path"; fail=1; fi
done < "$SUMS"
# Every file on disk must be listed (nothing unverified is used).
find . -type f ! -name REVISION ! -name '*.part' | sed 's|^\./||' | sort | while read -r path; do
  grep -q "  $path\$" "$SUMS" || { echo "NOT IN CHECKSUM LIST: $path"; exit 1; }
done || fail=1
[ "$fail" = 0 ] && echo "models: all checksums verified" || { echo "models: verification FAILED"; exit 1; }
