#!/usr/bin/env bash
# Download candidate benchmark datasets from their official sources, pinned to exact versions.
#
# Safety rules:
#   - Only data files (.json / .jsonl / .tsv / .zip of jsonl) are downloaded. No code from these repos is fetched or run.
#   - No `pip install`, no dataset loader scripts, no Hugging Face `trust_remote_code`.
#   - Zip archives are listed and checked for unsafe paths before extraction, and only *.jsonl members are extracted.
#   - Every file is checked against scripts/datasets.sha256 (created on the first run, verified on later runs).
#
# Usage: scripts/fetch_datasets.sh            (from the repo root)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
SUMS="$ROOT/scripts/datasets.sha256"
mkdir -p "$RAW"

fetch() { # fetch <url> <dest relative to data/raw>
  local url="$1" dest="$RAW/$2"
  mkdir -p "$(dirname "$dest")"
  if [ -s "$dest" ]; then echo "skip (exists): $2"; return; fi
  echo "get: $2"
  curl -fsSL --retry 3 --proto '=https' --tlsv1.2 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

# --- MuSiQue v1.0 (StonyBrookNLP, CC BY 4.0) -----------------------------------------------
# Source: Google Drive file id listed in the official repo's download_data.sh
#   https://github.com/StonyBrookNLP/musique/blob/922ac98f19a201998dbdae6d7f2887a5258dbdeb/download_data.sh
fetch "https://drive.usercontent.google.com/download?id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h&export=download&confirm=t" \
      "musique/musique_v1.0.zip"

# --- MultiHop-RAG (Tang & Yang, COLM 2024, ODC-BY) ------------------------------------------
# Source: authors' Hugging Face dataset (linked from the official GitHub README), pinned revision.
MHR_REV="71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
fetch "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/$MHR_REV/MultiHopRAG.json" "multihop_rag/MultiHopRAG.json"
fetch "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/$MHR_REV/corpus.json"       "multihop_rag/corpus.json"

# --- FRAMES (Google, Apache-2.0) -------------------------------------------------------------
FRAMES_REV="58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef"
fetch "https://huggingface.co/datasets/google/frames-benchmark/resolve/$FRAMES_REV/test.tsv" "frames/test.tsv"

# --- FanOutQA (Zhu et al., ACL 2024, MIT code / data license in repo) ------------------------
# Questions only. The corpus is a pinned Wikipedia snapshot that would be fetched separately.
FOQA_REV="989f4c40d9deea1ecb0897d7a17a9c0fe20d5c33"
fetch "https://raw.githubusercontent.com/zhudotexe/fanoutqa/$FOQA_REV/fanoutqa/data/fanout-final-dev.json" "fanoutqa/fanout-final-dev.json"
fetch "https://raw.githubusercontent.com/zhudotexe/fanoutqa/$FOQA_REV/fanoutqa/data/LICENSE"               "fanoutqa/LICENSE"

# --- Safe extraction of the MuSiQue zip --------------------------------------------------------
ZIP="$RAW/musique/musique_v1.0.zip"
if ! ls "$RAW"/musique/data/*.jsonl >/dev/null 2>&1; then
  # Refuse absolute paths or parent-directory traversal inside the archive.
  if unzip -Z1 "$ZIP" | grep -Eq '(^/|(^|/)\.\.(/|$))'; then
    echo "ERROR: unsafe path in $ZIP, refusing to extract" >&2; exit 1
  fi
  unzip -q -o "$ZIP" '*.jsonl' -x '__MACOSX/*' -d "$RAW/musique"
fi

# --- Checksums ----------------------------------------------------------------------------------
cd "$RAW"
FILES="musique/musique_v1.0.zip multihop_rag/MultiHopRAG.json multihop_rag/corpus.json frames/test.tsv fanoutqa/fanout-final-dev.json"
if [ -f "$SUMS" ]; then
  shasum -a 256 -c "$SUMS"
else
  # shellcheck disable=SC2086
  shasum -a 256 $FILES > "$SUMS"
  echo "Recorded checksums in scripts/datasets.sha256 (commit it; later runs verify against it)."
fi
echo "done. Data is in data/raw/"
