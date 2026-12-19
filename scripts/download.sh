#!/bin/bash
# Download all data and models needed for POSH reproduction.
#
# Estimated total download size: ~38 GB (+66 GB with DOWNLOAD_VARIANT_MODELS=1)
#   - Qwen3-14B model: ~28 GB
#   - Maverick coref model: ~500 MB
#   - DeBERTa v3 large encoder for Maverick: ~1.4 GB
#   - DOCENT artwork images + references (optional resource, unused by the
#     packaged method): ~6 GB
#   - spaCy transformer model: ~436 MB
#   - Qwen3-32B (only with DOWNLOAD_VARIANT_MODELS=1; the larger-QA-judge
#     variant in hardening/): ~66 GB
#
# The DOCENT human judgments are NOT downloaded here. The gym ships its own
# artwork-level split of them (built once by eval/test/build_split.py from the
# public amitha/docent-eval-coarse and amitha/docent-eval-granular datasets):
#   data/docent_coarse/descriptions.jsonl   every description to score (no labels)
#   data/docent_coarse/train_pairs.jsonl    visible train-artwork judgments
#   data/docent_granular/train_spans.jsonl  visible train-artwork span judgments
# Hidden test labels live only in eval/test/.

set -e
cd /home/user

mkdir -p data/downloads checkpoints

download_hf_repo() {
    local repo_id="$1"
    local repo_type="$2"
    local local_dir="$3"
    shift 3

    mkdir -p "$local_dir"

    local file_list
    file_list="$(mktemp)"
    python3 - "$repo_id" "$repo_type" "$@" > "$file_list" <<'PY'
import fnmatch
import json
import sys
import urllib.request

repo_id = sys.argv[1]
repo_type = sys.argv[2]
exclude_patterns = sys.argv[3:]
api_kind = "datasets" if repo_type == "dataset" else "models"
api_url = f"https://huggingface.co/api/{api_kind}/{repo_id}"

with urllib.request.urlopen(api_url) as response:
    metadata = json.load(response)

for sibling in metadata.get("siblings", []):
    filename = sibling.get("rfilename")
    if not filename:
        continue
    if any(fnmatch.fnmatch(filename, pattern) for pattern in exclude_patterns):
        continue
    print(filename)
PY

    while IFS= read -r relpath; do
        [ -n "$relpath" ] || continue
        local target="$local_dir/$relpath"
        mkdir -p "$(dirname "$target")"
        if [ -f "$target" ]; then
            echo "$target already exists, skipping."
            continue
        fi

        local url
        url="$(python3 - "$repo_id" "$repo_type" "$relpath" <<'PY'
import sys
from urllib.parse import quote

repo_id, repo_type, relpath = sys.argv[1:4]
prefix = "datasets/" if repo_type == "dataset" else ""
print(f"https://huggingface.co/{prefix}{repo_id}/resolve/main/{quote(relpath)}")
PY
)"
        echo "Downloading $url"
        curl -L -C - --fail "$url" -o "$target"
    done < "$file_list"

    rm -f "$file_list"
}

SPACY_WHEEL="data/downloads/en_core_web_trf-3.8.0-py3-none-any.whl"
SPACY_MODEL_DIR="checkpoints/en_core_web_trf"
if [ ! -f "$SPACY_WHEEL" ]; then
    echo "Downloading spaCy en_core_web_trf model wheel..."
    curl -L --fail \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl \
        -o "$SPACY_WHEEL"
    echo "Done."
else
    echo "spaCy en_core_web_trf wheel already exists, skipping."
fi
if [ ! -f "$SPACY_MODEL_DIR/meta.json" ]; then
    echo "Extracting spaCy en_core_web_trf model to checkpoints..."
    python3 - <<'PY'
from pathlib import Path
import shutil
import zipfile

wheel = Path("data/downloads/en_core_web_trf-3.8.0-py3-none-any.whl")
target = Path("checkpoints/en_core_web_trf")
tmp = Path("data/downloads/en_core_web_trf_extract")

if tmp.exists():
    shutil.rmtree(tmp)
tmp.mkdir(parents=True)

with zipfile.ZipFile(wheel) as archive:
    members = [name for name in archive.namelist() if name.startswith("en_core_web_trf/")]
    archive.extractall(tmp, members)

if target.exists():
    shutil.rmtree(target)
target.parent.mkdir(parents=True, exist_ok=True)
shutil.move(str(tmp / "en_core_web_trf"), target)
shutil.rmtree(tmp)
PY
    echo "Done."
else
    echo "spaCy en_core_web_trf checkpoint already exists, skipping."
fi

# Qwen3-14B (QA scorer)
echo "Syncing Qwen3-14B..."
download_hf_repo "Qwen/Qwen3-14B" "model" "/home/user/checkpoints/Qwen3-14B"
echo "Done."

# Maverick coreference resolution model
echo "Syncing Maverick coref model..."
download_hf_repo "sapienzanlp/maverick-mes-ontonotes" "model" "/home/user/checkpoints/maverick-mes-ontonotes"
echo "Done."

# Maverick's encoder backbone, loaded by the maverick-coref package at runtime.
echo "Syncing microsoft/deberta-v3-large for Maverick..."
download_hf_repo "microsoft/deberta-v3-large" "model" "/home/user/checkpoints/deberta-v3-large" "*.h5" "*.msgpack" "*.onnx" "*.tflite"
echo "Done."

# DOCENT benchmark images + expert references (public; contains no judgments).
echo "Syncing DOCENT benchmark (images and references)..."
download_hf_repo "amitha/docent" "dataset" "/home/user/data/downloads/docent"
echo "Done."

if [ "${DOWNLOAD_VARIANT_MODELS:-0}" = "1" ]; then
    # Larger QA judge for the hardening/ variant run (not needed by the gym).
    echo "Syncing Qwen3-32B (variant QA judge)..."
    download_hf_repo "Qwen/Qwen3-32B" "model" "/home/user/checkpoints/Qwen3-32B"
    echo "Done."
fi

echo "All downloads complete."
