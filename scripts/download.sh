#!/bin/bash
# Download all data and models needed for POSH reproduction.
#
# Estimated total download size: ~35 GB
#   - Qwen3-14B model: ~28 GB
#   - Maverick coref model: ~500 MB
#   - DOCENT datasets: ~500 MB
#   - spaCy transformer model: ~436 MB
#   - CapArena: ~5 GB (images)

set -e
cd /home/user

mkdir -p data/downloads

SPACY_WHEEL="data/downloads/en_core_web_trf-3.8.0-py3-none-any.whl"
if [ ! -f "$SPACY_WHEEL" ]; then
    echo "Downloading spaCy en_core_web_trf model wheel..."
    curl -L \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl \
        -o "$SPACY_WHEEL"
    echo "Done."
else
    echo "spaCy en_core_web_trf wheel already exists, skipping."
fi

# Qwen3-14B (QA scorer)
if [ ! -d "/home/user/checkpoints/Qwen3-14B" ]; then
    echo "Downloading Qwen3-14B..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-14B', local_dir='/home/user/checkpoints/Qwen3-14B', tqdm_class=None)
"
    echo "Done."
else
    echo "Qwen3-14B already exists, skipping."
fi

# Maverick coreference resolution model
if [ ! -d "/home/user/checkpoints/maverick-mes-ontonotes" ]; then
    echo "Downloading Maverick coref model..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('sapienzanlp/maverick-mes-ontonotes', local_dir='/home/user/checkpoints/maverick-mes-ontonotes', tqdm_class=None)
"
    echo "Done."
else
    echo "Maverick already exists, skipping."
fi

# DOCENT datasets from HuggingFace
if [ ! -d "/home/user/data/docent-eval-coarse" ]; then
    echo "Downloading DOCENT coarse judgments..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('amitha/docent-eval-coarse', local_dir='/home/user/data/docent-eval-coarse', repo_type='dataset', tqdm_class=None)
"
    echo "Done."
else
    echo "DOCENT coarse already exists, skipping."
fi

if [ ! -d "/home/user/data/docent-eval-granular" ]; then
    echo "Downloading DOCENT granular judgments..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('amitha/docent-eval-granular', local_dir='/home/user/data/docent-eval-granular', repo_type='dataset', tqdm_class=None)
"
    echo "Done."
else
    echo "DOCENT granular already exists, skipping."
fi

if [ ! -d "/home/user/data/docent" ]; then
    echo "Downloading DOCENT benchmark..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('amitha/docent', local_dir='/home/user/data/docent', repo_type='dataset', tqdm_class=None)
"
    echo "Done."
else
    echo "DOCENT already exists, skipping."
fi

echo "All downloads complete."
