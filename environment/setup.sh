#!/bin/bash
# Install Python packages into the container overlay.
# Pinned versions keep vLLM's compiled extension ABI-aligned with PyTorch while
# preserving maverick-coref's exact data-processing requirements:
#   protobuf==3.20, jsonlines==4.0.0, nltk==3.8.1, pytorch-lightning>=1.8.0

set -e

if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install uv
fi

uv pip install --system \
    torch==2.6.0 \
    vllm==0.8.5.post1 \
    spacy==3.8.7 \
    spacy-curated-transformers \
    transformers==4.51.3 \
    sentencepiece \
    pandas==2.2.3 \
    pyarrow==24.0.0 \
    scipy==1.15.0 \
    scikit-learn==1.6.1 \
    "numpy<2.0" \
    tqdm \
    intervaltree \
    ordered-set \
    more-itertools \
    huggingface-hub==0.36.2 \
    accelerate==1.2.0 \
    hydra-core==1.3.2 \
    protobuf==3.20 \
    jsonlines==4.0.0 \
    nltk==3.8.1 \
    "pytorch-lightning>=1.8.0" \
    maverick-coref

if [ -f /home/user/data/downloads/en_core_web_trf-3.8.0-py3-none-any.whl ]; then
    uv pip install --system /home/user/data/downloads/en_core_web_trf-3.8.0-py3-none-any.whl
fi

echo "Installation complete"
# Updated setup: Sun May 17 02:02:00 UTC 2026
