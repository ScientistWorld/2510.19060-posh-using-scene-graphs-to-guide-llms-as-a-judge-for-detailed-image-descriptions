#!/bin/bash
# Install Python packages to /home/user/wheels (workspace bind mount, always writable).
# PYTHONPATH=/home/user/wheels is set in container.def %environment.

set -e

WHEELS="/home/user/wheels"
mkdir -p "$WHEELS"

uv pip install --system --target "$WHEELS" \
    vllm \
    spacy==3.8.7 \
    spacy-curated-transformers \
    transformers \
    sentencepiece \
    pandas \
    scipy \
    scikit-learn \
    "numpy<2.0" \
    tqdm \
    intervaltree \
    ordered-set \
    more-itertools \
    huggingface-hub \
    accelerate \
    maverick-coref \
    hydra-core \
    "protobuf<4" \
    jsonlines \
    nltk

echo "Installation complete to $WHEELS"
