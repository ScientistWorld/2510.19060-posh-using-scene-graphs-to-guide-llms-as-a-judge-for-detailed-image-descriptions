#!/bin/bash
# Install Python packages using uv.
# CRITICAL: /opt/wheels is read-only on the overlay! Use /home/user/wheels instead.
# PYTHONPATH is set in container.def to find packages there.

set -e

WHEELS="/home/user/wheels"
mkdir -p "$WHEELS"

# Install all packages to /home/user/wheels (the writable workspace mount)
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
    datasets \
    huggingface-hub \
    accelerate \
    maverick-coref \
    hydra-core \
    "protobuf<4" \
    jsonlines \
    nltk

echo "Installation complete to $WHEELS"
