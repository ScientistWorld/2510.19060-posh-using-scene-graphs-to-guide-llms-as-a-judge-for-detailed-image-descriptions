#!/bin/bash
# Install Python packages to /opt/wheels (persistent overlay mount).
# Also install to /home/user/wheels as backup (workspace bind mount).
# PYTHONPATH=/opt/wheels is set in container.def %environment.

set -e

# Try /opt/wheels first (overlay persistent layer)
WHEELS="/opt/wheels"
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

# Also install to /home/user/wheels as fallback
WHEELS2="/home/user/wheels"
mkdir -p "$WHEELS2"
uv pip install --system --target "$WHEELS2" \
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

echo "Installation complete to /opt/wheels and /home/user/wheels"
