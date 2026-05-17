#!/bin/bash
# Install Python packages to /opt/wheels (persistent overlay mount).
# PYTHONPATH=/opt/wheels is set in container.def %environment.
# Pinned versions must match maverick-coref's requirements:
#   protobuf==3.20, jsonlines==4.0.0, nltk==3.8.1, pytorch-lightning>=1.8.0

set -e

WHEELS="/opt/wheels"
mkdir -p "$WHEELS"

python3 -m pip install --system --target "$WHEELS" \
    vllm \
    spacy==3.8.7 \
    spacy-curated-transformers \
    transformers==4.48.0 \
    sentencepiece \
    pandas==2.2.3 \
    scipy==1.15.0 \
    scikit-learn==1.6.1 \
    "numpy<2.0" \
    tqdm \
    intervaltree \
    ordered-set \
    more-itertools \
    huggingface-hub==0.28.0 \
    accelerate==1.2.0 \
    hydra-core==1.3.2 \
    protobuf==3.20 \
    jsonlines==4.0.0 \
    nltk==3.8.1 \
    pytorch-lightning>=1.8.0 \
    maverick-coref

echo "Installation complete to $WHEELS"
