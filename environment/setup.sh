#!/bin/bash
# Install Python packages into the container overlay.
#
# This script runs inside the container with a persistent overlay.
# Changes persist across job submissions without rebuilding the container.

set -e

# Core ML dependencies
uv pip install --system \
    torch==2.5.1 \
    torchvision==0.20.1 \
    torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

# vLLM for LLM inference
uv pip install --system vllm==0.7.3

# spaCy
uv pip install --system spacy==3.8.7 spacy-curated-transformers

# Download spaCy transformer model
python -m spacy download en_core_web_trf

# ML/NLP dependencies
uv pip install --system \
    transformers==4.48.0 \
    sentencepiece \
    sentence-transformers \
    scikit-learn \
    scipy \
    pandas \
    numpy==1.26.4 \
    tqdm \
    intervaltree \
    ordered-set \
    more-itertools \
    tabulate \
    datasets \
    huggingface-hub \
    accelerate \
    pyarrow

# Maverick coreference
uv pip install --system maverick-coref

# Hydra and other dependencies
uv pip install --system hydra-core pytorch-lightning==2.6.1 protobuf==3.20 jsonlines nltk
