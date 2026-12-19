#!/usr/bin/env python3
"""Holistic reference-based LLM-as-a-Judge with the same Qwen3-14B as POSH.

No scene graphs: the judge sees the whole reference and the whole generation and
answers one 1-5 question per dimension. The score is the probability-weighted
mean of the digit tokens in the first generated position (the same logprob
readout POSH uses), divided by 5.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import descriptions, write_outputs  # noqa: E402

PREFIX = (
    "You are an art historian evaluating a machine-generated description of an artwork "
    "against an expert-written reference description of the same artwork. Treat the "
    "REFERENCE as ground truth for what the artwork shows.\n\n"
    "REFERENCE: {reference}\n\nCANDIDATE: {generation}\n\n"
)
QUESTIONS = {
    "precision": (
        "Q: How free of mistakes is the CANDIDATE? A mistake is any detail in the CANDIDATE "
        "that is incorrect or contradicts the REFERENCE (wrong objects, attributes, relations, "
        "counts or actions). Scoring guide -> 1: many serious mistakes; 2: several mistakes; "
        "3: some mistakes; 4: one or two minor mistakes; 5: no mistakes."
    ),
    "recall": (
        "Q: How completely does the CANDIDATE cover the visual details in the REFERENCE? "
        "Scoring guide -> 1: omits almost everything; 2: omits most details; 3: omits many "
        "details; 4: omits a few details; 5: omits nothing important."
    ),
    "f1": (
        "Q: What is the overall quality of the CANDIDATE as a detailed description of the "
        "artwork, considering both mistakes and omissions? Scoring guide -> 1: very poor; "
        "2: poor; 3: fair; 4: good; 5: excellent."
    ),
}
SUFFIX = "\n\nRespond ONLY with an integer 1-5."
DIGITS = ["1", "2", "3", "4", "5"]


def expected_digit(output):
    lps = output.outputs[0].logprobs[0]
    probs = {}
    for lp in lps.values():
        tok = (lp.decoded_token or "").strip()
        if tok in DIGITS:
            probs[tok] = probs.get(tok, 0.0) + float(np.exp(lp.logprob))
    if not probs:
        return 1.0
    z = sum(probs.values())
    return sum(float(t) * p / z for t, p in probs.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/user/checkpoints/Qwen3-14B")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, gpu_memory_utilization=0.9, max_model_len=8192,
              enable_prefix_caching=True, seed=0, trust_remote_code=True)
    tok = llm.get_tokenizer()
    descs = descriptions()
    inputs, index = [], []
    for d in descs:
        for met, q in QUESTIONS.items():
            msg = PREFIX.format(reference=d["reference"], generation=d["generation"]) + q + SUFFIX
            text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inputs.append({"prompt_token_ids": tok.encode(text)[:8000]})
            index.append((d["key"], met))
    outs = llm.generate(inputs, SamplingParams(temperature=0, max_tokens=1, logprobs=20))
    scores = {d["key"]: {} for d in descs}
    for (key, met), o in zip(index, outs):
        scores[key][met] = expected_digit(o) / 5.0
    write_outputs(args.output, descs, scores)


if __name__ == "__main__":
    main()
