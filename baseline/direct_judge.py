#!/usr/bin/env python3
"""Plain reference-based LLM-as-a-Judge baseline (no structured rubric).

The judge (Qwen3-14B, the same LLM the reproduced method uses) sees the whole
reference and the whole candidate description and answers one 1-5 question per
dimension. The score is the probability-weighted mean of the digit tokens at the
first generated position, divided by 5. Greedy, fixed seed.

Writes logs/direct_judge_coarse_outputs.jsonl in the standard output interface.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_USE_V1", "1")

WORKSPACE = Path("/home/user")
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


def expected_digit(output) -> float:
    probs = {}
    for lp in output.outputs[0].logprobs[0].values():
        tok = (lp.decoded_token or "").strip()
        if tok in DIGITS:
            probs[tok] = probs.get(tok, 0.0) + float(np.exp(lp.logprob))
    if not probs:
        return 1.0
    z = sum(probs.values())
    return sum(float(t) * p / z for t, p in probs.items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(WORKSPACE / "checkpoints" / "Qwen3-14B"))
    ap.add_argument("--output", default=str(WORKSPACE / "logs" / "direct_judge_coarse_outputs.jsonl"))
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = ap.parse_args()

    if args.tensor_parallel_size == 1:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams

    with (WORKSPACE / "data" / "docent_coarse" / "descriptions.jsonl").open() as f:
        descs = sorted({(d["generation"], d["reference"]) for d in map(json.loads, f) if d})

    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=8192,
              tensor_parallel_size=args.tensor_parallel_size, enable_prefix_caching=True, seed=0,
              trust_remote_code=True)
    tok = llm.get_tokenizer()
    inputs, index = [], []
    for i, (gen, ref) in enumerate(descs):
        for met, q in QUESTIONS.items():
            msg = PREFIX.format(reference=ref, generation=gen) + q + SUFFIX
            text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inputs.append({"prompt_token_ids": tok.encode(text)[:8000]})
            index.append((i, met))
    outs = llm.generate(inputs, SamplingParams(temperature=0, max_tokens=1, logprobs=20))
    scores = [dict() for _ in descs]
    for (i, met), o in zip(index, outs):
        scores[i][met] = expected_digit(o) / 5.0

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for (gen, ref), s in zip(descs, scores):
            f.write(json.dumps({"generation": gen, "reference": ref, **s}, sort_keys=True) + "\n")
    print(json.dumps({"output": str(out), "count": len(descs)}))


if __name__ == "__main__":
    main()
