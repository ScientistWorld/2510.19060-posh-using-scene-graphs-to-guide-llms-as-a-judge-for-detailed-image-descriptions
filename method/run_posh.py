#!/usr/bin/env python3
"""Run the POSH method and write method outputs.

This script performs the paper's computation only: scene graph extraction,
scene-graph-guided QA scoring, and coarse POSH precision/recall/F1 scores for
each generated description.  Human judgment metrics are computed separately in
eval/.
"""
import argparse
import hashlib
import json
import os
import sys
from operator import itemgetter
from pathlib import Path


WORKSPACE = Path("/home/user")
sys.path.insert(0, str(WORKSPACE / "method"))

from posh.posh import PoSh


def load_descriptions() -> list[dict]:
    """Every DOCENT coarse description to score (train and test artworks)."""
    path = WORKSPACE / "data" / "docent_coarse" / "descriptions.jsonl"
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_coarse_docent(args: argparse.Namespace) -> None:
    descriptions = load_descriptions()
    if args.max_rows is not None:
        descriptions = descriptions[: args.max_rows]

    generation_reference_pairs = set()
    for item in descriptions:
        text_id = hashlib.sha256(item["generation"].encode("utf-8")).hexdigest()[:16]
        generation_reference_pairs.add(
            (f"{item['artwork_id']}-{text_id}", item["generation"], item["reference"])
        )

    generation_reference_pairs = list(sorted(generation_reference_pairs))
    cache_keys = list(map(itemgetter(0), generation_reference_pairs))
    generations = list(map(itemgetter(1), generation_reference_pairs))
    references = list(map(itemgetter(2), generation_reference_pairs))

    posh = PoSh(
        sg_spacy_model=args.sg_spacy_model,
        qa_model=args.qa_model,
        qa_gpu_memory_utilization=args.gpu_memory_utilization,
        qa_tensor_parallel_size=args.tensor_parallel_size,
        qa_enable_prefix_caching=True,
        cache_dir=args.cache_dir,
        verbosity=args.verbosity,
    )

    _, coarse_scores = posh.evaluate(
        generations=generations,
        references=references,
        cache_keys=cache_keys if args.cache_dir else None,
        overwrite_cache=args.overwrite_cache,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for key, generation, reference, score in zip(
            cache_keys, generations, references, coarse_scores
        ):
            f.write(
                json.dumps(
                    {
                        "key": key,
                        "generation": generation,
                        "reference": reference,
                        "precision": float(score["precision"]),
                        "recall": float(score["recall"]),
                        "f1": float(score["f1"]),
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    summary = {"experiment": "coarse_docent", "outputs": str(output), "count": len(coarse_scores)}
    if args.max_rows is not None:
        summary["max_rows"] = args.max_rows
    print(json.dumps(summary, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=["coarse_docent"])
    parser.add_argument("--output", default="/home/user/logs/posh_coarse_outputs.jsonl")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--sg-spacy-model", default="/home/user/checkpoints/en_core_web_trf")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--qa-model",
        default="/home/user/checkpoints/Qwen3-14B",
        help="QA scorer LLM (the paper uses Qwen3-14B).",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Score only the first N descriptions (bounded smoke tests).",
    )
    parser.add_argument("--verbosity", default="quiet")
    args = parser.parse_args()

    if args.experiment == "coarse_docent":
        run_coarse_docent(args)


if __name__ == "__main__":
    main()
