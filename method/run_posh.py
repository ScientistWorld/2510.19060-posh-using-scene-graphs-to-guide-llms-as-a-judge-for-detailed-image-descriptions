#!/usr/bin/env python3
"""Run the POSH method and write method outputs.

This script performs the paper's computation only: scene graph extraction,
scene-graph-guided QA scoring, and coarse POSH precision/recall/F1 scores for
each generated description.  Human judgment metrics are computed separately in
eval/.
"""
import argparse
import json
import os
import sys
from operator import itemgetter
from pathlib import Path

import pandas as pd

WORKSPACE = Path("/home/user")
sys.path.insert(0, str(WORKSPACE / "method"))

from posh.posh import PoSh


def load_docent_coarse() -> pd.DataFrame:
    base = WORKSPACE / "data" / "downloads" / "docent-eval-coarse" / "data"
    if not base.exists():
        base = WORKSPACE / "data" / "docent-eval-coarse" / "data"
    return pd.concat(
        [pd.read_parquet(path) for path in sorted(base.glob("*.parquet"))],
        ignore_index=True,
    )


def run_coarse_docent(args: argparse.Namespace) -> None:
    coarse_df = load_docent_coarse()
    if args.max_rows is not None:
        coarse_df = coarse_df.head(args.max_rows).copy()

    generation_reference_pairs = set()

    for _, row in coarse_df.iterrows():
        reference = row["reference"]
        for key in ["model1", "model2"]:
            generation_reference_pairs.add(
                (f"{row['uuid']}-{row[key]}", row[f"{key}_generation"], reference)
            )

    generation_reference_pairs = list(sorted(generation_reference_pairs))
    cache_keys = list(map(itemgetter(0), generation_reference_pairs))
    generations = list(map(itemgetter(1), generation_reference_pairs))
    references = list(map(itemgetter(2), generation_reference_pairs))

    posh = PoSh(
        sg_spacy_model=args.sg_spacy_model,
        qa_gpu_memory_utilization=args.gpu_memory_utilization,
        qa_tensor_parallel_size=1,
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
        "--max-rows",
        type=int,
        default=None,
        help="Deterministic DOCENT coarse row subset for bounded reproduction jobs.",
    )
    parser.add_argument("--verbosity", default="quiet")
    args = parser.parse_args()

    if args.experiment == "coarse_docent":
        run_coarse_docent(args)


if __name__ == "__main__":
    main()
