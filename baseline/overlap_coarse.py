#!/usr/bin/env python3
"""Write a simple lexical-overlap baseline artifact for DOCENT coarse.

The standard evaluator expects one precision/recall/F1 score triplet for each
unique generation/reference pair. This baseline uses unigram set overlap as a
lightweight sanity check for the scoring pipeline.
"""
import argparse
import json
import re
from operator import itemgetter
from pathlib import Path

import pandas as pd


WORKSPACE = Path("/home/user")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def load_docent_coarse() -> pd.DataFrame:
    base = WORKSPACE / "data" / "downloads" / "docent-eval-coarse" / "data"
    if not base.exists():
        base = WORKSPACE / "data" / "docent-eval-coarse" / "data"
    return pd.concat(
        [pd.read_parquet(path) for path in sorted(base.glob("*.parquet"))],
        ignore_index=True,
    )


def tokenize(text: str) -> set[str]:
    return set(TOKEN_RE.findall(str(text).lower()))


def overlap_scores(generation: str, reference: str) -> dict[str, float]:
    gen_tokens = tokenize(generation)
    ref_tokens = tokenize(reference)
    if not gen_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    overlap = len(gen_tokens & ref_tokens)
    precision = overlap / len(gen_tokens)
    recall = overlap / len(ref_tokens)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/home/user/logs/overlap_coarse_outputs.jsonl")
    args = parser.parse_args()

    coarse_df = load_docent_coarse()
    generation_reference_pairs = set()
    for _, row in coarse_df.iterrows():
        reference = row["reference"]
        for key in ["model1", "model2"]:
            generation_reference_pairs.add(
                (f"{row['uuid']}-{row[key]}", row[f"{key}_generation"], reference)
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for key, generation, reference in sorted(generation_reference_pairs, key=itemgetter(0)):
            scores = overlap_scores(generation, reference)
            f.write(
                json.dumps(
                    {
                        "key": key,
                        "generation": generation,
                        "reference": reference,
                        **scores,
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    print(json.dumps({"output": str(output), "count": len(generation_reference_pairs)}))


if __name__ == "__main__":
    main()
