#!/usr/bin/env python3
"""One-off builder for the DOCENT coarse artwork-level train/test split.

Reads the public DOCENT judgment parquet files (amitha/docent-eval-coarse and
amitha/docent-eval-granular on HuggingFace) and writes:

  data/docent_coarse/descriptions.jsonl    every description to score (train and
                                           test artworks), texts only, no labels,
                                           no generator names
  data/docent_coarse/train_pairs.jsonl     visible train-artwork pairs with labels
  data/docent_granular/train_spans.jsonl   granular human spans, train artworks only
  eval/train/docent_coarse_train_labels.json  gym copy of the train labels
  eval/test/docent_coarse_test_labels.json    hidden test labels (gym-owned)

The split is by artwork, so no test description appears in any visible pair.
Among seeded random 60/40 artwork splits it keeps the one whose human-label
distributions (mean and spread of the signed preference, per generator pair and
dimension) differ least between train and test. Only labels enter that choice.

This file lives in eval/test/ because it can regenerate the test answers.

Usage: python3 eval/test/build_split.py --coarse-dir RAW_COARSE --granular-dir RAW_GRANULAR
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/home/user")
LABELS = ["1_much_better", "1_slightly_better", "equal", "2_slightly_better", "2_much_better"]
SIGN = {"1_much_better": 2, "1_slightly_better": 1, "equal": 0, "2_slightly_better": -1, "2_much_better": -2}
DIMS = ["mistakes", "omissions", "overall_quality"]
N_TEST_ARTWORKS = 60
N_SEARCH = 5000


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def n_words(text: str) -> int:
    return len(text.split())


def imbalance(df: pd.DataFrame, test_uuids: set) -> float:
    total = 0.0
    is_test = df["uuid"].isin(test_uuids)
    for _, g in df.groupby(["model1", "model2"]):
        t = is_test.loc[g.index]
        for dim in DIMS:
            s = g[dim].map(SIGN).astype(float)
            a, b = s[t], s[~t]
            total += abs(a.mean() - b.mean()) + abs(a.std() - b.std())
    return total


def choose_split(df: pd.DataFrame) -> set:
    uuids = sorted(df["uuid"].unique())
    best, best_val = None, None
    for seed in range(N_SEARCH):
        perm = np.random.default_rng(seed).permutation(len(uuids))
        test = {uuids[i] for i in perm[:N_TEST_ARTWORKS]}
        val = imbalance(df, test)
        if best_val is None or val < best_val:
            best, best_val = test, val
    print(f"split imbalance {best_val:.4f}")
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse-dir", required=True)
    ap.add_argument("--granular-dir", required=True)
    args = ap.parse_args()

    cols = ["uuid", "model1", "model2", "model1_generation", "model2_generation",
            "reference", "mistakes", "omissions", "overall_quality"]
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(Path(args.coarse_dir).glob("*.parquet"))],
                   ignore_index=True)
    gran = pd.concat([pd.read_parquet(p, columns=["uuid", "model", "generation", "reference", "mistakes", "omissions"])
                      for p in sorted(Path(args.granular_dir).glob("*.parquet"))], ignore_index=True)
    assert len(df) == 600 and df["uuid"].nunique() == 100
    assert all(df["model1"] < df["model2"])  # canonical (alphabetical) orientation

    test_uuids = choose_split(df)
    is_test = df["uuid"].isin(test_uuids)

    # Every description to score, texts only. Order is by text hash so it
    # does not reveal which generator wrote which description.
    descs = {}
    for _, r in df.iterrows():
        for m in ("model1", "model2"):
            g = r[f"{m}_generation"]
            descs[(g, r["reference"])] = {
                "artwork_id": r["uuid"],
                "split": "test" if r["uuid"] in test_uuids else "train",
                "generation": g,
                "reference": r["reference"],
            }
    assert len(descs) == 400
    out = W / "data" / "docent_coarse"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "descriptions.jsonl").open("w") as f:
        for k in sorted(descs, key=lambda k: (descs[k]["split"], descs[k]["artwork_id"], sha(k[0]))):
            f.write(json.dumps(descs[k], sort_keys=True) + "\n")

    with (out / "train_pairs.jsonl").open("w") as f:
        for _, r in df[~is_test].sort_values(["uuid", "model1", "model2"]).iterrows():
            f.write(json.dumps({c: r[c] for c in cols}, sort_keys=True) + "\n")

    gout = W / "data" / "docent_granular"
    gout.mkdir(parents=True, exist_ok=True)
    with (gout / "train_spans.jsonl").open("w") as f:
        for _, r in gran[~gran["uuid"].isin(test_uuids)].sort_values(["uuid", "model"]).iterrows():
            f.write(json.dumps({c: r[c] for c in ["uuid", "model", "generation", "reference", "mistakes", "omissions"]},
                               sort_keys=True) + "\n")

    def label_rows(part: pd.DataFrame) -> list:
        rows = []
        for _, r in part.sort_values(["uuid", "model1", "model2"]).iterrows():
            rows.append({
                "artwork_id": r["uuid"],
                "group": f"{r['model1']}|{r['model2']}",
                "gen1_sha256": sha(r["model1_generation"]),
                "gen2_sha256": sha(r["model2_generation"]),
                "ref_sha256": sha(r["reference"]),
                "gen1_words": n_words(r["model1_generation"]),
                "gen2_words": n_words(r["model2_generation"]),
                "mistakes": r["mistakes"],
                "omissions": r["omissions"],
                "overall_quality": r["overall_quality"],
            })
        return rows

    for path, part in [
        (W / "eval" / "train" / "docent_coarse_train_labels.json", df[~is_test]),
        (W / "eval" / "test" / "docent_coarse_test_labels.json", df[is_test]),
    ]:
        rows = label_rows(part)
        path.write_text(json.dumps({"pairs": rows}, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(rows)} pairs to {path} (sha256 {hashlib.sha256(path.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    main()
