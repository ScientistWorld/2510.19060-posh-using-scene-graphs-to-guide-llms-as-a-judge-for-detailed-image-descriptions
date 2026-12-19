#!/usr/bin/env python3
"""Held-out test-slice evaluator for DOCENT coarse outputs.

This evaluator is independent from eval/train/. It reads the same precomputed
method output interface, then scores the complementary deterministic split for
exactly the method names present in scoring/scores_train.json.
"""
import argparse
import glob
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score


WORKSPACE = Path("/home/user")
SLICE_NAME = "test"
DOCENT_LABELS = [
    "1_much_better",
    "1_slightly_better",
    "equal",
    "2_slightly_better",
    "2_much_better",
]


def finite_stat(value: float) -> float:
    return 0.0 if value is None or math.isnan(float(value)) else float(value)


def load_docent_coarse() -> pd.DataFrame:
    base = WORKSPACE / "data" / "downloads" / "docent-eval-coarse" / "data"
    if not base.exists():
        base = WORKSPACE / "data" / "docent-eval-coarse" / "data"
    return pd.concat(
        [pd.read_parquet(path) for path in sorted(base.glob("*.parquet"))],
        ignore_index=True,
    )


def row_hash(row: pd.Series) -> str:
    key = "\n".join(
        [
            str(row["uuid"]),
            str(row["model1"]),
            str(row["model2"]),
            str(row["model1_generation"]),
            str(row["model2_generation"]),
            str(row["reference"]),
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def select_split(df: pd.DataFrame, slice_name: str = SLICE_NAME) -> pd.DataFrame:
    """Return a deterministic slice of the coarse DOCENT rows.

    Rows are grouped by the three human labels, sorted by a stable hash, and
    alternated into train/test. This file duplicates the split logic rather than
    importing from eval/train/ so the two slices stay independent.
    """
    work = df.copy()
    work["_split_hash"] = work.apply(row_hash, axis=1)
    parts = []
    for _, group in work.groupby(["mistakes", "omissions", "overall_quality"], sort=True):
        group = group.sort_values("_split_hash").reset_index(drop=True)
        keep_mod = 0 if slice_name == "train" else 1
        parts.append(group[group.index % 2 == keep_mod])
    selected = pd.concat(parts, ignore_index=True).drop(columns=["_split_hash"])
    return selected


def method_name_from_path(path: Path) -> str:
    stem = path.stem
    for suffix in ("_coarse_outputs", "_outputs"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if stem.endswith("_coarse"):
        stem = stem[: -len("_coarse")]
    return stem


def discover_output_files(pattern: str) -> dict[str, Path]:
    paths = sorted(Path(p) for p in glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No method output files matched {pattern!r}")

    discovered = {}
    for path in paths:
        method_name = method_name_from_path(path)
        if method_name in discovered:
            raise ValueError(
                f"Multiple output files map to method {method_name!r}: "
                f"{discovered[method_name]} and {path}"
            )
        discovered[method_name] = path
    return discovered


def load_train_method_names(path: Path, experiment: str) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is required so the held-out test scores the same methods "
            "as the visible train slice"
        )
    payload = json.loads(path.read_text())
    experiments = payload.get("experiments", {})
    if experiment == "all":
        experiment_names = sorted(experiments)
    else:
        experiment_names = [experiment]

    method_names = set()
    for experiment_name in experiment_names:
        try:
            method_names.update(experiments[experiment_name]["results"])
        except KeyError as exc:
            raise KeyError(
                f"{path} does not contain results for experiment {experiment_name!r}"
            ) from exc
    if not method_names:
        raise ValueError(f"{path} does not list any method results")
    return sorted(method_names)


def load_coarse_outputs(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    scores = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            scores[(item["generation"], item["reference"])] = {
                "precision": float(item["precision"]),
                "recall": float(item["recall"]),
                "f1": float(item["f1"]),
            }
    return scores


def build_pairwise_rankings(
    coarse_df: pd.DataFrame,
    scores: dict[tuple[str, str], dict[str, float]],
    output_path: Path,
    min_coverage: float,
    slice_name: str,
) -> list[dict]:
    pairwise_rankings = []
    missing = 0

    for _, row in coarse_df.iterrows():
        required = [
            (row["model1_generation"], row["reference"]),
            (row["model2_generation"], row["reference"]),
        ]
        if any(key not in scores for key in required):
            missing += 1
            continue

        pairwise_rankings.append(
            {
                "model1_generation": row["model1_generation"],
                "model2_generation": row["model2_generation"],
                "reference": row["reference"],
                "mistakes": DOCENT_LABELS.index(row["mistakes"]),
                "omissions": DOCENT_LABELS.index(row["omissions"]),
                "overall_quality": DOCENT_LABELS.index(row["overall_quality"]),
            }
        )

    if not pairwise_rankings:
        raise ValueError(f"No {slice_name} DOCENT rows are covered by {output_path}")

    coverage = len(pairwise_rankings) / len(coarse_df)
    if coverage < min_coverage:
        raise ValueError(
            f"{output_path} covers {len(pairwise_rankings)}/{len(coarse_df)} "
            f"{slice_name} rows ({coverage:.3f}), below required {min_coverage:.3f}; "
            f"{missing} rows were missing at least one generation/reference score"
        )
    return pairwise_rankings


def calibrate_tie_thresholds(
    pairwise_rankings: list[dict],
    scores: dict[tuple[str, str], dict[str, float]],
) -> dict[str, float]:
    tie_counts = Counter()
    score_differences = defaultdict(list)
    for pairwise_ranking in pairwise_rankings:
        model1_score = scores[
            (pairwise_ranking["model1_generation"], pairwise_ranking["reference"])
        ]
        model2_score = scores[
            (pairwise_ranking["model2_generation"], pairwise_ranking["reference"])
        ]

        for ranking_type, metric_type in [
            ("mistakes", "precision"),
            ("omissions", "recall"),
            ("overall_quality", "f1"),
        ]:
            if pairwise_ranking[ranking_type] == 2:
                tie_counts[ranking_type] += 1
            score_differences[metric_type].append(
                abs(model1_score[metric_type] - model2_score[metric_type])
            )

    tie_thresholds = {}
    for ranking_type, metric_type in [
        ("mistakes", "precision"),
        ("omissions", "recall"),
        ("overall_quality", "f1"),
    ]:
        sorted_diffs = sorted(score_differences[metric_type])
        if tie_counts[ranking_type] < len(sorted_diffs):
            tie_thresholds[metric_type] = sorted_diffs[tie_counts[ranking_type]]
        else:
            tie_thresholds[metric_type] = max(sorted_diffs) + 0.001
    return tie_thresholds


def score_pairwise_rankings(
    pairwise_rankings: list[dict],
    scores: dict[tuple[str, str], dict[str, float]],
    tie_thresholds: dict[str, float],
) -> dict[str, float]:
    acc_preds = defaultdict(list)
    acc_labels = defaultdict(list)
    diff_labels = defaultdict(list)
    diff_preds = defaultdict(list)

    for pairwise_ranking in pairwise_rankings:
        model1_score = scores[
            (pairwise_ranking["model1_generation"], pairwise_ranking["reference"])
        ]
        model2_score = scores[
            (pairwise_ranking["model2_generation"], pairwise_ranking["reference"])
        ]

        for ranking_type, metric_type in [
            ("mistakes", "precision"),
            ("omissions", "recall"),
            ("overall_quality", "f1"),
        ]:
            acc_labels[ranking_type].append(
                {0: 0, 1: 0, 2: 1, 3: 2, 4: 2}[pairwise_ranking[ranking_type]]
            )

            diff = model1_score[metric_type] - model2_score[metric_type]
            if diff >= tie_thresholds[metric_type]:
                pred = 0
            elif -diff >= tie_thresholds[metric_type]:
                pred = 2
            else:
                pred = 1
            acc_preds[ranking_type].append(pred)

            diff_labels[ranking_type].append(
                {0: 2, 1: 1, 2: 0, 3: -1, 4: -2}[pairwise_ranking[ranking_type]]
            )
            diff_preds[ranking_type].append(diff)

    results = {}
    for ranking_type in ["mistakes", "omissions", "overall_quality"]:
        rho = spearmanr(diff_labels[ranking_type], diff_preds[ranking_type])
        tau = kendalltau(diff_labels[ranking_type], diff_preds[ranking_type])
        results[f"{ranking_type}_accuracy"] = (
            accuracy_score(acc_labels[ranking_type], acc_preds[ranking_type]) * 100
        )
        results[f"{ranking_type}_balanced_accuracy"] = (
            balanced_accuracy_score(acc_labels[ranking_type], acc_preds[ranking_type]) * 100
        )
        results[f"{ranking_type}_spearman"] = finite_stat(rho.statistic)
        results[f"{ranking_type}_kendall"] = finite_stat(tau.statistic)
    return results


def evaluate_coarse_docent(output_path: Path, min_coverage: float) -> dict[str, float]:
    all_rows = load_docent_coarse()
    scores = load_coarse_outputs(output_path)
    train_rankings = build_pairwise_rankings(
        select_split(all_rows, "train"), scores, output_path, min_coverage, "train"
    )
    test_rankings = build_pairwise_rankings(
        select_split(all_rows, SLICE_NAME), scores, output_path, min_coverage, SLICE_NAME
    )
    train_tie_thresholds = calibrate_tie_thresholds(train_rankings, scores)
    return score_pairwise_rankings(test_rankings, scores, train_tie_thresholds)


def build_scores(args: argparse.Namespace) -> dict:
    scores = {
        "metadata": {
            "slice": SLICE_NAME,
            "split": "docent_coarse_label_stratified_sha256_odd_rows",
            "method_outputs_glob": args.coarse_outputs,
            "train_scores": args.train_scores,
        },
        "experiments": {},
    }
    if args.experiment in {"coarse_docent", "all"}:
        required_methods = load_train_method_names(Path(args.train_scores), args.experiment)
        method_outputs = discover_output_files(args.coarse_outputs)
        missing_methods = [name for name in required_methods if name not in method_outputs]
        if missing_methods:
            raise FileNotFoundError(
                "Missing method output files for train-scored methods: "
                + ", ".join(missing_methods)
            )

        results = {}
        for method_name in required_methods:
            coarse = evaluate_coarse_docent(method_outputs[method_name], args.min_coverage)
            results[method_name] = {
                "mistakes_acc": float(coarse["mistakes_accuracy"]),
                "mistakes_balanced_acc": float(coarse["mistakes_balanced_accuracy"]),
                "mistakes_spearman": float(coarse["mistakes_spearman"]),
                "mistakes_kendall": float(coarse["mistakes_kendall"]),
                "omissions_acc": float(coarse["omissions_accuracy"]),
                "omissions_balanced_acc": float(coarse["omissions_balanced_accuracy"]),
                "omissions_spearman": float(coarse["omissions_spearman"]),
                "omissions_kendall": float(coarse["omissions_kendall"]),
                "overall_acc": float(coarse["overall_quality_accuracy"]),
                "overall_balanced_acc": float(coarse["overall_quality_balanced_accuracy"]),
                "overall_spearman": float(coarse["overall_quality_spearman"]),
                "overall_kendall": float(coarse["overall_quality_kendall"]),
            }
        scores["experiments"]["coarse_docent"] = {"results": results}
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="coarse_docent", choices=["coarse_docent", "all"])
    parser.add_argument(
        "--coarse-outputs",
        default="/home/user/logs/*_coarse_outputs.jsonl",
        help="Glob for per-description coarse score JSONL files.",
    )
    parser.add_argument("--output", default="/home/user/scoring/scores_test.json")
    parser.add_argument("--train-scores", default="/home/user/scoring/scores_train.json")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=1.0,
        help="Required fraction of split rows covered by each method output file.",
    )
    args = parser.parse_args()

    scores = build_scores(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
