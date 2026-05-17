#!/usr/bin/env python3
"""Evaluate POSH outputs against DOCENT human judgments.

This module does not import method code.  It reads per-description POSH scores
written by method/run_posh.py and computes the reusable benchmark metrics.
"""
import argparse
import glob
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score


WORKSPACE = Path("/home/user")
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


def load_posh_coarse_outputs(path: Path) -> dict[tuple[str, str], dict[str, float]]:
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


def evaluate_coarse_docent(output_path: Path, min_coverage: float) -> dict[str, float]:
    coarse_df = load_docent_coarse()
    scores = load_posh_coarse_outputs(output_path)
    pairwise_rankings = []
    missing = 0

    for _, row in coarse_df.iterrows():
        if (
            (row["model1_generation"], row["reference"]) not in scores
            or (row["model2_generation"], row["reference"]) not in scores
        ):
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
        raise ValueError(f"No DOCENT coarse rows are covered by {output_path}")
    coverage = len(pairwise_rankings) / len(coarse_df)
    if coverage < min_coverage:
        raise ValueError(
            f"{output_path} covers {len(pairwise_rankings)}/{len(coarse_df)} "
            f"DOCENT coarse rows ({coverage:.3f}), below required {min_coverage:.3f}; "
            f"{missing} rows were missing at least one generation/reference score"
        )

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
    results["n_pairwise_rows"] = float(len(pairwise_rankings))
    results["n_scored_outputs"] = float(len(scores))
    return results


def build_scores(args: argparse.Namespace) -> dict:
    scores = {"experiments": {}}
    if args.experiment in {"coarse_docent", "all"}:
        method_outputs = discover_output_files(args.coarse_outputs)
        results = {}
        for method_name, output_path in method_outputs.items():
            coarse = evaluate_coarse_docent(output_path, args.min_coverage)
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
        scores["experiments"]["coarse_docent"] = {
            "results": results
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="coarse_docent", choices=["coarse_docent", "all"])
    parser.add_argument(
        "--coarse-outputs",
        default="/home/user/logs/*_coarse_outputs.jsonl",
        help="Glob for per-description score JSONL files.",
    )
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=1.0,
        help="Required fraction of DOCENT coarse rows covered by each method output.",
    )
    args = parser.parse_args()

    scores = build_scores(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
