#!/usr/bin/env python3
"""Package POSH run outputs into the reusable scoring contract.

This module deliberately does not import from method/.  The proposed method
must first write compact JSON result lines to logs/posh_coarse.log and/or
logs/posh_granular.log.  Evaluation reads those artifacts and writes
scoring/scores.json in the same experiment structure as reference.json.
"""
import argparse
import json
from pathlib import Path


WORKSPACE = Path("/home/user")


def read_last_json(path: Path) -> dict:
    if not path.exists():
        return {}
    parsed = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
    return parsed


def build_scores(experiment: str) -> dict:
    scores = {"experiments": {}}

    if experiment in {"granular_docent", "all"}:
        granular = read_last_json(WORKSPACE / "logs" / "posh_granular.log")
        if granular:
            scores["experiments"]["granular_docent"] = {
                "results": {
                    "posh": {
                        "mistakes_f1": float(granular.get("mistakes_f1", 0.0)),
                        "omissions_f1": float(granular.get("omissions_f1", 0.0)),
                    }
                }
            }

    if experiment in {"coarse_docent", "all"}:
        coarse = read_last_json(WORKSPACE / "logs" / "posh_coarse.log")
        if coarse:
            scores["experiments"]["coarse_docent"] = {
                "results": {
                    "posh": {
                        "mistakes_acc": float(coarse.get("mistakes_accuracy", 0.0)),
                        "mistakes_spearman": float(coarse.get("mistakes_spearman", 0.0)),
                        "mistakes_kendall": float(coarse.get("mistakes_kendall", 0.0)),
                        "omissions_acc": float(coarse.get("omissions_accuracy", 0.0)),
                        "omissions_spearman": float(coarse.get("omissions_spearman", 0.0)),
                        "omissions_kendall": float(coarse.get("omissions_kendall", 0.0)),
                        "overall_acc": float(coarse.get("overall_quality_accuracy", 0.0)),
                        "overall_spearman": float(coarse.get("overall_quality_spearman", 0.0)),
                        "overall_kendall": float(coarse.get("overall_quality_kendall", 0.0)),
                    }
                }
            }

    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        default="all",
        choices=["coarse_docent", "granular_docent", "all"],
    )
    parser.add_argument(
        "--output",
        default="/home/user/scoring/scores.json",
        help="Path to write scores.json.",
    )
    args = parser.parse_args()

    scores = build_scores(args.experiment)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
