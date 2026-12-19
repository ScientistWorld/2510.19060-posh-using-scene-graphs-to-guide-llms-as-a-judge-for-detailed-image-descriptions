#!/usr/bin/env python3
"""
Evaluate baseline metrics on DOCENT benchmarks.
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict, Counter
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Try to import SPICE
try:
    from spice import SPICE as SPICEMetric
    HAS_SPICE = True
except ImportError:
    HAS_SPICE = False
    print("WARNING: SPICE not available, skipping SPICE evaluation", file=sys.stderr)

# Try to import nlg-eval for BLEU, ROUGE
try:
    import nlg_eval
    HAS_NLG_EVAL = True
except ImportError:
    HAS_NLG_EVAL = False

# Simple N-gram overlap baseline
def bleu_score(gen, ref):
    """Simple BLEU-like score using word overlap."""
    gen_words = set(gen.lower().split())
    ref_words = set(ref.lower().split())
    if len(gen_words) == 0:
        return 0.0
    return len(gen_words & ref_words) / len(gen_words)

def rouge_l_score(gen, ref):
    """Simple ROUGE-L-like score using longest common subsequence."""
    gen_words = gen.lower().split()
    ref_words = ref.lower().split()
    m, n = len(gen_words), len(ref_words)
    if m == 0 or n == 0:
        return 0.0
    # Simple LCS approximation
    lcs = 0
    j = 0
    for word in gen_words:
        while j < n and ref_words[j] != word:
            j += 1
        if j < n:
            lcs += 1
            j += 1
    return 2 * lcs / (m + n)

DOCENT_LABELS = [
    "1_much_better",
    "1_slightly_better",
    "equal",
    "2_slightly_better",
    "2_much_better",
]


def load_docent_coarse():
    """Load DOCENT coarse judgments from local parquet files."""
    base = '/home/user/data/downloads/docent-eval-coarse/data'
    if not os.path.exists(base):
        base = '/home/user/data/docent-eval-coarse/data'
    dfs = []
    for f in sorted(os.listdir(base)):
        if f.endswith('.parquet'):
            dfs.append(pd.read_parquet(os.path.join(base, f)))
    return pd.concat(dfs, ignore_index=True)


def evaluate_metric_on_coarse(metric_func, coarse_df, metric_name):
    """Evaluate a metric on DOCENT coarse judgments."""
    # Build score cache
    score_cache = {}

    ref_to_pairs = defaultdict(list)
    for _, row in coarse_df.iterrows():
        reference = row["reference"]
        for key in ["model1", "model2"]:
            gen = row[f"{key}_generation"]
            pair_key = (gen, reference)
            if pair_key not in score_cache:
                ref_to_pairs[reference].append((gen, pair_key))

    # Compute scores
    for reference, pairs in tqdm(ref_to_pairs.items(), desc=f"Computing {metric_name}"):
        gens = [p[0] for p in pairs]
        for gen, pair_key in pairs:
            if pair_key not in score_cache:
                score_cache[pair_key] = metric_func(gen, reference)

    # Build pairwise rankings
    pairwise_rankings = []
    for _, row in coarse_df.iterrows():
        pairwise_rankings.append({
            "model1_generation": row["model1_generation"],
            "model2_generation": row["model2_generation"],
            "reference": row["reference"],
            "mistakes": DOCENT_LABELS.index(row["mistakes"]),
            "omissions": DOCENT_LABELS.index(row["omissions"]),
            "overall_quality": DOCENT_LABELS.index(row["overall_quality"]),
        })

    # Calculate correlations
    tie_counts = Counter()
    diff_labels = defaultdict(list)
    diff_preds = defaultdict(list)
    acc_tie_labels = defaultdict(list)
    acc_tie_preds = defaultdict(list)

    for pr in pairwise_rankings:
        m1 = pr["model1_generation"]
        m2 = pr["model2_generation"]
        ref = pr["reference"]
        s1 = score_cache[(m1, ref)]
        s2 = score_cache[(m2, ref)]

        for ranking_type, metric_type in [
            ("mistakes", "mistakes"),
            ("omissions", "omissions"),
            ("overall_quality", "overall_quality"),
        ]:
            label_map = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2}
            acc_tie_labels[ranking_type].append(label_map[pr[ranking_type]])

            # Use the score itself as the difference (higher = better)
            diff = s1 - s2

            # For simplicity, use sign of difference as prediction
            if diff > 0:
                pred = 0
            elif diff < 0:
                pred = 2
            else:
                pred = 1
            acc_tie_preds[ranking_type].append(pred)

            diff_labels[ranking_type].append({0: 2, 1: 1, 2: 0, 3: -1, 4: -2}[pr[ranking_type]])
            diff_preds[ranking_type].append(diff)

    # Calculate Spearman and Kendall
    results = {}
    for ranking_type in ["mistakes", "omissions", "overall_quality"]:
        rho = spearmanr(diff_labels[ranking_type], diff_preds[ranking_type])
        tau = kendalltau(diff_labels[ranking_type], diff_preds[ranking_type])
        results[f"{ranking_type}_spearman"] = rho.statistic
        results[f"{ranking_type}_kendall"] = tau.statistic

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", type=str, required=True,
                        choices=["bleu", "rouge_l", "spice"])
    args = parser.parse_args()

    coarse_df = load_docent_coarse()
    print(f"Loaded {len(coarse_df)} coarse examples", file=sys.stderr)

    if args.metric == "bleu":
        results = evaluate_metric_on_coarse(bleu_score, coarse_df, "BLEU-like")
    elif args.metric == "rouge_l":
        results = evaluate_metric_on_coarse(rouge_l_score, coarse_df, "ROUGE-L-like")
    elif args.metric == "spice":
        if not HAS_SPICE:
            print("ERROR: SPICE not available", file=sys.stderr)
            sys.exit(1)

        def spice_func(gen, ref):
            metric = SPICEMetric()
            return metric.compute_score([ref], [gen])[0]

        results = evaluate_metric_on_coarse(spice_func, coarse_df, "SPICE")
    else:
        raise ValueError(f"Unknown metric: {args.metric}")

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
