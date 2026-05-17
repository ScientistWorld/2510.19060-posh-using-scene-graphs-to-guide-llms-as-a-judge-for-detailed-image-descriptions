#!/usr/bin/env python3
"""
Evaluate POSH metric on DOCENT coarse and granular benchmarks.
This script evaluates the POSH metric and writes results to stdout as JSON.
"""
import os
import sys
import json
import math
import pickle
import random
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from functools import partial
from operator import itemgetter
from collections import defaultdict, Counter
from intervaltree import Interval, IntervalTree
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import accuracy_score, f1_score

# Add method/ to path for the proposed metric runner.  The scoring logic in
# this file is method-agnostic, but this script is also used by method.sh to
# produce POSH outputs on the benchmark.
WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(WORKSPACE, "method"))

from posh.posh import PoSh

DOCENT_LABELS = [
    "1_much_better",
    "1_slightly_better",
    "equal",
    "2_slightly_better",
    "2_much_better",
]


def load_docent_coarse():
    """Load DOCENT coarse judgments from local parquet files."""
    base = '/home/user/data/docent-eval-coarse/data'
    dfs = []
    for f in sorted(os.listdir(base)):
        if f.endswith('.parquet'):
            dfs.append(pd.read_parquet(os.path.join(base, f)))
    return pd.concat(dfs, ignore_index=True)


def load_docent_granular():
    """Load DOCENT granular judgments from local parquet files."""
    base = '/home/user/data/docent-eval-granular/data'
    dfs = []
    for f in sorted(os.listdir(base)):
        if f.endswith('.parquet'):
            dfs.append(pd.read_parquet(os.path.join(base, f)))
    return pd.concat(dfs, ignore_index=True)


def evaluate_coarse_docent(posh, coarse_df, cache_dir=None, overwrite_cache=False):
    """Evaluate POSH on DOCENT coarse judgments."""
    generation_reference_pairs = set()
    pairwise_rankings = []

    for _, row in coarse_df.iterrows():
        reference = row["reference"]
        for key in ["model1", "model2"]:
            generation_reference_pairs.add(
                (f"{row['uuid']}-{row[key]}", row[f"{key}_generation"], reference)
            )

        pairwise_rankings.append({
            "model1_generation": row["model1_generation"],
            "model2_generation": row["model2_generation"],
            "reference": row["reference"],
            "mistakes": DOCENT_LABELS.index(row["mistakes"]),
            "omissions": DOCENT_LABELS.index(row["omissions"]),
            "overall_quality": DOCENT_LABELS.index(row["overall_quality"]),
        })

    generation_reference_pairs = list(sorted(generation_reference_pairs))
    cache_keys = list(map(itemgetter(0), generation_reference_pairs))
    generations = list(map(itemgetter(1), generation_reference_pairs))
    references = list(map(itemgetter(2), generation_reference_pairs))

    assert len(set(cache_keys)) == len(cache_keys)

    # Run POSH evaluation
    scores = {}
    for gen, ref, key, coarse_score in zip(
        generations, references, cache_keys,
        posh.evaluate(
            generations=generations,
            references=references,
            cache_keys=cache_keys if cache_dir else None,
            overwrite_cache=overwrite_cache,
        )[1]
    ):
        scores[(gen, ref)] = coarse_score

    # Calculate correlations
    tie_counts = Counter()
    score_differences = defaultdict(list)
    for pairwise_ranking in pairwise_rankings:
        model1_gen = pairwise_ranking["model1_generation"]
        model2_gen = pairwise_ranking["model2_generation"]
        reference = pairwise_ranking["reference"]

        model1_score = scores[(model1_gen, reference)]
        model2_score = scores[(model2_gen, reference)]

        for ranking_type, metric_type in [
            ("mistakes", "precision"),
            ("omissions", "recall"),
            ("overall_quality", "f1"),
        ]:
            if pairwise_ranking[ranking_type] == 2:  # equal
                tie_counts[ranking_type] += 1

            score_differences[metric_type].append(
                abs(model1_score[metric_type] - model2_score[metric_type])
            )

    # Compute tie thresholds from score differences
    tie_thresholds_exc = {}
    for ranking_type, metric_type in [
        ("mistakes", "precision"),
        ("omissions", "recall"),
        ("overall_quality", "f1"),
    ]:
        sorted_diffs = sorted(score_differences[metric_type])
        if tie_counts[ranking_type] < len(sorted_diffs):
            tie_thresholds_exc[metric_type] = sorted_diffs[tie_counts[ranking_type]]
        else:
            tie_thresholds_exc[metric_type] = max(sorted_diffs) + 0.001

    # Label: 0=1_better, 1=tie, 2=2_better
    acc_tie_preds = defaultdict(list)
    acc_tie_labels = defaultdict(list)
    diff_labels = defaultdict(list)
    diff_preds = defaultdict(list)

    for pairwise_ranking in pairwise_rankings:
        model1_gen = pairwise_ranking["model1_generation"]
        model2_gen = pairwise_ranking["model2_generation"]
        reference = pairwise_ranking["reference"]

        model1_score = scores[(model1_gen, reference)]
        model2_score = scores[(model2_gen, reference)]

        for ranking_type, metric_type in [
            ("mistakes", "precision"),
            ("omissions", "recall"),
            ("overall_quality", "f1"),
        ]:
            # Human label: 0=1_much_better, 1=1_slightly_better, 2=equal, 3=2_slightly_better, 4=2_much_better
            # Convert to: 0=model1_better, 1=tie, 2=model2_better
            label_map = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2}
            acc_tie_labels[ranking_type].append(label_map[pairwise_ranking[ranking_type]])

            # Prediction
            diff = model1_score[metric_type] - model2_score[metric_type]
            if diff >= tie_thresholds_exc[metric_type]:
                pred = 0  # model1 better
            elif -diff >= tie_thresholds_exc[metric_type]:
                pred = 2  # model2 better
            else:
                pred = 1  # tie
            acc_tie_preds[ranking_type].append(pred)

            diff_labels[ranking_type].append({0: 2, 1: 1, 2: 0, 3: -1, 4: -2}[pairwise_ranking[ranking_type]])
            diff_preds[ranking_type].append(diff)

    # Calculate correlations
    correlations = {}
    for ranking_type in ["mistakes", "omissions", "overall_quality"]:
        rho = spearmanr(diff_labels[ranking_type], diff_preds[ranking_type])
        tau = kendalltau(diff_labels[ranking_type], diff_preds[ranking_type])
        correlations[f"{ranking_type}_accuracy"] = accuracy_score(
            acc_tie_labels[ranking_type], acc_tie_preds[ranking_type]
        ) * 100  # convert to percentage
        correlations[f"{ranking_type}_spearman"] = rho.statistic
        correlations[f"{ranking_type}_kendall"] = tau.statistic

    return correlations


def evaluate_granular_docent(posh, granular_df, cache_dir=None, overwrite_cache=False):
    """Evaluate POSH on DOCENT granular judgments."""
    import spacy
    spacy.prefer_gpu()

    LABELED_TOKENS_TO_SKIP = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\t\n ") | {""}

    # Parse all texts
    nlp = spacy.load("en_core_web_trf")
    all_texts = set()
    for _, row in granular_df.iterrows():
        all_texts.update([row["reference"], row["generation"]])

    texts = list(sorted(all_texts))
    parsed_texts = {
        text: doc
        for text, doc in zip(texts, nlp.pipe(texts))
    }

    # Get actual error spans
    actual_components = {}
    for _, item in granular_df.iterrows():
        key = f"{item['uuid']}-{item['model']}"
        actual_components[key] = {}
        for error_type, text_type in [
            ("mistakes", "generation"),
            ("omissions", "reference"),
        ]:
            labeled_spans = IntervalTree()
            annotations = json.loads(item[error_type])
            for annotation in annotations:
                labeled_spans.add(Interval(annotation["start"], annotation["end"], True))

            text = item[text_type]
            actual_components[key][error_type] = []
            doc = parsed_texts[text]
            for sentence in doc.sents:
                for token in sentence:
                    if token.text.strip() in LABELED_TOKENS_TO_SKIP:
                        continue
                    is_error = labeled_spans.overlaps(token.idx, token.idx + len(token.text))
                    actual_components[key][error_type].append({
                        "span": (token.idx, token.idx + len(token.text)),
                        "text": token.text,
                        "is_error": is_error,
                    })

    # Get POSH predictions
    keys, generations, references = [], [], []
    for _, item in granular_df.iterrows():
        keys.append(f"{item['uuid']}-{item['model']}")
        generations.append(item["generation"])
        references.append(item["reference"])

    granular_scores = posh.evaluate(
        generations=generations,
        references=references,
        cache_keys=keys if cache_dir else None,
        overwrite_cache=overwrite_cache,
    )[0]

    POSH_MISSING_SCORE = 1.0
    POSH_UNCHECKED_SCORE = 5.0

    predicted_component_scores = defaultdict(lambda: defaultdict(list))
    for key, granular_score in zip(keys, granular_scores):
        for error_type, score_type, score_target in [
            ("mistakes", "precision", "generation"),
            ("omissions", "recall", "reference"),
        ]:
            entities, attributes, relations = granular_score[score_target]
            granular_answers = granular_score["answers"][score_type]

            span_scores = IntervalTree()
            seen_relations = set()

            for entity_num in range(len(entities)):
                entity_present = granular_answers.get(entity_num, {}).get("present", False)
                entity_score = granular_answers.get(entity_num, {}).get("score", POSH_MISSING_SCORE)

                for text_span in entities[entity_num]["text_spans"]:
                    span_scores.add(Interval(*text_span, entity_score))

                for attribute_num, attribute in enumerate(attributes[entity_num]):
                    if not entity_present:
                        attribute_score = POSH_MISSING_SCORE
                    else:
                        answer_key = ("attribute", entity_num, attribute_num)
                        attribute_score = granular_answers.get(answer_key, {}).get("score", POSH_MISSING_SCORE)

                    for text_span in attribute["text_spans"]:
                        span_scores.add(Interval(*text_span, attribute_score))

                for relation in relations[entity_num]:
                    if relation["original_relation_idx"] in seen_relations:
                        continue
                    seen_relations.add(relation["original_relation_idx"])

                    other_entity_num = (
                        relation["entity2"] if relation["entity1"] == entity_num else relation["entity1"]
                    )
                    if entity_present and granular_answers.get(other_entity_num, {}).get("present", False):
                        relation_score = granular_answers.get(
                            ("relation", relation["original_relation_idx"]), {}
                        ).get("score", POSH_MISSING_SCORE)
                    else:
                        relation_score = POSH_MISSING_SCORE

                    for text_span in relation["text_spans"]:
                        span_scores.add(Interval(*text_span, relation_score))

            for actual_component in actual_components[key][error_type]:
                span = actual_component["span"]
                overlapping = list(span_scores[span[0]:span[1]])
                if overlapping:
                    predicted_component_scores[key][error_type].append(
                        max(m[-1] for m in overlapping)
                    )
                else:
                    predicted_component_scores[key][error_type].append(POSH_UNCHECKED_SCORE)

    # Calculate F1 at best threshold
    preds_by_error = defaultdict(list)
    labels_by_error = defaultdict(list)

    for key in sorted(actual_components.keys()):
        for error_type in ["mistakes", "omissions"]:
            for i, actual in enumerate(actual_components[key][error_type]):
                preds_by_error[error_type].append(
                    predicted_component_scores[key][error_type][i]
                )
                labels_by_error[error_type].append(1 if actual["is_error"] else 0)

    best_f1s = {}
    for error_type in ["mistakes", "omissions"]:
        preds = np.array(preds_by_error[error_type])
        best_f1 = 0
        for threshold in np.linspace(preds.min(), preds.max(), 50):
            preds_thresh = preds <= threshold
            f1 = f1_score(labels_by_error[error_type], preds_thresh, average="macro")
            if f1 > best_f1:
                best_f1 = f1
        best_f1s[error_type] = best_f1

    return {
        "mistakes_f1": best_f1s["mistakes"],
        "omissions_f1": best_f1s["omissions"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, required=True,
                        choices=["coarse_docent", "granular_docent"])
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--verbosity", type=str, default="quiet")
    args = parser.parse_args()

    posh = PoSh(
        qa_gpu_memory_utilization=args.gpu_memory_utilization,
        qa_tensor_parallel_size=1,
        qa_enable_prefix_caching=True,
        cache_dir=args.cache_dir,
        verbosity=args.verbosity,
    )

    if args.experiment == "coarse_docent":
        coarse_df = load_docent_coarse()
        results = evaluate_coarse_docent(
            posh, coarse_df,
            cache_dir=args.cache_dir,
            overwrite_cache=args.overwrite_cache,
        )
    elif args.experiment == "granular_docent":
        granular_df = load_docent_granular()
        results = evaluate_granular_docent(
            posh, granular_df,
            cache_dir=args.cache_dir,
            overwrite_cache=args.overwrite_cache,
        )
    else:
        raise ValueError(f"Unknown experiment: {args.experiment}")

    print(json.dumps(results, sort_keys=True))
    return results


if __name__ == "__main__":
    main()
