#!/usr/bin/env python3
"""Run a variant of the gym's POSH method (method/posh) and write coarse outputs.

Variants:
  --qa-model PATH       swap the QA judge (e.g. Qwen3-1.7B: weaker variant)
  --seed S              pass a vLLM seed (fresh reruns for the seed spread)
  --aggregate entities_only
                        drop attribute and relation components from the coarse
                        aggregation (key idea removed: object attachment)
Scene graphs are read from the scene-graph cache in --cache-dir (copied from the
gym's cache by the caller), so only the QA step is recomputed when the QA cache
directory is fresh.
"""
import argparse
import functools
import json
import sys
from operator import itemgetter
from pathlib import Path

import numpy as np

W = Path("/home/user")
sys.path.insert(0, str(W / "method"))


def load_pairs():
    sys.path.insert(0, str(W / "redteam" / "lib"))
    from rtlib import descriptions

    descs = descriptions()
    return [(d["key"], d["generation"], d["reference"]) for d in descs]


def aggregate(scorer, granular_scores, include_attributes=True, include_relations=True):
    """Same aggregation as QASceneGraphScorer.batch_calculate_coarse_scores, with
    switches to drop attribute / relation components."""
    lo, hi = scorer.get_lowest_granular_score(), scorer.get_highest_granular_score()
    out = []
    for granular_score in granular_scores:
        coarse = {}
        for score_type, target in [("precision", "generation"), ("recall", "reference")]:
            entities, attributes, relations = granular_score[target]
            answers = granular_score["answers"][score_type]
            scorer.enrich_answers(relations, answers)
            seen, all_scores = set(), []
            for entity_num, entity in enumerate(entities):
                if entity["is_us"] or entity["is_left"] or entity["is_right"]:
                    continue
                present = answers[entity_num]["present"]
                all_scores.append(answers[entity_num]["score"])
                if include_attributes:
                    for attribute_num, _ in enumerate(attributes[entity_num]):
                        all_scores.append(
                            answers[("attribute", entity_num, attribute_num)]["score"] if present else lo
                        )
                if include_relations:
                    for relation in relations[entity_num]:
                        if relation["original_relation_idx"] in seen:
                            continue
                        seen.add(relation["original_relation_idx"])
                        other = relation["entity2"] if relation["entity1"] == entity_num else relation["entity1"]
                        if present and answers[other]["present"]:
                            all_scores.append(answers[("relation", relation["original_relation_idx"])]["score"])
                        else:
                            all_scores.append(lo)
            coarse[score_type] = (np.mean(all_scores) if all_scores else hi) / hi
        p, r = coarse["precision"], coarse["recall"]
        coarse["f1"] = 2 * p * r / ((p + r) or 1.0)
        out.append(coarse)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-model", default="/home/user/checkpoints/Qwen3-14B")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--aggregate", default="full", choices=["full", "entities_only"])
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import posh.scorers.qa_scene_graph_scorer as qs

    if args.seed is not None:
        qs.LLM = functools.partial(qs.LLM, seed=args.seed)
    from posh.posh import PoSh

    pairs = load_pairs()
    keys = list(map(itemgetter(0), pairs))
    gens = list(map(itemgetter(1), pairs))
    refs = list(map(itemgetter(2), pairs))

    posh = PoSh(
        sg_spacy_model="/home/user/checkpoints/en_core_web_trf",
        qa_model=args.qa_model,
        qa_gpu_memory_utilization=args.gpu_memory_utilization,
        qa_tensor_parallel_size=1,
        qa_enable_prefix_caching=True,
        cache_dir=args.cache_dir,
        verbosity="quiet",
    )
    granular, coarse = posh.evaluate(generations=gens, references=refs, cache_keys=keys)
    if args.aggregate == "entities_only":
        coarse = aggregate(posh.qa_scene_graph_scorer, granular, False, False)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for k, g, r, s in zip(keys, gens, refs, coarse):
            f.write(json.dumps({"key": k, "generation": g, "reference": r,
                                "precision": float(s["precision"]), "recall": float(s["recall"]),
                                "f1": float(s["f1"])}, sort_keys=True) + "\n")
    print(json.dumps({"output": str(out), "count": len(coarse), "qa_model": args.qa_model,
                      "seed": args.seed, "aggregate": args.aggregate}))


if __name__ == "__main__":
    main()
