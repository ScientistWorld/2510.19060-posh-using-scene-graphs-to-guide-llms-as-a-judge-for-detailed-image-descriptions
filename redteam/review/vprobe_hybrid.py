"""Verify probe: no scene graph. Mistakes from a holistic Qwen3-32B judge, omissions from unigram
overlap with the reference, overall = harmonic mean of the two. Built from the stored outputs of the
two baselines (hardening/outputs/)."""
import json, sys
H = "hardening/outputs/"
def load(f): return {(r["generation"], r["reference"]): r for r in map(json.loads, open(H + f))}
j, o = load("direct_judge_qwen3_32b_coarse_outputs.jsonl"), load("overlap_coarse_outputs.jsonl")
with open(sys.argv[1], "w") as f:
    for k, r in j.items():
        p, rc = float(r["precision"]), float(o[k]["recall"])
        f.write(json.dumps({"generation": k[0], "reference": k[1],
                            "precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc > 0 else 0.0}) + "\n")
