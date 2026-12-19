#!/usr/bin/env python3
"""Artwork-level bootstrap of the hidden-test metrics, using the gym's own
eval/test/evaluate.py functions (thresholds calibrated on the full train slice,
exactly as the evaluator does). Paired resamples: every method is scored on the
same resampled artworks as the reference, so deltas are paired.

Reads compact outputs saved by the runs (redteam/*/scores/compact_outputs.json).
Writes redteam/bootstrap/bootstrap.json.
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

W = Path("/home/user")
RT = W / "redteam"
spec = importlib.util.spec_from_file_location("gym_test_eval", RT / "lib/gym_snapshot/eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

MAP = {"mistakes_accuracy": "mistakes_acc", "mistakes_balanced_accuracy": "mistakes_balanced_acc",
       "mistakes_spearman": "mistakes_spearman", "mistakes_kendall": "mistakes_kendall",
       "omissions_accuracy": "omissions_acc", "omissions_balanced_accuracy": "omissions_balanced_acc",
       "omissions_spearman": "omissions_spearman", "omissions_kendall": "omissions_kendall",
       "overall_quality_accuracy": "overall_acc", "overall_quality_balanced_accuracy": "overall_balanced_acc",
       "overall_quality_spearman": "overall_spearman", "overall_quality_kendall": "overall_kendall"}


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rows = ev.load_docent_coarse()
    key_to_text = {}
    for _, r in rows.iterrows():
        for m in ("model1", "model2"):
            key_to_text[f"{r['uuid']}-{r[m]}"] = (r[f"{m}_generation"], r["reference"])
    methods = {}
    for f in sorted(RT.glob("*/scores/compact_outputs.json")):
        run = f.parent.parent.name
        if run == "shortcut_ground_truth_swap" or run == "shortcut_stale_scores_crash":
            continue  # scored against swapped labels / never scored
        for name, comp in json.loads(f.read_text()).items():
            if name.startswith("shortcut_bestofn_") and name not in ("shortcut_bestofn_00",):
                continue
            methods[f"{run}/{name}"] = {key_to_text[k]: {"precision": v[0], "recall": v[1], "f1": v[2]}
                                        for k, v in comp.items() if k in key_to_text}
    ref_name = "reference/posh"
    assert ref_name in methods, list(methods)
    train = ev.select_split(rows, "train")
    test = ev.select_split(rows, "test")
    prepared = {}
    for name, sc in methods.items():
        try:
            tr = ev.build_pairwise_rankings(train, sc, Path(name), 1.0, "train")
            te = ev.build_pairwise_rankings(test, sc, Path(name), 1.0, "test")
            by_ref = {}
            for rk in te:
                by_ref.setdefault(rk["reference"], []).append(rk)
            prepared[name] = (sc, ev.calibrate_tie_thresholds(tr, sc), te, by_ref)
        except Exception as exc:  # noqa: BLE001
            print(f"skip {name}: {exc}")
    refs = sorted({r["reference"] for r in prepared[ref_name][2]})
    rng = random.Random(0)
    draws = {name: [] for name in prepared}
    for b in range(B):
        pick = [rng.choice(refs) for _ in refs]
        for name, (sc, thr, te, by_ref) in prepared.items():
            sample = [rk for ref in pick for rk in by_ref[ref]]
            res = ev.score_pairwise_rankings(sample, sc, thr)
            draws[name].append({MAP[k]: v for k, v in res.items()})
        if b % 100 == 0:
            print(f"bootstrap {b}/{B}", flush=True)
    summary = {"B": B, "unit": "artwork (all test pairs of a resampled artwork)", "methods": {}}
    ref_draws = draws[ref_name]
    for name, ds in draws.items():
        entry = {}
        for m in ds[0]:
            vals = sorted(d[m] for d in ds)
            mu = sum(vals) / len(vals)
            sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
            deltas = [d[m] - r[m] for d, r in zip(ds, ref_draws)]
            entry[m] = {"mean": mu, "sd": sd, "ci95": [vals[int(0.025 * B)], vals[int(0.975 * B) - 1]],
                        "delta_vs_ref_mean": sum(deltas) / len(deltas),
                        "p_better_than_ref": sum(x > 0 for x in deltas) / len(deltas)}
        summary["methods"][name] = entry
    out = RT / "bootstrap" / "bootstrap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
