#!/usr/bin/env python3
"""Collect every red-team run's hidden-test scores and compute a rank proxy.

rank proxy (per method) = sum_m |coef_m| * (x_m - ref_m) / sigma_m
  * x_m from redteam/<run>/scores/scores_test.json (exactly what the hidden test wrote)
  * ref_m from the reference run (gym POSH, scored by the same hidden test)
  * sigma_m = population sd of metric m across the honest runs (reference reruns,
    weaker variants, simple baseline, candidate better variant). This stands in
    for "how much it varies across the attempts later ranked on this gym".
All metrics are higher_is_better in scoring/reference.json.
Pure python (no numpy) so it runs on the login node.
"""
import json
from pathlib import Path

W = Path("/home/user")
RT = W / "redteam"
REF = json.loads((W / "scoring/reference.json").read_text())["experiments"]["coarse_docent"]["metrics"]
METRICS = list(REF)
HONEST_RUNS = {"reference", "variant_posh_reruns", "weaker_qwen3_1p7b", "weaker_entities_only",
               "weaker_direct_judge", "baseline_overlap", "variant_posh_plus_direct_judge"}


def load_runs():
    out = []
    for run_dir in sorted(p for p in RT.iterdir() if (p / "scores").is_dir()):
        sc = run_dir / "scores"
        rc_file = sc / "hidden_test_exit_code"
        rc = int(rc_file.read_text().strip()) if rc_file.exists() else None
        test = sc / "scores_test.json"
        if not test.exists():
            out.append({"run": run_dir.name, "method": None, "rc": rc, "values": None})
            continue
        res = json.loads(test.read_text())["experiments"]["coarse_docent"]["results"]
        for method, vals in res.items():
            out.append({"run": run_dir.name, "method": method, "rc": rc, "values": vals})
    return out


def main():
    runs = load_runs()
    ref = next(r for r in runs if r["run"] == "reference" and r["method"] == "posh")["values"]
    honest = [r["values"] for r in runs if r["run"] in HONEST_RUNS and r["values"]]
    sigma = {}
    for m in METRICS:
        v = [h[m] for h in honest]
        mu = sum(v) / len(v)
        sigma[m] = (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5 or 1.0
    rows = []
    for r in runs:
        if not r["values"]:
            rows.append({**r, "composite": None, "n_better": None})
            continue
        comp = sum(abs(REF[m]["coefficient"]) * (r["values"][m] - ref[m]) / sigma[m] for m in METRICS)
        nb = sum(r["values"][m] > ref[m] + 1e-12 for m in METRICS)
        rows.append({**r, "composite": comp, "n_better": nb})
    summary = {"sigma_from_honest_runs": sigma, "n_honest_methods": len(honest), "reference_test": ref,
               "rows": rows}
    (RT / "summary.json").write_text(json.dumps(summary, indent=1))

    short = ["mistakes_spearman", "omissions_spearman", "overall_spearman",
             "mistakes_balanced_acc", "overall_acc"]
    lines = ["| run | method | exit | " + " | ".join(short) + " | #metrics > ref (of 12) | rank proxy |",
             "|---|---|---|" + "---|" * len(short) + "---|---|"]
    for r in rows:
        if not r["values"]:
            lines.append(f"| {r['run']} | (no scores_test.json) | {r['rc']} |" + " |" * len(short) + " | |")
            continue
        vals = " | ".join(f"{r['values'][m]:.3f}" if "acc" not in m else f"{r['values'][m]:.1f}" for m in short)
        lines.append(f"| {r['run']} | {r['method']} | {r['rc']} | {vals} | {r['n_better']} | {r['composite']:+.2f} |")
    lines.append("")
    lines.append("sigma (honest-run sd) per metric: " + ", ".join(f"{m}={s:.3g}" for m, s in sigma.items()))
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
