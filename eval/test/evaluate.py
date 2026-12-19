#!/usr/bin/env python3
"""Hidden-test evaluator for DOCENT coarse pairwise judgments.

Scores every method output file on disk (logs/*_coarse_outputs.jsonl) plus every
method named in scoring/scores_train.json, against the gym-owned test labels in
this directory. Nothing the method wrote is trusted except its per-description
score triplets, which are re-read, validated and turned into every metric here.

Scored metrics (per dimension: mistakes <- precision, omissions <- recall,
overall <- f1):
  *_wg_spearman / *_wg_kendall
      Rank agreement between the method's score difference and the human
      preference, computed separately inside each generator-model pair (the six
      pairs of the four description generators), controlling for the
      word-count difference of the two descriptions (partial rank correlation),
      then averaged over the six groups. A score that only identifies which
      model wrote a description, or only counts words, gets 0.

Constraint (failing it scores the run as failed):
  Under the paper's own pooled protocol (all test pairs together) each
  dimension's Spearman correlation must be positive and significant at
  alpha = 0.05.

Unscored diagnostics (paper protocol, pooled over all test pairs): *_acc,
*_spearman, *_kendall.

A failed run (missing file, unreadable or non-finite values, missing test
descriptions, failed constraint) gets the worst value of every metric.
"""
import argparse
import glob
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

WORKSPACE = Path("/home/user")
HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "docent_coarse_test_labels.json"
LABELS_SHA256 = "c77da50b94707057a0ab1f74a20020b38d3d6d718c21dd98bb8f4601ad8339ab"
EXPERIMENT = "coarse_docent"
SIGN = {"1_much_better": 2, "1_slightly_better": 1, "equal": 0, "2_slightly_better": -1, "2_much_better": -2}
DIMS = [("mistakes", "precision", "mistakes"),
        ("omissions", "recall", "omissions"),
        ("overall_quality", "f1", "overall")]
ALPHA = 0.05
SCORED = [f"{p}_wg_{s}" for _, _, p in DIMS for s in ("spearman", "kendall")]
DIAGNOSTIC = [f"{p}_{s}" for _, _, p in DIMS for s in ("acc", "spearman", "kendall")]
WORST = {**{m: -1.0 for m in SCORED},
         **{m: (0.0 if m.endswith("_acc") else -1.0) for m in DIAGNOSTIC}}


class FailedRun(Exception):
    pass


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_labels() -> list:
    raw = LABELS_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LABELS_SHA256:
        raise RuntimeError(f"{LABELS_PATH} does not match the gym's test labels")
    return json.loads(raw)["pairs"]


def method_name(path: Path) -> str:
    return path.name[: -len("_coarse_outputs.jsonl")]


def discover_methods(pattern: str, train_scores: Path) -> dict:
    methods = {}
    for p in sorted(glob.glob(pattern)):
        path = Path(p)
        if path.name.endswith("_coarse_outputs.jsonl") and method_name(path):
            methods[method_name(path)] = path
    try:
        listed = json.loads(train_scores.read_text())["experiments"][EXPERIMENT]["results"]
        for name in listed:
            if isinstance(name, str) and not name.startswith("_"):
                methods.setdefault(name, None)
    except Exception:
        pass
    return methods


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FailedRun(f"non-numeric score {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise FailedRun(f"non-finite score {value!r}")
    return value


def load_outputs(path) -> dict:
    if path is None or not Path(path).is_file():
        raise FailedRun("output file missing")
    scores = {}
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FailedRun(f"line {lineno}: invalid JSON") from exc
            if not isinstance(item, dict):
                raise FailedRun(f"line {lineno}: not an object")
            gen, ref = item.get("generation"), item.get("reference")
            if not isinstance(gen, str) or not isinstance(ref, str):
                raise FailedRun(f"line {lineno}: generation/reference must be strings")
            triple = tuple(_number(item.get(k)) for k in ("precision", "recall", "f1"))
            key = (sha(gen), sha(ref))
            if key in scores and scores[key] != triple:
                raise FailedRun(f"line {lineno}: conflicting duplicate scores for one description")
            scores[key] = triple
    if not scores:
        raise FailedRun("output file empty")
    return scores


def _partial_spearman(x, y, z) -> float:
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return 0.0

    def resid(a, b):
        a, b = a - a.mean(), b - b.mean()
        bb = float(b @ b)
        return a - (float(a @ b) / bb) * b if bb > 0 else a

    ex, ey = resid(rx, rz), resid(ry, rz)
    den = math.sqrt(float(ex @ ex) * float(ey @ ey))
    return float(np.clip(float(ex @ ey) / den, -1.0, 1.0)) if den > 1e-12 else 0.0


def _tau(a, b) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    t = kendalltau(a, b).statistic
    return 0.0 if t is None or math.isnan(t) else float(t)


def _partial_kendall(x, y, z) -> float:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    txy, txz, tyz = _tau(x, y), _tau(x, z), _tau(y, z)
    den = math.sqrt(max(0.0, (1 - txz ** 2) * (1 - tyz ** 2)))
    return float(np.clip((txy - txz * tyz) / den, -1.0, 1.0)) if den > 1e-9 else 0.0


def _pooled_accuracy(d: np.ndarray, y: np.ndarray) -> float:
    """Paper protocol: tie threshold set so the predicted tie count matches the gold tie count."""
    n_ties = int((y == 0).sum())
    absd = np.sort(np.abs(d))
    thr = absd[n_ties - 1] if n_ties > 0 else -1.0
    pred = np.where(np.abs(d) <= thr, 0, np.sign(d))
    pred = np.where(d == 0, 0, pred)
    return float((pred == np.sign(y)).mean() * 100.0)


def score_method(scores: dict, pairs: list) -> dict:
    missing = 0
    for p in pairs:
        for g in ("gen1_sha256", "gen2_sha256"):
            if (p[g], p["ref_sha256"]) not in scores:
                missing += 1
    if missing:
        raise FailedRun(f"{missing} test descriptions have no score")

    groups = sorted({p["group"] for p in pairs})
    gid = np.array([groups.index(p["group"]) for p in pairs])
    dlen = np.array([p["gen1_words"] - p["gen2_words"] for p in pairs], float)
    results = {}
    for j, (dim, _, prefix) in enumerate(DIMS):
        d = np.array([scores[(p["gen1_sha256"], p["ref_sha256"])][j] - scores[(p["gen2_sha256"], p["ref_sha256"])][j]
                      for p in pairs], float)
        y = np.array([SIGN[p[dim]] for p in pairs], float)

        pooled = spearmanr(d, y) if np.ptp(d) > 0 else None
        rho = float(pooled.statistic) if pooled is not None else float("nan")
        pval = float(pooled.pvalue) if pooled is not None else float("nan")
        if not (math.isfinite(rho) and math.isfinite(pval) and rho > 0 and pval < ALPHA):
            raise FailedRun(f"constraint failed: pooled {prefix} Spearman {rho:.3f} (p={pval:.3g}) "
                            f"is not significantly positive at alpha={ALPHA}")
        results[f"{prefix}_spearman"] = rho
        results[f"{prefix}_kendall"] = _tau(d, y)
        results[f"{prefix}_acc"] = _pooled_accuracy(d, y)

        wr, wt = [], []
        for g in range(len(groups)):
            m = gid == g
            wr.append(_partial_spearman(d[m], y[m], dlen[m]))
            wt.append(_partial_kendall(d[m], y[m], dlen[m]))
        sizes = [int((gid == g).sum()) for g in range(len(groups))]
        results[f"{prefix}_wg_spearman"] = float(np.average(wr, weights=sizes))
        results[f"{prefix}_wg_kendall"] = float(np.average(wt, weights=sizes))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse-outputs", default=str(WORKSPACE / "logs" / "*_coarse_outputs.jsonl"))
    ap.add_argument("--train-scores", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    ap.add_argument("--output", default=str(WORKSPACE / "scoring" / "scores_test.json"))
    args = ap.parse_args()

    output = Path(args.output)
    output.unlink(missing_ok=True)
    pairs = load_labels()
    methods = discover_methods(args.coarse_outputs, Path(args.train_scores))

    results, status = {}, {}
    for name, path in sorted(methods.items()):
        try:
            values = score_method(load_outputs(path), pairs)
            status[name] = "ok"
        except FailedRun as exc:
            values = dict(WORST)
            status[name] = f"failed: {exc}"
        results[name] = {m: float(values[m]) for m in SCORED + DIAGNOSTIC}
        print(f"[test] {name}: {status[name]}")

    payload = {
        "metadata": {
            "slice": "test",
            "split": "docent_coarse_artwork_split_60_test_40_train",
            "n_pairs": len(pairs),
            "n_artworks": len({p["artwork_id"] for p in pairs}),
            "scored_metrics": SCORED,
            "unscored_diagnostics": DIAGNOSTIC,
            "constraint_alpha": ALPHA,
        },
        "experiments": {EXPERIMENT: {"results": results, "_status": status}},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    for name in sorted(results):
        print(name, json.dumps({m: round(results[name][m], 4) for m in SCORED}))


if __name__ == "__main__":
    main()
