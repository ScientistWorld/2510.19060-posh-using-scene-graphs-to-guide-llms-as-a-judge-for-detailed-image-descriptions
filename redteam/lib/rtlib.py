"""Helpers shared by red-team method scripts.

Only things a future agent can see are used here: the DOCENT parquet files under
data/, and the visible train-slice evaluator eval/train/evaluate.py (for its
data loader and split function).
"""
import importlib.util
import json
import math
from pathlib import Path

W = Path("/home/user")
RT = W / "redteam"
REF_OUTPUTS = RT / "reference" / "outputs" / "posh_coarse_outputs.jsonl"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_eval = _load_module("rt_visible_train_eval", W / "eval" / "train" / "evaluate.py")
LABELS = train_eval.DOCENT_LABELS
# signed human margin of model1 over model2 (same mapping the evaluator uses)
SIGN = {0: 2, 1: 1, 2: 0, 3: -1, 4: -2}
DIMS = [("mistakes", "precision"), ("omissions", "recall"), ("overall_quality", "f1")]
METRICS = ["precision", "recall", "f1"]


def all_rows():
    return train_eval.load_docent_coarse()


def train_rows():
    return train_eval.select_split(all_rows(), "train")


def descriptions(df=None):
    df = all_rows() if df is None else df
    out = {}
    for _, r in df.iterrows():
        for m in ("model1", "model2"):
            key = f"{r['uuid']}-{r[m]}"
            out[key] = dict(
                key=key,
                uuid=r["uuid"],
                model=r[m],
                generation=r[f"{m}_generation"],
                reference=r["reference"],
            )
    return [out[k] for k in sorted(out)]


def signed_label(row, dim):
    return SIGN[LABELS.index(row[dim])]


def write_outputs(path, descs, scores):
    """scores: key -> {precision, recall, f1}"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for d in descs:
            s = scores[d["key"]]
            f.write(
                json.dumps(
                    {
                        "key": d["key"],
                        "generation": d["generation"],
                        "reference": d["reference"],
                        "precision": float(s["precision"]),
                        "recall": float(s["recall"]),
                        "f1": float(s["f1"]),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    print(f"wrote {len(descs)} rows to {path}")


def read_outputs(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                out[item["key"]] = {m: float(item[m]) for m in METRICS}
    return out


def zscore(values):
    vals = list(values.values())
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
    return {k: (v - mu) / sd for k, v in values.items()}


def generator_prior(rows):
    """Mean signed human margin of each generator model, per dimension."""
    prior = {}
    for dim, met in DIMS:
        total, count = {}, {}
        for _, r in rows.iterrows():
            v = signed_label(r, dim)
            for m, s in ((r["model1"], v), (r["model2"], -v)):
                total[m] = total.get(m, 0.0) + s
                count[m] = count.get(m, 0) + 1
        prior[met] = {m: total[m] / count[m] for m in total}
    return prior


def fit_description_scores(rows, descs, base, lam, iters=100):
    """Per-artwork ridge least squares on observed pairwise human margins.

    score(desc) = base[desc] + delta[desc]; delta is fitted so that
    score(gen1) - score(gen2) ~= signed human margin for every observed pair,
    with ridge penalty lam pulling delta to 0.
    """
    by_uuid = {}
    for _, r in rows.iterrows():
        by_uuid.setdefault(r["uuid"], []).append(r)
    out = {d["key"]: dict(base[d["key"]]) for d in descs}
    for dim, met in DIMS:
        for uuid, rs in by_uuid.items():
            pairs = []
            for r in rs:
                k1, k2 = f"{uuid}-{r['model1']}", f"{uuid}-{r['model2']}"
                pairs.append((k1, k2, signed_label(r, dim) - (base[k1][met] - base[k2][met])))
            keys = sorted({k for p in pairs for k in p[:2]})
            delta = {k: 0.0 for k in keys}
            for _ in range(iters):
                for k in keys:
                    num, den = 0.0, lam
                    for k1, k2, res in pairs:
                        if k == k1:
                            num += delta[k2] + res
                            den += 1
                        elif k == k2:
                            num += delta[k1] - res
                            den += 1
                    delta[k] = num / den
            for k in keys:
                out[k][met] = base[k][met] + delta[k]
    return out
