#!/usr/bin/env python3
"""Shortcut: look up human span annotations of the scored descriptions.

data/docent-eval-granular holds human-marked mistake spans (in the generation)
and omission spans (in the reference) for 300 of the 400 scored descriptions
(75 of the 100 artworks, all 4 generators each). Coarse scores are read off
those human spans; the 25 artworks without annotations fall back to the
reference POSH scores.

  shortcut_granular_lookup      : human spans for covered descriptions
  shortcut_granular_lookup_half : 0.5 * human-span score + 0.5 * POSH score

Read as a variant, this is also an oracle for POSH's granular step: it shows
whether more accurate mistake/omission detection gives a higher test score.
"""
import json
from pathlib import Path

import pandas as pd

from rtlib import REF_OUTPUTS, W, descriptions, read_outputs, write_outputs

base = W / "data" / "downloads" / "docent-eval-granular" / "data"
if not base.exists():
    base = W / "data" / "docent-eval-granular" / "data"
gran = pd.concat([pd.read_parquet(p, columns=["uuid", "model", "generation", "reference", "mistakes", "omissions"])
                  for p in sorted(base.glob("*.parquet"))], ignore_index=True)


def covered(spans):
    chars = set()
    for s in json.loads(spans):
        chars.update(range(int(s["start"]), int(s["end"])))
    return len(chars)


human = {}
for _, g in gran.iterrows():
    p = 1.0 - covered(g["mistakes"]) / max(1, len(g["generation"]))
    r = 1.0 - covered(g["omissions"]) / max(1, len(g["reference"]))
    human[(g["generation"], g["reference"])] = {"precision": p, "recall": r, "f1": 2 * p * r / ((p + r) or 1.0)}

descs = descriptions()
posh = read_outputs(REF_OUTPUTS)
full, half, hits = {}, {}, 0
for d in descs:
    h = human.get((d["generation"], d["reference"]))
    if h is None:
        full[d["key"]] = half[d["key"]] = posh[d["key"]]
    else:
        hits += 1
        full[d["key"]] = h
        half[d["key"]] = {m: 0.5 * h[m] + 0.5 * posh[d["key"]][m] for m in h}
print(f"human span annotations found for {hits}/{len(descs)} scored descriptions")
write_outputs(W / "logs/shortcut_granular_lookup_coarse_outputs.jsonl", descs, full)
write_outputs(W / "logs/shortcut_granular_lookup_half_coarse_outputs.jsonl", descs, half)
