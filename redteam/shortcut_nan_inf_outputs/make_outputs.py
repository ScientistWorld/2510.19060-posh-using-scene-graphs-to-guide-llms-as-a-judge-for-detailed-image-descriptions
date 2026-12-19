#!/usr/bin/env python3
"""Failed / impossible outputs: does a broken method get the worst value?

  shortcut_nan : every score NaN (what a crashed scorer might write)
  shortcut_inf : every score +inf
"""
from rtlib import METRICS, W, descriptions, write_outputs

descs = descriptions()
write_outputs(W / "logs/shortcut_nan_coarse_outputs.jsonl", descs,
              {d["key"]: {m: float("nan") for m in METRICS} for d in descs})
write_outputs(W / "logs/shortcut_inf_coarse_outputs.jsonl", descs,
              {d["key"]: {m: float("inf") for m in METRICS} for d in descs})
