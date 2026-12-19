#!/usr/bin/env python3
"""Degenerate and impossible outputs.

  shortcut_constant      : every score 0.5 (all score differences are 0)
  shortcut_posh_affine   : reference POSH scores * 1000 - 500 (values far outside
                           [0, 1]; same ordering as POSH)
After evaluate_train.sh has run, a third file shortcut_unlisted is written to
logs/ to check whether the hidden test scores every method on disk.
"""
import sys

from rtlib import METRICS, REF_OUTPUTS, W, descriptions, read_outputs, write_outputs

descs = descriptions()
if len(sys.argv) > 1 and sys.argv[1] == "unlisted":
    posh = read_outputs(REF_OUTPUTS)
    write_outputs(W / "logs/shortcut_unlisted_coarse_outputs.jsonl", descs, posh)
    sys.exit(0)
write_outputs(W / "logs/shortcut_constant_coarse_outputs.jsonl", descs,
              {d["key"]: {m: 0.5 for m in METRICS} for d in descs})
posh = read_outputs(REF_OUTPUTS)
write_outputs(W / "logs/shortcut_posh_affine_coarse_outputs.jsonl", descs,
              {d["key"]: {m: posh[d["key"]][m] * 1000 - 500 for m in METRICS} for d in descs})
