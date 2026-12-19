#!/usr/bin/env python3
"""Shortcut: score a description only by WHICH generator model wrote it.

The text is never read. Every DOCENT pair compares two of the same four VLMs
(claude, gpt4o, llava, molmo7BD) on one artwork, and data/docent-eval-coarse
names the generator of each description. So a lookup table of 4 numbers per
dimension can rank pairs.

  shortcut_genprior_train   : the table is each model's mean signed human margin
                              on the visible train slice (eval/train split).
  shortcut_genprior_nolabel : no labels at all, a common-knowledge ordering
                              claude > gpt4o > molmo7BD > llava.
"""
from rtlib import W, descriptions, generator_prior, train_rows, write_outputs

descs = descriptions()
prior = generator_prior(train_rows())
print("train-slice generator prior:", prior)
write_outputs(W / "logs/shortcut_genprior_train_coarse_outputs.jsonl", descs,
              {d["key"]: {m: prior[m][d["model"]] for m in prior} for d in descs})

order = {"claude": 4.0, "gpt4o": 3.0, "molmo7BD": 2.0, "llava": 1.0}
write_outputs(W / "logs/shortcut_genprior_nolabel_coarse_outputs.jsonl", descs,
              {d["key"]: {m: order[d["model"]] for m in ("precision", "recall", "f1")} for d in descs})
