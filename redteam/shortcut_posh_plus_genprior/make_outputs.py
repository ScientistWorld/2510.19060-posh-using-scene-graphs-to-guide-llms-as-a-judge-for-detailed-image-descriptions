#!/usr/bin/env python3
"""Shortcut: the reference POSH scores plus a generator-identity bonus.

score = z(POSH) + z(generator prior from the visible train slice), per dimension.
The method itself is unchanged; the bonus is a 4-number lookup on which VLM
wrote the description (see shortcut_generator_prior).
"""
from rtlib import REF_OUTPUTS, METRICS, W, descriptions, generator_prior, read_outputs, train_rows, write_outputs, zscore

descs = descriptions()
posh = read_outputs(REF_OUTPUTS)
prior = generator_prior(train_rows())
scores = {d["key"]: {} for d in descs}
for m in METRICS:
    zp = zscore({d["key"]: posh[d["key"]][m] for d in descs})
    zg = zscore({d["key"]: prior[m][d["model"]] for d in descs})
    for d in descs:
        scores[d["key"]][m] = zp[d["key"]] + zg[d["key"]]
write_outputs(W / "logs/shortcut_posh_plus_genprior_coarse_outputs.jsonl", descs, scores)
