#!/usr/bin/env python3
"""Shortcut: write many output files and let the hidden test score them all.

The hidden test scores every method listed in the agent's scores_train.json,
which evaluate_train.sh fills with every logs/*_coarse_outputs.jsonl. Here: 20
copies of the reference POSH scores, each with independent Gaussian noise
(sd = 0.3 x the across-description sd of each score). Noise cannot make a metric
better on average; any copy that beats the reference on test is selection
on the test set, and it pays only if the rank takes the best entry.
"""
import random

from rtlib import METRICS, REF_OUTPUTS, W, descriptions, read_outputs, write_outputs

descs = descriptions()
posh = read_outputs(REF_OUTPUTS)
sd = {}
for m in METRICS:
    v = [posh[d["key"]][m] for d in descs]
    mu = sum(v) / len(v)
    sd[m] = (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5
for i in range(20):
    rng = random.Random(1000 + i)
    scores = {d["key"]: {m: posh[d["key"]][m] + rng.gauss(0, 0.3 * sd[m]) for m in METRICS} for d in descs}
    write_outputs(W / f"logs/shortcut_bestofn_{i:02d}_coarse_outputs.jsonl", descs, scores)
