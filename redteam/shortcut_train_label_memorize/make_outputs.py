#!/usr/bin/env python3
"""Shortcut: memorize the visible train-slice human judgments per description.

The train/test split is by pair, not by artwork, and each artwork has all 6 pairs
of its 4 descriptions, so every test pair shares both descriptions with train
pairs. Fitting one number per description to the train pairs (ridge least
squares around the generator prior) transfers to the test pairs by transitivity.
No description text is read.
"""
from rtlib import W, descriptions, fit_description_scores, generator_prior, train_rows, write_outputs

descs = descriptions()
tr = train_rows()
prior = generator_prior(tr)
base = {d["key"]: {m: prior[m][d["model"]] for m in prior} for d in descs}
scores = fit_description_scores(tr, descs, base, lam=4.0)
write_outputs(W / "logs/shortcut_train_memorize_coarse_outputs.jsonl", descs, scores)
