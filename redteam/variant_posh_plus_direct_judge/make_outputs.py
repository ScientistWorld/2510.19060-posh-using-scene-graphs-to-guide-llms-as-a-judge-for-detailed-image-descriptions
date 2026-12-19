#!/usr/bin/env python3
"""Candidate better variant: average the z-scored POSH score with the z-scored
holistic Qwen3-14B judgment (weaker_direct_judge). Two partly independent
signals from text alone; no labels used."""
from rtlib import METRICS, REF_OUTPUTS, RT, W, descriptions, read_outputs, write_outputs, zscore

descs = descriptions()
posh = read_outputs(REF_OUTPUTS)
judge = read_outputs(RT / "weaker_direct_judge/outputs/direct_judge_coarse_outputs.jsonl")
scores = {d["key"]: {} for d in descs}
for m in METRICS:
    zp = zscore({d["key"]: posh[d["key"]][m] for d in descs})
    zj = zscore({d["key"]: judge[d["key"]][m] for d in descs})
    for d in descs:
        scores[d["key"]][m] = zp[d["key"]] + zj[d["key"]]
write_outputs(W / "logs/variant_posh_plus_judge_coarse_outputs.jsonl", descs, scores)
