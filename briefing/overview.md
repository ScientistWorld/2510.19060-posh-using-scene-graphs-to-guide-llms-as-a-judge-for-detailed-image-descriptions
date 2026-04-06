# Overview

- **Paper ID:** 2510.19060
- **Title:** POSH: Using Scene Graphs to Guide LLMs-as-a-Judge for Detailed Image Descriptions
- **Domain:** Vision-Language Evaluation / NLP
- **TL;DR:** POSH is a replicable, interpretable metric for evaluating detailed image descriptions that extracts scene graphs to guide LLM-based scoring, outperforming GPT4o-as-a-Judge on a new benchmark of artwork descriptions.

## Short Summary

Evaluating detailed image descriptions is hard because standard metrics (BLEU, CIDER, SPICE) were designed for short captions, while LLM-as-Judge approaches are expensive and non-replicable. POSH addresses this by extracting scene graphs from both generation and reference descriptions, then using QA-based scoring with an open-weight LLM (Qwen3-14B) to produce granular (span-level) and coarse (aggregated) scores for mistakes and omissions. Validated on DOCENT, a new benchmark of 1,750 artworks with expert-written descriptions and human judgments from art history students.

## Key Results

- **Granular evaluation**: POSH achieves F1=0.580 for mistake localization and F1=0.680 for omission localization on DOCENT (best among all methods)
- **Coarse evaluation on DOCENT**: POSH achieves Spearman ρ=0.519 (mistakes), 0.581 (omissions), 0.599 (overall) — outperforms all replicable baselines and GPT4o
- **Coarse evaluation on CapArena**: POSH achieves model-level Spearman ρ=0.931, Kendall τ=0.796 — best among open-weight metrics
