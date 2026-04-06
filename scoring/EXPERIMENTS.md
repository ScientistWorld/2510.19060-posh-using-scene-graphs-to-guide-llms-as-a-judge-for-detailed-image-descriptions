# Experiment Overview

## granular_docent
Tests whether an evaluation metric can accurately identify which specific
spans of text in a generated description contain mistakes, and which spans
of the expert reference were omitted. Evaluated on 300 granular judgments
from the DOCENT benchmark.

## coarse_docent
Tests whether an evaluation metric can rank pairs of generated descriptions
by their mistake severity, omission severity, and overall quality, matching
the pairwise preferences of human art-history annotators. Evaluated on
600 pairwise judgments from the DOCENT benchmark.

## coarse_caparena
Tests whether an evaluation metric's ranking ability transfers to a
distribution shift — web imagery captions instead of fine-art descriptions.
Evaluated on pairwise judgments from the CapArena benchmark, measuring
model-level Elo correlations.
