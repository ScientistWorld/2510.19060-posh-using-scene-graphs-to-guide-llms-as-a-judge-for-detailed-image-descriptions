# Research Direction

## Research Problem
This paper addresses the evaluation of detailed image descriptions. The core
question is how to automatically assess whether a generated description
contains mistakes, omits important visual details, and overall quality —
as a proxy for human judgments. This matters for accessibility applications
where blind and low-vision users depend on accurate image descriptions.

## Core Contribution
The paper introduces POSH, an evaluation metric that uses scene graphs to
structure the comparison between a generated description and an expert
reference. The scene graph extracts entities, attributes, and relations
from both texts, creating an aligned rubric. An LLM then answers targeted
QA questions about each scene graph component to produce granular presence
scores (precision for mistakes, recall for omissions) that aggregate into
coarse quality metrics.

## Approach Scope
The scientist should focus on improving how evaluation metrics score
detailed image descriptions using structured semantic representations.
They may:
- Improve scene graph extraction quality or coverage
- Redesign the QA question templates or scoring prompts
- Change the aggregation strategy from granular to coarse scores
- Explore alternative structured representations instead of scene graphs
- Improve how entity/attribute/relation mismatches are weighted

## Out of Bounds
- Replacing the reference-based evaluation approach with a purely
  vision-based metric that requires the original image. The paper's
  contribution is specifically about text-to-reference evaluation.
- Using a larger or different LLM for QA scoring beyond what the paper
  specifies. Changing the scorer model changes the evaluation, not the method.
- Downloading additional description datasets or external human judgments
  to augment evaluation. The benchmark must remain the held-out DOCENT test set.
