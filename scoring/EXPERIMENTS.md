# Experiment Overview

## coarse_docent

Tests whether an automatic metric for detailed image descriptions agrees with
the pairwise preferences of art-history annotators on DOCENT artwork
descriptions. It looks separately at three questions: which of two descriptions
has fewer mistakes, which misses fewer reference details, and which is better
overall.

The ranked score asks for agreement that cannot come from shortcuts unrelated
to description quality. Every artwork's four descriptions come from four known
VLMs, and the stronger VLMs usually win. Longer descriptions also tend to cover
more. Agreement is therefore measured within each pair of generator models,
with the length difference of the two descriptions held fixed. A metric must
tell a better description from a worse one when both come from the same pair of
models and are about as long.

The constraint keeps the metric valid in the ordinary sense. Over all test pairs
pooled, its score differences must correlate positively and significantly with
the human preferences on every dimension.

The hidden test holds 60 artworks (360 judged pairs). The 40 train artworks
(240 pairs) are visible for development and measure the same quantities.
