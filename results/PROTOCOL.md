# Analysis protocol (written before any experiment results were read)

Written 2026-11-29, while the classifier was still training and before any
1M-walk run existed. Purpose: fix definitions so that the answer to "how often
does a random walk look like something?" isn't tuned after seeing the data.

## Populations

* `baseline`: 1,000,000 walks, the brief's configuration. This is the experiment.
* `short`, `persistent`, `smooth`: 1,000,000 walks each, exploratory variants.
  Reported separately, never pooled with baseline.
* No filtering. Every generated walk is scored, so rejected = 0 and there is no
  filtering bias to measure.

## Scores

* `p`: the sketch classifier's temperature-scaled softmax probability of its top label.
  Temperature was fitted on real-sketch validation data, so `p` is calibrated for
  drawings by people only.
* `real-sketch percentile`: the fraction of 2,000 held-out real drawings of the
  predicted class whose true-class probability is below the walk's `p`.
* "Abstract" classes, fixed in advance: circle, square, triangle, hexagon, octagon,
  line, squiggle, zigzag. A random line trivially is one of these, so winners and
  rates are also reported with them excluded ("concrete").

## Recognition criteria, from loosest to strictest

1. **Classifier-recognised**: `p >= 0.9` for a concrete class.
2. **Two-model agreement**: (1) and OpenCLIP ViT-B-16 ranks the same label in its top 5 of 345.
   Measured on the top 2,000 concrete walks per run, against a label-shuffle chance
   baseline and a random-walk control pool.
3. **Blind review**: a reviewer shown the tile without any label names the
   classifier's label (up to three names per tile, written before unblinding)
   with confidence "maybe" or "clearly". Tiles are a shuffled mix of finalists, uniformly
   random walks (negative controls) and held-out real sketches (positive controls).
   Primary reviewer: Claude (the AI assistant that built this), clearly labelled
   as not human. Human reviewers can take the same blind test on the published page.
4. **Clear blind recognition**: (3) with confidence "clearly".

Review tiles per run: 20 top concrete finalists (at most 2 per label), 6 top
by real-sketch percentile, 3 top abstract, 6 uniformly random walks, and 8
walks sampled uniformly from the stratum `p >= 0.9 & concrete` (excluding walks
already shown as finalists). Plus 20 held-out real sketches overall.

The headline estimate of "how often recognisable meaning emerges" uses
criterion 4 on the baseline, stratified:
count = (finalist matches that lie in the stratum) + (match fraction in the
stratum sample) x (stratum size minus reviewed finalists); rate = count / N.
Walks below `p >= 0.9` are assumed not to meet the criterion; the uniformly random
controls give a rough check on that assumption. With 8 sampled tiles per run the
interval is wide; it is reported with a Wilson 95% interval on the sampled
fraction. If nothing meets the criterion, the rule-of-three bound over the
stratum is reported instead.

## Blinding

The reviewer builds the grids with `scripts/review.py make`, which writes the
answer key to a file that is not displayed. The reviewer does not read
`logs/analyze_*.log`, `results/*/summary.json`, galleries, or CLIP outputs until
their answers file is written and saved.
