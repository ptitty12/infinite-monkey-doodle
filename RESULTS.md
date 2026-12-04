# Experiment 1 results (2026-11-29)

**Question.** How often does a pen moving at random inside a square draw something recognisable?

**Short answer.** The classifier finds objects everywhere; a blind viewer almost never does.
In the 1,000,000-walk baseline, the sketch classifier gave 38,243 walks (3.8%) a calibrated
probability of at least 90% for a concrete object. A blind reviewer did not name the
classifier's object for any of the 62 high-scoring baseline walks examined, not even as a "maybe".
From the random part of that sample, fewer than about **3,700 per million** baseline walks
both score 90% or more and look like their label (95% upper bound). The true rate may be much
lower; 36 sampled reviews cannot show that. Shorter walks (5 to 60 steps) did better: they gave
the only two clearly recognisable drawings found, a **star** and a **floor lamp**, and an estimated
9,200 per million walks (95% CI 3,600 to 20,900) that scored 90% or more and looked at least
"maybe" like their object, mostly near-geometric ones such as lightning and stairs.

Interactive report with galleries and a blind test anyone can take:
https://claude.ai/artifact/XXqvgem2LUvLnxeNbrVH8D (private until shared). The analysis plan was written
before any results were read: [results/PROTOCOL.md](results/PROTOCOL.md).

## Experiment 2: drawings that look like something, and the monkey hunt

**Recognisable drawings do exist, once two unrelated models agree.** OpenCLIP was run on all 365,521
walks from Experiment 1 that the sketch classifier scored >= 0.9 for a concrete object. For 4,158 of them CLIP's
first choice out of 345 was the same label. Looking at the 200 most distinctive of those (with labels visible, so this is
curation, not blind evidence), Claude judged 55 as clearly that object and 60 more as recognisable once named:
a laptop, an open book, an octopus, a butterfly, a mailbox, shovels, chairs, crowns, floor lamps, swords,
a peanut, moustaches, a sailboat, windmills. 54 of the 55 came from the short, smooth and persistent pens; one from the baseline.
All are in the page's Gallery tab, which also lets a viewer mark which ones really look like the object.

**The monkey hunt.** The running goal is the infinite monkey theorem taken literally: a pen that never sees
a classifier and, given enough tries, draws a monkey anyone would recognise. The classifier and CLIP only rank
what the pens make (curation, never steering); the monkey probability is kept for every drawing.

*Round 1 (shapes, set aside).* Five pens fixed in [PENS.md](PENS.md) ran 1,000,000 drawings each. Mirrored
random geometric primitives (circles, ellipses, arcs, lines) produced convincing monkey faces, and a hunt on that
pen reached 31.2M drawings. It was set aside on the owner's call: placing circles and ellipses is too close to
drawing a face. Its results stay in `runs/hunt/primitives_mirror/` and are labelled as shape pens on the page.

*Round 2 (random walks only).* Four pure random-walk pens were added, fixed before any was scored: a smooth walk
whose turning rate itself drifts at random (`curl`), the same with random pen lifts (`curl_lift`), and mirrored
"inkblot" versions of both (`rorschach`, `rorschach_lift`). Of each pen's 2,000 most monkey-like drawings (by the
sketch classifier), CLIP independently ranked monkey first for 53 (`curl`), 77 (`curl_lift`), 100 (`rorschach`)
and 106 (`rorschach_lift`), compared with 1 or 2 for every Experiment 1 walk and 62 for the mirrored shapes.
The top drawings look like hand-drawn monkeys: sitting with a curled tail, hanging by an arm or tail,
squatting with arms up.

*The long hunts (100,000,000 drawings each, about 52 minutes each at 32,000 drawings/s).*

| Pen | Classifier >= 0.9 monkey | >= 0.99 | Best | Candidates kept | CLIP ranks monkey first |
|---|---:|---:|---:|---:|---:|
| `curl_lift` (pure random walk with lifts) | 118,137 | 4,112 | 0.9993 | top 2,000 | 103 |
| `rorschach_lift` (the same, mirrored) | 93,241 | 6,256 | 0.9998 | top 20,000 | 1,434 |

Judged by eye at full size (not blind: Claude knew the label):

* `rorschach_lift` drawing **58,657,339**: round head with ear loops on both sides, two eyes, a snout, sitting on
  spread legs. The clearest monkey found. Also 66,674,878 (heart-shaped face mask on a sitting body),
  40,098,035 (big ears, curled muzzle) and 21,744,833 (hanging by both raised arms).
* `curl_lift` drawing **31,392,989**, with no mirror and no shapes at all: a hunched body with a looped head and a long
  tail curling off to the side, a sitting monkey once you see it. Pure random walks get to "monkey doodle"; the mirror
  is what turns doodles into faces.

`results/monkey/best_rorschach_lift_100M.png` and `best_curl_lift_100M.png` show them large; every candidate,
with index and seed, is in `results/monkey/candidates_*.json` and regenerates exactly with
`drawwalk.pens.generate_one(PENS[pen], index)`. Whether "anyone would say certainly a monkey" still needs people
who haven't been told what to look for.

*The deep hunt (2026-11-29 to 2026-12-02, finished).* Every pen, the shape pens included, now runs in rounds
(`scripts/marathon.py`): 50M, 200M, 500M, 1B, 2B ... drawings each, double for the mirrored pens, which make the best
monkeys. Two new pens joined, fixed in [PENS.md](PENS.md) before being scored: `sprout` and `sprout_mirror`, curl walks whose
pen lifts restart on ink already drawn, so extra strokes branch off the drawing like limbs and tails instead of floating free.
Besides the monkey leaderboard, each hunt now keeps the classifier's 500 surest drawings for every one of the 345
categories; CLIP scores every drawing that ever reaches one of those lists (`scripts/mine.py`, cached), and its
agreements go to `results/deep/` and the gallery's "Deep hunt" tier. Hunts that predate the category lists backfill them
from index 0 so every count covers all drawings. Scoring runs at about 33,000 drawings/s on one RTX 4070 SUPER, the
GPU being the limit (folding BatchNorm and fp16 gave no gain), so 1B drawings take about 8.5 hours per pen.

It ended at **6.3 billion drawings**: rounds 1 and 2 for every pen, then round 3 for the six pens that make the
most monkeys (1B each for `rorschach_lift`, `sprout_mirror` and `rorschach`; 500M each for `curl_lift`, `sprout` and
`curl`; 200M for the other nine). A Windows update then restarted the machine and the hunt was left there.
CLIP picks the classifier's own label first for 271,841 drawings that reached the per-category lists, 247,815 of
them things rather than shapes such as line or circle.
The finished tables, the best monkeys and the best drawing per category are on [results/README.md](results/README.md).

## Setup actually run

| | |
|---|---|
| Hardware | NVIDIA RTX 4070 SUPER (12 GB), Intel i7-14700K (20 cores), 64 GB RAM, Windows 11 |
| Software | Python 3.12.10, torch 2.11.0+cu128, numba 0.68.1, numpy 2.5.4, open_clip_torch 4.2.2 |
| Training data | Quick, Draw! simplified strokes, first 4 MB of each of 345 categories (1.38 GB, downloaded in 124 s); recognised drawings only; 3,449,675 train / 345,000 val / 690,000 held-out calibration |
| Classifier | CIFAR-style ResNet-18, 32 x 32 input, 6 epochs, 39 min. Temperature 0.854 |
| Classifier quality (690k held-out real drawings) | top-1 82.1%, top-3 95.0%, ECE 0.021; at p >= 0.9 it is right 96.7% of the time (covers 59.7% of drawings) |
| Walks | 4 x 1,000,000 generated, 4 x 1,000,000 scored, **0 rejected** (no filtering) |
| Throughput | 24,500 walks/s end to end for the baseline (generation 1.47M/s, rendering 121k/s, GPU scoring 31k/s); 1M walks in about 41 s |
| Second model | OpenCLIP ViT-B-16, `laion2b_s34b_b88k`, zero-shot over the same 345 labels |

## Results by pen

Rates are per million walks. "Concrete" excludes 8 pure shapes (circle, square, triangle, hexagon,
octagon, line, squiggle, zigzag), fixed before the run.

| Pen | p >= 0.9 concrete | p >= 0.99 | p >= 0.999 | Top walk | Blind review: finalists named | Blind review: random >=0.9 sample named | Recognisable & >=0.9, per million (95% CI) |
|---|---:|---:|---:|---|---:|---:|---|
| baseline: 8 directions, 20-500 steps | 38,243 | 1,008 | 11 | dragon 0.99974 (#263468, 42 steps) | 0 / 26 | 0 / 36 | 0 (0 to 3,687) |
| short: 5-60 steps | 82,642 | 6,479 | 53 | mermaid 0.99988 (#71577, 32 steps) | 3 / 19 (2 clearly) | 4 / 36 | 9,182 (3,642 to 20,921) |
| persistent: 80% keep direction | 80,113 | 5,472 | 88 | camouflage 0.99975 (#114000, 423 steps) | 2 / 25 | 0 / 8 | 0 (0 to 25,990) |
| smooth: gently turning heading | 164,523 | 23,758 | 629 | camouflage 0.99993 (#878466, 409 steps) | 2 / 12 | 0 / 8 | 0 (0 to 53,374) |

Controls in the same blind review: people's held-out drawings named 18 / 28 (15 clearly; strict
matching counts "car" for a pickup truck as a miss); walks picked uniformly at random named 1 / 32.

### The winners

* **Highest classifier score, baseline:** walk #263468 (seed64 10252306537689416785, 42 steps):
  "dragon", p = 0.99974, above 99.6% of people's real dragon drawings. It is a zigzag line.
  Quick, Draw! dragons are drawn with zigzag spiky backs; the classifier learned "zigzag = dragon".
  Image: `results/baseline/winner.png`; runners-up `results/baseline/top100_concrete.png`.
* **Most recognisable (blind review, "clearly"):** short walk #618397, a five-pointed **star**
  (p = 0.998), and short walk #290476, a **floor lamp** (p = 0.998). All 12 walks the reviewer
  recognised: `results/review_matches.png`.
* **The dog from the brief:** no walk in any run reached p >= 0.9 for dog in the baseline (best 0.876, #960197).
  The smooth pen reached 0.956 (#177695).

### Where the confidence goes

The classifier's top label for the baseline walks: camouflage 44.7%, tornado 13.1%, blackberry 8.7%,
dragon 5.0%, garden 2.8%, hurricane 2.5%. Of the 38,243 walks at p >= 0.9: camouflage 23,035, dragon 4,640,
campfire 2,178, garden 1,505. Quick, Draw! players drew these as blotches, spirals, loops and spikes,
so random scribble is a texture match for them. 270 of 345 categories were ever a walk's top label.

Shorter baseline walks reach high scores more often: 74,393 per million at 20-49 steps vs 24,824 at
400-500 steps. For the smooth and persistent pens the trend reverses, because long walks become dense
blobs the classifier calls camouflage.

### Independent checks

* **CLIP agreement.** CLIP puts the true label in its top 5 for 43.4% of real drawings (chance 1.4%).
  For the top 2,000 concrete walks it includes the CNN's label in its top 5 for 5.9% (baseline),
  8.3% (short), 5.3% (persistent), 21.6% (smooth). For uniformly random walks: 7.6%, 7.8%, 5.2%, 11.0%.
  With labels shuffled: 2.7%, 1.8%, 0.6%, 20.1%. Top-scoring walks agree with CLIP no more than random
  walks do; the smooth pen's high number is label-frequency overlap, matched by shuffled labels.
* **Perturbation stability** (24 small rotations, squashes, mirrorings and pen widths): the top 100
  concrete walks keep a median 0.96 (baseline) to 0.99 (smooth) of their label probability, as much as
  confident real drawings (0.95). These are stable, systematic shortcuts, not fragile adversarial flukes,
  so stability can't separate them from real recognition.
* **Blind review.** Claude (the AI that ran the experiment) reviewed 158 + 72 tiles without labels.
  Answers were fingerprinted before unblinding (round 1 SHA-256 bbec3cf8..., round 2 8b773325...).
  Round 2 was done after round 1 was unblinded, so the reviewer knew which labels were common overall.
  Files: `results/review*/`, `results/review_estimates.json`.

## Limitations

* Recognition was judged by one AI reviewer, not by people. The published page includes a 40-tile human
  blind test whose answers are stored for the owner; until people take it, "recognisable" means
  "recognisable to Claude".
* Small review samples: the baseline bound (fewer than 3,687 per million) comes from 36 random reviews and covers
  only walks scoring >= 0.9; walks below that were checked only through 32 random controls.
* The classifier sees a cropped, centred 32 x 32 render with a fixed pen width. Someone viewing the whole
  128 x 128 square sees a small drawing in a corner.
* Only the 345 Quick, Draw! categories can be found, and some are nearly abstract (lightning, stairs, camouflage).
* One classifier, trained once, on the first ~4 MB of each category's recognised drawings.
* Step length, boundary rule, step-count range and the 0.9 threshold were chosen before the runs and not tuned.

## Files

* `results/<run>/summary.json`: rates, quantiles, class counts, step bins, winners, timings, hardware.
* `results/<run>/top100*.json`, `best_per_class.json`: index, 64-bit seed, steps, label, probability,
  top 5, real-drawing percentile and the **exact path** of each walk. Images: matching `.png` files.
* `results/baseline/scores_all_walks.npz`: per-walk steps, top-5 labels and log-probabilities for all 1,000,000 baseline walks.
  Variant per-walk scores regenerate with `scripts/run_experiment.py --config <name>` (about 40 s each).
* `results/<run>/clip_check.json`, `robustness.json`; `results/classifier_report.json`; `results/benchmark.json`.
* `models/sketchnet32.pt` (classifier + temperature + training history), `models/calibration_real.npz`.
* `logs/`: the console output of every stage.

## Next experiments this suggests

* More pens, fixed in advance and reported separately: pen lifts (multi-stroke drawings), random
  geometric primitives (arcs, ellipses, lines), optional mirror symmetry. The short pen's results
  suggest fewer, longer strokes matter more than raw volume.
* Human blind review at scale, to turn the AI-reviewer bound into a human one.
* Spend a large budget (1B walks, about 11 h of GPU scoring) only on the pen with the best reviewed hit rate.
