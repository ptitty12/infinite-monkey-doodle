# infinite-monkey-doodle

How often does a pen moving at random draw something recognizable?

This repo generates millions of independent random pen walks, each confined to its
own square, scores every walk against the 345 object categories of Google's
Quick, Draw!, and tries hard not to fool itself about what the scores mean.
See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) for the original question and
[RESULTS.md](RESULTS.md) for what we measured.

**Headline:** the classifier was at least 90% sure that 38,243 of 1,000,000 baseline walks showed a real object,
but a blind reviewer named that object for none of the 62 high scorers examined. Shorter walks gave the only
clearly recognisable drawings found, a star and a floor lamp.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| data | `scripts/fetch_quickdraw.py` | Range-downloads the first 4 MB of every category's simplified-stroke `.bin` file (14k to 59k drawings per class, 1.38 GB total) |
| data | `scripts/prepare_quickdraw.py` | Keeps drawings the game recognised, shuffles, splits 10k train / 1k val / 2k held-out calibration per class, renders with **the same rasterizer used for walks** |
| model | `scripts/train_classifier.py` | CIFAR-style ResNet-18 on 32x32 renders, 6 epochs, then temperature scaling on the validation split |
| calibration | `scripts/calibrate.py` | Scores the 690k held-out real sketches: accuracy, reliability, and per-class score distributions |
| experiment | `scripts/run_experiment.py` | Generates N walks, renders, scores every one, stores a compact per-walk summary. Resumable by chunk |
| analysis | `scripts/analyze.py` | Rates at thresholds, winners, top-100 lists with exact paths, galleries |
| second model | `scripts/clip_check.py` | Zero-shot OpenCLIP (ViT-B-16, LAION-2B) over the same 345 labels, on finalists and random controls |
| stability | `scripts/robustness.py` | Re-scores finalists under 24 small perturbations, against a confidence-matched real-sketch reference |
| review | `scripts/review.py` | Blind review grids mixing finalists, random walks and real sketches, plus scoring of blind answers |
| report | `scripts/build_site.py` | Packages results into `site/data.json` for the interactive report and blind test (`site/index.html`) |
| two models | `scripts/coherence.py` | CLIP over every drawing the classifier scored >= 0.9, to find drawings both models agree on |
| gallery | `scripts/build_gallery.py` | Packages blind-review hits, hand-curated picks and two-model agreements into `site/gallery.json` |
| hunt | `scripts/hunt.py` | Streams one pen for any number of drawings (billions), keeping only the top candidates for a target class and the 500 surest drawings of every one of the 345 categories; resumable |
| hunt check | `scripts/monkey_check.py` | CLIP and stability checks on hunt candidates; shortlist sheet for a human (or Claude) to judge |
| deep mine | `scripts/mine.py` | CLIP on every drawing that has been on a pen's category leaderboards (cached); two-model agreements to `results/deep/` |
| marathon | `scripts/marathon.py` | Runs every pen in rounds (50M, 200M, 500M, 1B, 2B ... drawings each), mining after each pen; plan in `runs/marathon/plan.json` |
| all | `scripts/run_all.py` | Runs every stage in order |

Everything is reproducible from a walk's index: each walk's RNG stream is
`splitmix64(master_seed, index)`, so `drawwalk.walks.generate_one(cfg, index)`
returns the exact path. No images are stored for the 1M walks; only a 40-byte
score summary per walk.

## The monkey hunt

The running goal is the infinite monkey theorem, literally: a random pen that, given enough tries,
draws a monkey anyone would recognise. The pens are fixed in [PENS.md](PENS.md) and never see a
classifier; the classifier and CLIP only sort what the pens made. Choose a pen with `--pen`:

```powershell
python scripts/run_experiment.py --list
python scripts/hunt.py --pen primitives_mirror --target monkey --n 100000000
python scripts/monkey_check.py --pens primitives_mirror
```

To leave the GPU hunting with every pen for hours or days:

```powershell
python -u scripts/marathon.py >> logs/marathon.log
```

It resumes wherever it stopped. To stop it cleanly, create an empty file `runs/STOP` (the running hunt
checkpoints and exits); killing it is also safe and loses at most ~30 seconds. While it runs, Windows is
asked not to idle-sleep. Pens, weights and round sizes in `runs/marathon/plan.json` can be edited while it runs.

**Results of the finished hunt** (2026-11-29 to 2026-12-02, 6.3 billion drawings): every pen, the best
monkeys and the best drawing per category are on [results/README.md](results/README.md)
(`python scripts/live.py --final` rebuilds that page). While a marathon runs, `scripts/live.py` pushes the
same kind of page every 10 minutes to the repo's `live` branch, as a single replaced commit so that branch never
grows a history.

## The walk (baseline, pre-registered in the brief)

* 128 x 128 square, positions continuous in [0, 128]^2, uniform random start
* step count uniform on {20, ..., 500}
* each step: one of 8 equally likely directions (multiples of 45 degrees), fixed length 4 px
* boundary: a step that would leave the square is rejected and the direction redrawn
  uniformly among the valid ones (the pen never leaves the square and never slides along a wall)
* the generator never sees a classifier; it is never steered toward objects

Variants change one idea each and are reported separately: `short` (5-60 steps),
`persistent` (80% chance to repeat the previous direction), `smooth`
(continuous heading, turn ~ N(0, 25 degrees) per 3 px step). See `drawwalk/configs.py`.

## What the classifier sees

The drawing is cropped to its bounding box, scaled to fit 28 px inside a 32 x 32
frame, and drawn with a 1.5 px antialiased pen (4x supersampled), the
same normalisation Quick, Draw! applies to people's drawings. Real sketches and walks go
through identical code (`drawwalk/render.py`), so differences in score are not
renderer differences.

## Running

```powershell
python -m venv venv
venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python scripts\run_all.py
```

On Windows, keep the virtual environment at a short path: Numba's compiled
modules fail to load past the 260-character path limit.

Smoke tests: `python -m pytest -q tests`.

## Data and licences

Quick, Draw! data: Google, CC BY 4.0 (https://github.com/googlecreativelab/quickdraw-dataset).
OpenCLIP weights `laion2b_s34b_b88k`: MIT-licensed code; weights from LAION.
The trained classifier (`models/sketchnet32.pt`, 44 MB) is committed so scores reproduce exactly; `scripts/train_classifier.py` retrains it (39 min on an RTX 4070 SUPER).
