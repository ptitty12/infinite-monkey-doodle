# Pens

Every pen is a random process that never sees a classifier. Pens are fixed here,
before any of the new ones has been run or scored (written 2026-11-29, after
Experiment 1). They are not tuned per category, and each is reported separately
from the baseline. Select one with `--pen <name>`:

```powershell
python scripts/run_experiment.py --pen primitives --n 1000000
python scripts/run_experiment.py --list
```

All pens draw in a 128 x 128 square and are pure functions of (pen, master seed 20261129, drawing index).

## Experiment 1 pens (single continuous stroke)

| Pen | What it does |
|---|---|
| `baseline` | 8 equally likely directions, 4 px steps, 20-500 steps, uniform random start. Direction redrawn if a step would leave the square |
| `short` | `baseline` with 5-60 steps |
| `persistent` | `baseline` with an 80% chance of repeating the previous direction |
| `smooth` | continuous heading turning by N(0, 25 deg) per 3 px step, 20-500 steps |

## New pens (multi-stroke: the pen can lift)

| Pen | What it does |
|---|---|
| `lift` | `baseline` motion, 20-300 steps, but before each step the pen lifts with probability 0.03 and lands at a uniform random point, starting a new stroke |
| `strokes_smooth` | 1-6 strokes. Each starts at a uniform random point and is a `smooth`-style curve of 8-60 steps of 3 px |
| `strokes_straight` | 1-6 strokes. Each is a polyline through 2-5 uniform random points |
| `primitives` | 2-8 strokes. Each is one of {line, circle, ellipse, arc}, equally likely, centred uniformly so it fits in the square, size (radius or half-length) log-uniform on 6-48 px, ellipse aspect U(0.3, 1), random rotation, arc extent U(60, 300) deg. This is the vocabulary a hand-placed monkey face was built from |
| `primitives_mirror` | `primitives` with 1-4 primitives, each drawn together with its mirror image across the vertical centre line. Disclosed design bias: many objects and all faces are left-right symmetric |

How counts are drawn: every integer range is uniform and inclusive.
Each drawing uses two independent random streams seeded from (master seed, index):
one for its plan (how many strokes, which shapes, how long), one for positions and motion.

## Random-walk pens with drifting curvature (added 2026-11-29, before any was scored)

The primitives pens place circles and ellipses, which felt too close to drawing; these pens are pure
random motion. A smooth pen's heading turns by `w` each 3 px step, and the turn rate itself drifts:
`w_t = 0.97 w_(t-1) + N(0, 4 deg)`. The pen wanders, and now and then curls into a loop or spiral.
At the square's edge the turn is redrawn (up to 16 tries), then the heading is drawn uniformly.

| Pen | What it does |
|---|---|
| `curl` | one stroke, 50-400 steps |
| `curl_lift` | `curl`, but before each step the pen lifts with probability 0.01 and lands at a uniform random point with a fresh random heading |
| `rorschach` | `curl` with 30-250 steps, drawn together with its mirror image across the vertical centre line (an inkblot). Disclosed bias: symmetry, not shape |
| `rorschach_lift` | `curl_lift` with 50-400 steps, mirrored |

The parameters were set by looking at unscored samples only (to make sure loops sometimes form), never at classifier output.

## Sprouting pens (added 2026-11-29, before any was scored)

In the lift pens a new stroke starts at a random spot, so extra strokes float free. In real drawings almost every
stroke touches the ones before it (limbs, tails and ears grow out of a body). The sprouting pens keep the curl walk
and change only where a lifted pen lands: on a point the pen has already drawn, chosen uniformly along the ink so
far, with a fresh random heading. No shapes and no targets: it is still a blind random walk.

| Pen | What it does |
|---|---|
| `sprout` | `curl`, 50-400 steps; before each step the pen lifts with probability 0.02 and restarts on its own ink |
| `sprout_mirror` | `sprout`, mirrored across the vertical centre line like `rorschach_lift` |

The lift probability (0.02, about four branches per drawing) was set before anything was scored.

## Ruled out

* A pen that moves like a person doodles, with stroke lengths, turning angles and stroke starts fitted to real
  Quick, Draw! sketches (pooled over all 345 categories, so it would know nothing about monkeys). Ruled out by the
  owner as cheating: nothing a pen does may be learned from human drawings.

## What each pen does to the classifier (1,000,000 drawings each)

Per million drawings. "Monkey >= 0.9" counts drawings the sketch classifier gave a monkey probability of 90% or more,
whatever its top label; "CLIP agrees" counts how many of the 2,000 most monkey-like drawings CLIP also ranked
monkey first out of 345.

| Pen | Concrete object >= 0.9 | Labels it attracts most | Monkey >= 0.9 | CLIP agrees |
|---|---:|---|---:|---:|
| baseline | 38,243 | camouflage, tornado, blackberry | 0 | 0 |
| short | 82,642 | dragon, lightning, camouflage | 5 | 1 |
| persistent | 80,113 | camouflage, campfire, dragon | 0 | 0 |
| smooth | 164,523 | camouflage, dragon, scorpion | 814 | 2 |
| lift | 16,474 | animal migration, peas, camouflage | 1 | 1 |
| strokes_smooth | 64,953 | camouflage, squiggle, animal migration | 345 | 1 |
| strokes_straight | 65,757 | star, snowflake, windmill | 0 | 0 |
| primitives (shapes, set aside) | 53,974 | blueberry, squiggle, bracelet | 109 | 17 |
| primitives_mirror (shapes, set aside) | 93,837 | bracelet, circle, blueberry | 298 | 62 |
| curl | not run | | 767 | 53 |
| curl_lift | not run | | 1,234 | 77 |
| rorschach | not run | | 1,389 | 100 |
| rorschach_lift | not run | | 955 | 106 |

The shape pens were set aside as too close to drawing (a 31.2M-drawing hunt on `primitives_mirror` is kept for the record).
The long monkey hunts use `curl_lift` (the purest high-yield walk) and `rorschach_lift` (most two-model agreement).
