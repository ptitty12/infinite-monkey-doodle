# Hunt results

**Finished.** 6,300,000,000 random drawings scored between 2026-11-29 and 2026-12-02, at about 33,000 per second on one GPU. Pens ran in rounds, the most monkey-productive first, so they got the most drawings; the hunt was stopped during round 3 of 7.

Every drawing regenerates exactly from its pen and number (see [PENS.md](../PENS.md)). Nothing here has been judged by people yet.

## Best monkeys

Random-walk pens only, ranked by how sure both models are (the sketch classifier and CLIP, which must independently pick monkey out of 345 labels). Not yet judged by people.

![best monkeys](monkey/best_both_models.png)

Current pick for the landing page (`rorschach_lift`, a mirrored random walk):

<img src="../site/landing/monkey.png" width="300" alt="current landing-page monkey">

## Every pen

| Pen | Drawings | Monkey >= 0.99 | Best monkey p | CLIP also says monkey | Both models agree (other things) | Categories |
|---|---:|---:|---:|---:|---:|---:|
| [rorschach_lift](deep/sheet_rorschach_lift.png) | 1,000,000,000 | 62,284 | 0.9998 | 1992 | 28875 | 224 |
| [sprout_mirror](deep/sheet_sprout_mirror.png) | 1,000,000,000 | 63,250 | 0.9998 | 1604 | 28155 | 219 |
| [rorschach](deep/sheet_rorschach.png) | 1,000,000,000 | 103,739 | 0.9999 | 1944 | 31633 | 227 |
| [curl_lift](deep/sheet_curl_lift.png) | 500,000,000 | 20,183 | 0.9997 | 1123 | 19376 | 223 |
| [sprout](deep/sheet_sprout.png) | 500,000,000 | 16,308 | 0.9995 | 1466 | 22332 | 229 |
| [curl](deep/sheet_curl.png) | 500,000,000 | 11,481 | 0.9997 | 947 | 22638 | 230 |
| [primitives_mirror](deep/sheet_primitives_mirror.png) (shapes) | 200,000,000 | 3,064 | 0.9996 | 1241 | 21683 | 209 |
| [smooth](deep/sheet_smooth.png) | 200,000,000 | 5,096 | 0.9995 | 38 | 8545 | 168 |
| [lift](deep/sheet_lift.png) | 200,000,000 | 2 | 0.9948 | 6 | 4258 | 151 |
| [strokes_smooth](deep/sheet_strokes_smooth.png) | 200,000,000 | 1,955 | 0.9995 | 53 | 8594 | 158 |
| [short](deep/sheet_short.png) | 200,000,000 | 7 | 0.9951 | 4 | 10450 | 156 |
| [baseline](deep/sheet_baseline.png) | 200,000,000 | 6 | 0.9936 | 3 | 4529 | 140 |
| [persistent](deep/sheet_persistent.png) | 200,000,000 | 2 | 0.9929 | 1 | 11377 | 159 |
| [strokes_straight](deep/sheet_strokes_straight.png) | 200,000,000 | 0 | 0.1347 |  | 10430 | 100 |
| [primitives](deep/sheet_primitives.png) (shapes) | 200,000,000 | 632 | 0.9989 | 424 | 14940 | 189 |

Pen names link to that pen's best drawing per category. "CLIP also says monkey" counts, among the pen's 20,000 most monkey-like drawings, those CLIP ranks monkey first.

## Best drawing per category

Across all pens: the classifier's label, confirmed as CLIP's own first choice. Unreviewed.

![best per category](deep/sheet_all.png)

How it was run: [README](../README.md#the-monkey-hunt). Pens are fixed in PENS.md before they are scored; the models only sort what the pens made.
