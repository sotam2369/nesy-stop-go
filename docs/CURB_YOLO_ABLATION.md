# Does adding YOLO help the curb concept?

The current model was pushed publicly at [761bd40](https://github.com/sotam2369/nesy-stop-go/commit/761bd40) **before** starting these experiments; its CI passed. Eight matched trials then tested detector inputs. The result does not justify replacing that published model: YOLO has only a small effect, and sharper predictions also appear in the image-only control.

## Controlled experiment

All four conditions use the same spatial head capacity, frozen DINO features, labels, loss, sampling, initialization and random schedule within each seed. The only conditional change is which detector tokens are allowed into the fusion head. Seeds are 20261203 and 20261204, ten epochs of the same 50-epoch schedule, unchanged threshold 0.5, and the same 98.5% per-recording GO selection floor.

Inputs preserve up to five individual boxes per class. Each includes class, confidence, center, width, height, area, bottom position and centrality. A shared per-box neural encoder uses confidence-weighted mean/max pooling, then fuses 32 detector features with the spatial representation before the curb MLP. Empty input has exactly zero detector context. The curb concept still learns through final STOP/GO fuzzy-rule losses; no direct RGB/box-to-action classifier is added.

- `none`: all box evidence masked; matched image-only control.
- `all`: all 20 classes; normal score thresholds (0.15 general, 0.02 signals).
- `cues`: tactile paving, white line, crosswalk, stairs, steps, at 0.15.
- `cues_low`: those same five classes at 0.02, evaluated separately as a threshold change.

The new detector context uses full-view detections. The existing signal-tile path remains active for the unchanged signal concepts. All three training augmentations are the same frame's clean/geometric-photo/shadow views, with detections recomputed on each transformed image. They are not successive frames.

There are 5,345 original training items plus the same 541 separated GO examples. All six STOP clips (550 evaluation frames), GO buffers, and the 1,036 GO evaluation samples remain excluded exactly as before. These are repeatedly reviewed development clips, not blind recording tests. GO truth outside annotated stop intervals is assumed, not new manual semantic annotation.

## Actual native inference — seed 1

The portable published pipeline and four candidate heads shared the same live detections and frozen spatial features. Counts matched the cached comparison. STOP/GO thresholds and controller behavior were not changed.

| Condition | Val09 STOP | Val09 mean STOP score | All six STOP clips | Unused GO |
|---|---:|---:|---:|---:|
| Published model | 40/40 | 79.9% | 511/550 | 1029/1036 |
| Matched image-only | 40/40 | 91.7% | 511/550 | 1024/1036 |
| All YOLO boxes | 40/40 | 91.1% | 512/550 | 1025/1036 |
| Curb cues >=15% | 35/40 | 69.2% | 503/550 | 1030/1036 |
| Curb cues >=2% | 40/40 | 89.2% | 512/550 | 1018/1036 |

The all-box model gained one GO frame against its matched image-only control in **each seed**. It gained one STOP frame in seed 1 and none in seed 2. Against the actual published checkpoint, seed 1 gained one STOP frame but lost four GO frames. This is too small and mixed to establish a useful overall gain.

The seed-1 matched image-only control averages **91.7% STOP on val09**, versus **91.1% with YOLO**. In seed 2 the corresponding scores are 83.8% and 84.2%. Thus the added detections do not consistently make the output more binary; retraining/initialization also changes confidence. The published head differs from these matched controls in fusion input width and initialization, so its confidence change cannot be attributed to YOLO.

Balanced Brier scores (lower is better), averaging STOP clips and GO recordings separately, change only slightly with YOLO: 0.01878 → 0.01870 in seed 1, and 0.02044 → 0.02015 in seed 2. The fraction of balanced samples below 10% or above 90% changes 87.37% → 87.50% and 80.74% → 80.60%, respectively. That does not demonstrate reliable sharpening.

## What the detector supplies

At the standard threshold, val09 contains **zero curb-cue boxes in 40 frames**. Even at 0.02, only **8/40** frames contain one of the five cue classes. Four other validation clips likewise have no standard-threshold cue boxes. The low-confidence setting adds candidates but also increases false STOPs in one seed; weak detections are not necessarily useful detections.

A cached intervention removed all YOLO inputs from each trained all-box model while keeping the image fixed. It changed **no hard decisions** on the checked development samples. Mean absolute `at_curb` changes were 0.076 and 0.139 percentage points (maxima 1.56 and 3.90 points). Removing person/vehicle boxes also caused no action flips. This shows little current detector contribution, not proof that the model is universally free of shortcuts.

The likely next detector-side improvement is reliable curb-cue detection in this camera view. Simply adding the present boxes is not a substitute for that. The existing spatial image branch remains the useful source of curb evidence.

## Review artifacts and decision

The existing local `passing_robot_prototype/day2_val_videos/` directory now also contains:

- `val09_yolo_comparison.mp4`: all five readouts on the held-out clip.
- `curb07_yolo_comparison.mp4`: the case with the one-frame STOP gain.
- `val09_yolo_approach_comparison.mp4`: 20 seconds including approach and departure.

The top bar and six concept bars show the published model. The comparison panel shows each trial's curb/STOP/GO percentages; the matrix shows concept and action-score history. Up to two low-confidence curb candidates are highlighted for review. The long clip produces 41 raw STOP votes with the published head versus 52 with the matched image-only and all-box heads; surrounding approach/departure margins lack independent per-frame action labels, so this is a timing review, not a claim that all extra votes are errors.

The **default weights and production runtime remain unchanged**. Optional trained trial heads and a cache-independent comparison API are saved under [experiments/curb_yolo](../experiments/curb_yolo/README.md). Full results, detection counts, split description, native counts and weight hashes are in [the machine-readable report](CURB_YOLO_ABLATION.json).

Verification: 49 local tests pass, including box-order invariance, actor/vehicle exclusion in curb-cue mode, separate threshold handling, and top-five token geometry. The optional comparison API was also run successfully with no private training-cache directory available.
