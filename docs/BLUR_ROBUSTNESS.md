# Blur robustness — December 4, 2026

Version 0.1.4 replaces only the spatial curb head with a blur-trained continuation. The frozen encoder, detector, other concept heads, logic and thresholds are unchanged. There are no additional inference passes or models. Probability-only output remains the CLI default.

The original blur concern was real: on 14 selected high-STOP frames, nine-pixel vertical blur changed six to GO. After training, none of those 14 changed to GO. This was confirmed through full native perception, with detections and all concepts recomputed. It is a measured improvement, **not proof of absence of every shortcut or guaranteed operation**.

## Training

The same 5,886 training examples were retained: 5,345 original source items and 541 GO samples. Six STOP clips, the existing disjoint GO evaluation blocks, and their exclusion buffers stayed outside gradients. No newly uploaded files were added to training. The uploads have been reviewed repeatedly and some overlap; independence of their underlying source recordings is not established.

Every training frame, from either class, received vertical blur and an additional mixed blur view. Vertical kernels ranged from 5 to 13 pixels. The second view used Gaussian blur or motion blur at several directions and sizes up to 15 pixels. Transform selection never used the action label. The existing clean, geometry/photo and shadow views were retained.

Each view receives the original STOP/GO target through the unchanged fuzzy rules. A consistency loss aligns the blurred curb logit with the original head's clean-view probability; a clean-view anchor protects existing behavior. These are soft, fixed-teacher consistency targets, not new human semantic concept annotations. They can preserve errors already present in the teacher. Existing white-line-only curb-negative loss and category weights remain in use.

Two variants were actually trained for 18 epochs each, initialized from `dino_balanced`, with AdamW LR 8e-5 and a cosine schedule. Blur/clean consistency weights were 2/1 and 6/2. The selected model is **epoch 1 of the 2/1 trial**, chosen for improved blur performance with no reduction in any clean evaluation group's correctness count. Later epochs often sacrificed clean performance. There was no all-data refit afterward.

## Native clean verification

The exported candidate was rerun on the same 1,586 native frames as the previous checkpoint:

| Saved labels | Previous | Blur-trained |
|---|---:|---:|
| STOP | 511/550 | 512/550 |
| Assumed GO | 1,029/1,036 | 1,029/1,036 |

Per-frame comparison found **zero newly incorrect frames** and one recovered STOP (curb07 at clip time 1.9 s). Val09 remained 40/40. These are repeatedly used development checks, not blind semantic accuracy. Some labels are derived from motion and include reaction-delay discrepancies already documented in the action audit.

## Blur checks on the matched evaluation frames

The table isolates the curb branch: original non-curb atoms are held fixed while blurred image features drive the curb head. It is not full-pipeline blur accuracy. The 21-pixel vertical kernel is stronger than any training kernel.

| Condition | Previous STOP correct /550 | New STOP correct /550 | Previous GO correct /1,036 | New GO correct /1,036 |
|---|---:|---:|---:|---:|
| Clean | 511 | 512 | 1,029 | 1,029 |
| Gaussian 5 | 499 | 505 | 1,031 | 1,033 |
| Vertical 9 | 463 | 512 | 1,035 | 1,014 |
| Vertical 21 | 48 | 458 | 1,036 | 1,030 |
| Diagonal 13 | 497 | 509 | 1,033 | 1,017 |

The tradeoff is explicit: blurred GO inputs can produce additional false STOPs. For vertical9, those increase from 1 to 22 assumed-GO frames. The model became more conservative under blur, rather than uniformly improving every metric.

![Both classes under blur](BLUR_ROBUSTNESS.png)

## Full-pipeline intervention on uploaded clips

The original 42 frames were frozen before retraining: first, highest-STOP and last frame from each of the 14 uploads. They include overlapping scenes and deliberately selected peak frames; they are not 42 independent random test samples. Every image was rerun through YOLO, all concept heads and the probability rules for both old and new models.

| Added blur | High-STOP frames changing to GO: previous | New |
|---|---:|---:|
| Gaussian 5 | 0/14 | 0/14 |
| Vertical 9 | 6/14 | 0/14 |
| Vertical 21 | 14/14 | 2/14 |
| Diagonal 13 | 3/14 | 0/14 |

There is still one threshold flip among all 42 frames under vertical9 (a GO-to-STOP flip). Stronger blur still fails on two selected STOP frames. Signal, white-line and object detections can also degrade under blur; this training only adapted the curb head. The remaining green-release instability is not established as fixed by these results.

## Current artifacts

On the 2,700 uploaded frames, 64 predictions changed from GO to STOP and none changed from STOP to GO. These frames lack reviewed semantic action labels, so those changes cannot be counted as accuracy gains; some may be additional unwanted STOPs. The old predictions are preserved for comparison.

All 14 uploaded videos are re-exported at the existing `passing_robot_prototype/day2_val_videos/new_vids2_*_probabilities.mp4` paths. The review page is `new_vids2_probabilities.html`. They show the updated probability-only predictions, detections, six concepts and time heatmaps. Old frame predictions and the old checkpoint are preserved under `passing_robot_prototype/blur_robustness_20261204/` for comparison; no original upload was modified.

[Structured training and validation results](BLUR_ROBUSTNESS.json) include exact weight checksums and histories. [The fixed frame selection](BLUR_TEST_SELECTION.json) permits repeat testing without reselecting peak frames from the updated model. Experiments are in `experiments/spatial_curb/`; private source videos and feature caches are required to reproduce them.

The claim supported here is improved robustness to the tested blur conditions while preserving the matched clean-frame decisions. Absolute certainty about real-world performance, semantic correctness or freedom from all shortcuts is not supported.
