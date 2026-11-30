# Spatial curb concept — version 0.1.3

Val09 now scores **40/40 STOP frames (100%)**, up from the previous review model's 30/40 (75%). All six STOP validation clips remain excluded from training. The exact portable export, not just cached tensors, was checked. The longer original-source video scores 39/40 during the same annotated stop: its first frame is borderline under the different encoding. This is a substantial development-set improvement, not a claim that every curb is solved.

## Why the previous model struggled

The old curb representation pooled each view into six regions. The missing early val09 frames had low, unstable `at_curb`, despite a visible boundary. Adding a small residual head to the old prediction did not solve it: the old model was already confident on most training STOPs, leaving little useful corrective gradient. A direct spatial concept head learned the curb task much better. Adding same-domain GO examples was essential; the no-new-GO control produced many false STOPs.

A ResNet spatial head reached 39/40; a stronger frozen pretrained encoder reached 40/40 in both seed experiments. Longer training sometimes regressed, so checkpoints were selected using all six clips plus unused GO frames, with a 98.5% per-recording GO floor. This repeated model selection makes the clips development validation, not a blind test.

## Current computation

```
One current camera frame
  ├─ existing YOLO / appearance / depth-student pipeline → other concepts
  └─ full view + ground crop (same frame)
       → frozen Depth Anything V2 Small / DINOv2 encoder
       → two spatial patch maps, 384 × 14 × 20 each
       → learned spatial head → at_curb
Learned concepts → existing fuzzy rules → STOP/GO probabilities
Probabilities / concepts → existing timestamp-based controller (when enabled)
```

The new head uses 1×1 and 3×3 convolutions, GroupNorm, a 4×5 spatial pool and a small MLP (91,937 parameters). Its output is a curb logit, not an action. It receives image features, without speed, timestamps, recording IDs or frame labels. The other concept branches remain the held-out `combined_seed2` base. The former fused curb prediction is replaced when the new weights are present; legacy bundles still use the original path.

The extra encoder is the pretrained **encoder portion** of the existing outdoor metric Depth Anything V2 ViT-S checkpoint. Its depth decoder is absent. It supplies latent visual/geometry features, not calibrated depth distances. The existing object-depth student remains unchanged. Both new modules are checksum-verified TorchScript files; inference requires neither the Depth Anything source tree nor a download. The spatial branch falls back to CPU on MPS because its uneven patch pooling is unsupported there.

## Learning and split

Training remains per frame. Three augmented views of the same frame are used for consistency; they are not a temporal window. The old 5,815-item cache contributes 5,345 training items after excluding all 250 sampled items from the six validation clips and 220 IGNORE rows. Another **541 Day 2 assumed-GO frames** are added.

The new curb probability passes through the unchanged fuzzy action equations. Loss includes weighted focal STOP/GO BCE, an existing white-line-only curb-negative penalty, augmentation consistency and small logit regularization. No new manual curb annotations were added. The existing signal/white-line/crossing values are frozen. No person/vehicle/object path atom is reintroduced into the action rules.

GO candidates come from alternating 60-second blocks, only seconds 10–49 in training blocks. Five-second buffers separate them from evaluation; candidates within 30 seconds of a held-out STOP event are removed. The existing annotation margins and a frozen-baseline score filter remove ambiguous GO candidates. There is no overlap with the 1,036 reported GO evaluation frames. Their labels are assumed from being outside annotated STOP intervals, not new human semantic ground truth.

Selected recipe: seed 20261203; LR 4e-4, AdamW weight decay 0.01; epoch 10 of a 50-epoch cosine schedule; category count exponent 0.75; new-STOP weight 3, new-GO weight 0.5 and old-data weight 0.3; same geometric/photo/shadow views as the preceding experiment. **No all-data refit consumed these validation clips afterward.**

## Native exported-model results

All action thresholds remain 0.5. No smoothing or threshold reduction was used to obtain these numbers.

| Held-out STOP clip | Previous review model | New export |
|---|---:|---:|
| 02 | 20/20 | 20/20 |
| 09 | 30/40 | **40/40** |
| 104953-01, white line | 47/50 | 47/50 |
| 104953-02, signal | 364/400 | 365/400 |
| 104953-05 | 18/20 | **20/20** |
| 104953-07 | 17/20 | **19/20** |

On the **same unused GO frames**, previous versus new:

| Recording | Previous review model | New export |
|---|---:|---:|
| 102202 | 756/759 (99.60%) | 753/759 (99.21%) |
| 104953 | 272/277 (98.19%) | 276/277 (99.64%) |

The GO tradeoff improves by one frame overall, with three more errors in one recording and four fewer in the other. These denominators differ from the earlier all-GO audit because 541 frames now supply training and nearby frames are buffered out. Comparing percentages across those different splits would be misleading.

## Perturbations, timing and runtime

On fixed post-selection val09 perturbations, darkened-image recall rises 67.5% → 97.5%; brightened-image recall rises 70% → 100%; strong synthetic ground-shadow recall rises **10% → 72.5%**. Strong shadows remain a failure mode. These are modified versions of the same clip, not independent scenes.

The 20-second original-source approach/departure clip starts at camera 21:55. During the annotated 22:05–22:09 STOP interval, 39/40 frames predict STOP; 22:05.0 is the borderline miss. The model also emits two isolated pre-stop votes. This review shows raw probabilities, without controller confirmation or operator latches. The controller's temporal policy is unchanged and is not validated by these per-frame counts.

On the available A100, one decoded 960×620 frame with full YOLO signal tiling took a median **51.4 ms (~19.4 FPS)** versus 39.4 ms before (25 timed iterations after five warmups). This excludes capture/decode and does not establish RTX 5070 performance. Model-allocated peak memory was 363 MB; that excludes driver/context and other processes. The new encoder adds approximately 85 MB of weights, bringing the bundle to roughly 190 MB.

Six existing review videos were replaced in the same local directory, with detections, all six displayed action concepts and temporal heatmaps. `val09_approach_departure.mp4` adds the longer source context. [Machine-readable audit, hashes and stress results](SPATIAL_CURB.json). [Training code and private-cache requirements](../experiments/spatial_curb/README.md).

The CLI warms its inference paths before opening capture, avoiding multi-second TorchScript compilation delays on the first live frames. All 45 local tests pass, including a regression test for that startup order. A separate source-only CLI run confirmed 40/40 val09 STOP predictions using the installed bundle.
