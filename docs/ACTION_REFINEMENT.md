# STOP/GO refinement and continuous-video audit — December 2, 2026

Three fine-tuning runs and two conservative weight averages were tested. The default runtime and every deployed weight remain unchanged. A small confidence increase did not establish better action accuracy or lighting robustness.

## What was trained

The spatial curb head was initialized from `dino_balanced`. Each example remains one frame; its three cached geometric/lighting variants contribute augmentation losses, not a temporal neural input. STOP/GO supervision passes through the existing fuzzy rules. The visual encoder, detector, remaining concept heads, controller rules and thresholds were frozen. This experiment did **not** fine-tune the encoder itself.

A new optional action-margin loss requests a signed STOP/GO logit margin of 2.2 (about 90% confidence) only for decisive training labels below 0.05 or above 0.95. Soft transition labels are excluded from this additional loss. Its default weight is zero, preserving the preceding recipe.

- Margin trial: 8 epochs, LR 8e-5, margin weight 0.15, original safe GO sampling, GO weight 0.5.
- Matched control: same setup without the margin loss.
- Additional-GO trial: 12 epochs, LR 3e-5, margin weight 0.1, GO weight 1, second seed; includes difficult training-block GO candidates previously removed by the frozen-score filter. Those labels remain assumed, not independently reviewed.
- Weight averages: 25% and 50% margin-trial parameters mixed with the original head. They add no inference computation.

Six STOP clips and adjacent GO buffers remained excluded from gradients. GO training/evaluation index overlap was checked to be zero. These are repeatedly reviewed development clips and time blocks from shared recordings, **not fresh held-out complete recordings**. No claim of new-recording generalization follows from this audit.

## Matched cached results at threshold 0.5

| Model | STOP correct / 550 | GO correct / 1,036 | Val09 mean STOP |
|---|---:|---:|---:|
| Existing checkpoint | 511 | 1,029 | 79.9% |
| Margin fine-tuning | 512 | 1,026 | 85.3% |
| Matched control | 512 | 1,024 | 84.6% |
| Additional-GO trial | 512 | 1,027 | see structured report |
| 25% parameter blend | 511 | 1,029 | 81.8% |
| 50% parameter blend | 511 | 1,027 | 83.4% |

Selected epochs are development-selected. Stronger confidence generally traded additional false STOPs for one recovered STOP frame. The conservative 25% blend preserved the original frame counts and modestly increased confidence; it was selected for further review, not promoted.

## Fixed lighting stress check

The existing model and 25% blend were evaluated on clean, darker-gamma and brighter-gamma frames. Val09 and curb07 supply 60 STOP frames per condition; 60 sampled unused GO frames supply the GO checks. Both models had identical correctness in every tested condition: STOP 59/60 clean, 57/60 darker and 59/60 brighter; GO 60/60 in each condition. These correlated frames are not independent trials, and this is a limited photometric test rather than broad deployment robustness.

## Continuous video and actual controller

Four new 10 FPS review videos use continuous full-source footage, approach context, actual Perception evidence, timestamp-based Controller updates, and no fabricated operator or measured-motion feedback. Main bars show the candidate's controller result; both models' raw scores, commands and concept histories appear below.

| Scene | Existing controller STOP onset | Blend onset | Annotated interval |
|---|---:|---:|---:|
| Curb09 | 1325.4 s | 1325.4 s | 1325–1329 s |
| White line | 121.3 s | 121.3 s | 122–127 s |
| Traffic signal | 139.6 s | 139.6 s | 141–181 s |
| Curb07 | 550.6 s | 550.4 s | 553–555 s |

These offsets are relative to recorded STOP intervals, not newly reviewed ideal stopping positions. They must not be treated as authoritative early/late errors. Continuous source frames can differ slightly from separately encoded short clips: curb09 has 39/40 raw STOP frames in this review, compared with 40/40 in the clip-based check.

Two material findings:

1. At the signal, raw STOP agrees with 365/400 saved STOP labels, while the existing controller holds STOP for 385/400. It ignores short green spikes, waits for red then sustained green, and outputs GO at 179.5 s. The saved interval still says STOP until 181 s. Contact-frame review shows green around the release and movement later; this may be motion/reaction delay rather than a semantic error. Do not force the colour model to call green red to improve this label agreement. No labels were silently rewritten or excluded from reported counts.
2. In the white-line scene the controller outputs STOP for all 50 annotated frames but remains `READY`, then returns to GO at 127.8 s. The positional line event did not enter an operator-wait latch. Thus 100% interval agreement still does **not** establish the intended resume protocol. This remains unresolved; confidence training does not repair missing position-event evidence.

Curb09's first STOP is 0.4 s after the annotated onset. The conservative blend does not improve that timing. Curb waits remain latched after stopping because this video-only audit provides no real operator or measured-motion acknowledgment; later latched context must not be scored as a false STOP from assumed GO labels.

## Artifacts and next decision

Videos are in the existing `passing_robot_prototype/day2_val_videos` folder:

- `action_review_curb09.mp4`
- `action_review_white_line.mp4`
- `action_review_signal.mp4`
- `action_review_curb07.mp4`

All contain YOLO boxes, all six displayed concepts, percentages, raw-versus-controller outputs and time heatmaps. STOP windows are tagged as excluded development clips; adjacent context is explicitly tagged as a mixed split. Each video was fully decoded after rendering. Predictions are in `action_review_predictions.csv`.

[Structured results and complete training histories](ACTION_REFINEMENT.json) bind the review to the unchanged deployed checksums. Candidate checkpoints remain under `passing_robot_prototype/robust_day2/action_*.pt`.

The next justified work is transition/position-event supervision and a separate-recording audit. More confident curb scores alone did not solve the observed behavior. No detector, rule or deployment replacement was made, and nothing was pushed publicly in this experiment.
