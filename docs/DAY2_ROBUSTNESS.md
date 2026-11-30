# Day 2 robustness update — December 1, 2026

The selected recipe improves unseen-clip curb recognition through cast-shadow augmentation and limited visual-encoder adaptation. The deployed model also reduces false STOPs on two full Day 2 recordings. Neither result establishes generalization to an untouched recording.

## What changed

Training uses 5,815 source items: 3,409 November 28 Isobe items, 1,555 older S03–S06 items, and 851 samples from 16 November 29 STOP clips. No Day 2 GO frames were used for gradient training. Existing motion-derived labels and sparse white-line/crossing concept labels were retained; no new human labels were requested.

Each item supplies clean, geometric/photometric and cast-shadow views. The shadow augmentation places soft, partially darkened polygons over the ground, making the same curb appear under varied illumination. It does not move objects or introduce a new STOP label. High-resolution inputs, contrastive loss, and discarding older weakly supervised data did not improve the overall tradeoff and were rejected.

Only curb-encoder layer4 convolution weights and its projection/prior/approach heads are adapted in the selected final stage. Batch-normalization statistics and affine parameters, the generic appearance encoder, and NeSy fusion heads remain frozen during that stage. Training uses final STOP/GO loss through the fuzzy rules, existing sparse white-line/crossing losses, clean/augmented consistency, and regularization toward the starting encoder. Settings: seed 20261202; five epochs of a 30-epoch cosine schedule; encoder LR 1e-5, head LR 1e-4; EMA 0.99; normalized encoder anchoring 0.5; category count exponent 0.75; new-data weight 3 and other STOP-category weight 2.

After fitting all items, curb/white-line/crossing parameters are averaged 50:50 with a855d73. Other concept parameters—including signal color, relevance, depth context and the depth student—are retained exactly from a855d73. This is one checkpoint, with no additional runtime model or preprocessing cost.

## Held-out clip recipe validation

All samples and augmentations from six complete clips were excluded during recipe training. The 550 native frames below were re-inferred using full signal-tile detection; each has a STOP target. The clips were repeatedly used for model selection, so this is development validation, not a blind test. Nearby scenes in the same recordings can remain in training.

| Clip | Previous reported best | Selected recipe | Correct / frames |
|---|---:|---:|---:|
| 02, 05:34–05:36 | 100% | 100% | 20/20 |
| 09, 22:05–22:09 | 50% | **75%** | 30/40 |
| 104953-01, white line | 96% | 94% | 47/50 |
| 104953-02, traffic light | 91% | 91% | 364/400 |
| 104953-05 | 100% | 90% | 18/20 |
| 104953-07 | 85% | 85% | 17/20 |

The previous-best column is the supplied earlier result, not a paired seed-controlled experiment. Two recreated head-only baselines scored 25–30% on clip 09; the two combined-augmentation runs scored 72.5–75%. Clip 07 remains at 85%. Misses near the beginning of 09 and the end of 07 remain; frame labels near a passing curb also need semantic review. The aggregate is 496/550, but the long traffic-light clip dominates that total. Event-level stopping performance and probability calibration were not measured.

Six replacement review videos in the local `passing_robot_prototype/day2_val_videos/` directory show this **held-out recipe model**, with large camera views, detections, concept percentages and a time heatmap. They intentionally do not show the final model fitted on those clips.

A fixed post-selection lighting check on clip 09 improved darkened-image STOP recall from 22.5% to 67.5%, and brightened-image recall from 35% to 70%, against the recreated seed-1 baseline. However, a stronger synthetic ground shadow still yields only **10%** recall (baseline 0%). That condition remains a major weakness; the selected model is not shadow invariant. These are synthetic perturbations of the same development clips, not new scenes. Full results are in the JSON report.

## Final deployed checkpoint: native full-video audit

The recipe was then refitted for five fixed epochs on all 5,815 items, including the six clips. This final model's STOP results are training fit, not held-out performance. Audit inference used the original full-resolution videos, verified checksums and signal tiles, at 1 Hz. GO targets are assumed outside annotated STOP intervals and their five-second preceding/three-second following margins; they are not independent manual semantic labels. These GO frames were used for development evaluation, never gradient training.

| Recording | Old GO | New GO | Old STOP | New STOP |
|---|---:|---:|---:|---:|
| 102202 | 1321/1332 (99.17%) | **1326/1332 (99.55%)** | 130/130 | 130/130 |
| 104953 | 448/455 (98.46%) | **450/455 (98.90%)** | 123/126 | 123/126 |

This removes seven false STOP frames across 1,787 assumed-GO audit samples while preserving the previous STOP counts. Exact audited weight hashes and frame counts are in [the machine-readable report](DAY2_ROBUSTNESS.json).

## Logic and scope

The stateless scoring rules are unchanged:

```
signal_stop = signal_red × signal_relevant × at_curb
curb_stop = at_curb × (1 − signal_green × signal_relevant)
white_line_stop = white_line_visible × looking_at_crossing
STOP = 1 − (1 − signal_stop)(1 − curb_stop)(1 − white_line_stop)
GO = (1 − signal_stop)(1 − curb_stop)(1 − white_line_stop)
```

The architecture still has no direct image-to-action head. Path-obstacle concepts remain excluded from action scoring and latching. Controller pause, operator-resume and red/green sequencing are unchanged and require their own validation; the numbers here concern stateless probabilities at threshold 0.5, not the complete temporal controller. Preserving a concept branch prevents this update from changing it; it does not prove that its existing semantics are correct.

A genuinely untouched recording, semantic labels around stop transitions, and additional curb/exit examples are still needed. The small selection set and remaining shadow errors preclude claiming that every curb is solved. Training code and cache requirements are documented under [experiments](../experiments/day2_robustness/README.md).
