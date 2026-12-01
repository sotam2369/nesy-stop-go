# VIDVIP detector continuation: 2026-12-01

The detector was retrained, but **the previous default is retained**. Better VIDVIP validation scores did not translate into reliable person detections on the robot camera.

## Training and validation

All 24,268 valid VIDVIP training images and all 39 object classes were used, with 3,099 validation images, 960-pixel inference/training, and an unfrozen 2.6-million-parameter YOLO. No robot frames were used for detector gradients. Standard continuation completed 20 epochs (selected epoch 15). Stronger lighting/shadow augmentation completed 9 (selected 4). Starting from standard epoch 15, crop-aware continuation completed another 8 (selected 7). Selection balanced curb-cue, pedestrian-signal and overall AP. No new human labels were added.

| Full validation AP50–95 | Previous | Crop-aware candidate |
|---|---:|---:|
| All 39 classes | 38.91% | 45.16% |
| Five curb-related classes | 18.83% | 24.11% |
| Pedestrian red/green | 59.44% | 61.74% |

These are object detection metrics, not STOP/GO accuracy. Validation used the same 960 input and max_det=1000 for both models. Previously inspected project test data is not an untouched test; this continuation did not use it.

## Why the candidate was rejected

Visual review of val09 revealed that a visible person disappeared from the detections. At the normal 0.15 threshold, person detections appeared in **33/40 frames with the previous detector, versus 2/40 with the candidate**. This is a presence probe on one reviewed scene, not annotated instance-level recall. Parameter averages with 10%, 25%, 50% and 75% new weights recovered 32, 30, 22 and 15 frames respectively; none matched the previous count. Those averages were not evaluated on the full validation set and are not recommended models.

The candidate preserved val09 raw STOP scores at 40/40, improved the white-line clip from 47/50 to 48/50 and the signal clip from 365/400 to 366/400. GO scores stayed 753/759 and 276/277. These small action changes hid the detection regression because person/vehicle/object path concepts are currently excluded from action decisions. Raw frame votes also do not establish temporal-controller behavior.

All NeSy weights, rules, thresholds and the default detector remain unchanged. In particular, **at_curb remains image-only**; YOLO retraining cannot directly sharpen that concept. The next useful detector training step is camera-domain data with reviewed person and pedestrian-signal boxes, mixed with VIDVIP and/or anchored to the original detector. Further VIDVIP-only training is not supported as a deployment improvement by this experiment.

## Review artifacts

The existing `passing_robot_prototype/day2_val_videos` folder contains `vidvip_retrained_val09.mp4`, `vidvip_retrained_white_line.mp4`, `vidvip_retrained_signal.mp4`, and `vidvip_retrained_approach.mp4`. They compare the previous detector against the **rejected crop-aware candidate**, with YOLO boxes, concept percentages and temporal heatmaps. They show raw scores, not robot commands. Do not interpret them as the deployed checkpoint.

Full local checkpoints, manifests, per-class metrics and predictions remain in `passing_robot_prototype/vidvip_retrain_20261201`. Robot clips were used repeatedly for development diagnosis, so they are not blind tests. Source recipes are in `experiments/vidvip_retrain`; structured results are in [VIDVIP_RETRAIN.json](VIDVIP_RETRAIN.json).

![Validation training curves](VIDVIP_TRAINING_CURVES.png)
