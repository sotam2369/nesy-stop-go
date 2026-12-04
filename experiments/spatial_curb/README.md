# Spatial curb training

See [the model report](../../docs/SPATIAL_CURB.md). `train_spatial.py` is the actual cached training loop, with the spatial-head architecture included. It optimizes the learned curb concept through final action rules. The selected deployment is the held-out model; do not refit on its validation clips and continue calling them held out.

Set `NESY_DATA_ROOT` to the local `passing_robot_prototype` directory. This experiment requires private caches, not distributed recordings: the preceding `combined_cache.pt`, `layer3_combined.npy`, `layer3_eval.npy`, `eval_features.pt`, `source_manifest.json`, `combined_seed2.pt`; and `dino_train.npy`, `dino_eval.npy` under `robust_day2/`. DINO training maps are `[5815,3,2,384,14,20]` float16; evaluation maps are `[2337,2,384,14,20]`, aligned exactly with those earlier manifests. `intervals.py` reconstructs all 16 STOP intervals from the audited source manifest and fails if they are missing.

```bash
python experiments/spatial_curb/train_spatial.py \
  --name dino_balanced --dino --standalone --safe-go --go-weight .5 \
  --epochs 10 --schedule-epochs 50 --minimum-go .985
```

Defaults specify seed 20261203 and LR 4e-4. Evaluation includes six excluded STOP clips and disjoint GO samples. Exact indices are saved in the checkpoint. GO examples and their adjacent time buffers are excluded from GO evaluation; changing this partition changes the reported denominators.

`build_dino.py` documents the feature extraction. It additionally needs the original camera files, the existing workspace `train_augmented_concepts.py`, the official Depth Anything V2 checkout at the workspace root, and `metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vits.pth`. It extracts frozen last-layer patches, without using evaluation labels to update weights. The private source manifest contains local paths that need remapping on another machine. No data or checkpoint download happens automatically.

`export_spatial.py dino_balanced` traces the frozen encoder and learned head to local portable TorchScript files and writes a checksum manifest under `robust_day2/spatial_weights`. It requires that source checkout only for conversion. The exported inference bundle is already included in `weights/` and has no external training-source dependency. Re-exported models require a new native-video audit before deployment; the published report is bound to exact weight checksums.

Exploratory flags for residual, no-new-GO and teacher-distillation controls are retained for provenance. The selected recipe uses direct curb learning and the pretrained encoder at runtime; distillation did not retain the desired improvement.

## Action-confidence refinement

See [the December 2 audit](../../docs/ACTION_REFINEMENT.md). `train_spatial.py` now supports `--action-margin-weight` (default zero). Initialize with `--student-init dino_balanced` for a matched warm-start trial. The tested margin recipe adds `--epochs 8 --schedule-epochs 30 --lr .00008 --action-margin-weight .15` to the existing standalone DINO/safe-GO options. A matched control uses margin weight zero. The new loss ignores soft transition labels; it does not simply harden every output.

`review_action_refinement.py --candidate action_blend_0.25` renders four continuous native-camera videos in the existing Day 2 review directory using actual controller evidence. `stress_action_refinement.py` compares that candidate with the deployed model under fixed gamma changes. Both require the local caches and candidate checkpoints; neither updates deployed weights. Parameter averages tested in this audit use `(1-fraction)*original + fraction*margin_trial` for every head parameter, with fractions 0.25 and 0.5.

## Blur robustness

See [the December 4 report](../../docs/BLUR_ROBUSTNESS.md). `build_blur_cache.py --split train` and `--split eval` extract the frozen runtime encoder's maps for independent, label-preserving blur. The selected 5,886-item partition is taken verbatim from `robust_day2/dino_balanced.pt`; original manifests, feature caches and source files remain private workspace dependencies.

Run `train_blur.py --name prepare --prepare-only` once before parallel trials. Then run `train_blur.py --name blur_kd2 --blur-kd 2 --clean-kd 1 --epochs 18`, and the 6/2 control as documented in the model report. Each trial writes both its best blur score and its best checkpoint preserving all clean group counts. Selection is development validation, not a blind test.

Use `export_blur_head.py --checkpoint CHECKPOINT --base-weights ORIGINAL_BUNDLE --output-dir CANDIDATE_BUNDLE` to export into a separate directory. `evaluate_blur_native.py --weights CANDIDATE_BUNDLE --name NAME` audits native clean frames. The full-pipeline and isolated intervention scripts use the fixed frame selection under `docs/BLUR_TEST_SELECTION.json`; they must not select new peak frames from the updated model. Local `baseline_bundle` and `candidate_bundle` live under the blur experiment directory. Newly serialized weight files require verification and native audit, since serialization checksums can differ even with equivalent parameters.
