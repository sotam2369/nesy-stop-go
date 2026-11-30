# Historical 0.1.2 recipe

The current checkpoint uses [spatial curb learning](../spatial_curb/README.md). This directory retains the preceding experiment for provenance.

# Day 2 encoder adaptation

This directory records the selected December 1 adaptation, not a new inference architecture. See [results and limitations](../../docs/DAY2_ROBUSTNESS.md).

`train.py` is the actual cached training loop, with its mathematical helpers included here. It requires the private experiment caches and initialization checkpoints, which are not distributed with this repository. Set `NESY_DATA_ROOT` to the `passing_robot_prototype` data directory. No recordings or caches are downloaded automatically. Use the project's pinned dependencies and a CUDA GPU.

Required artifacts under `$NESY_DATA_ROOT/robust_day2`:

- `combined_cache.pt`: 5,815 dictionaries, each with `o`, `a`, `s` tuples of visual features, curb features, prior and depth summary; scalar labels/context, `cat` and concept-label masks. Views are clean, geometric/photometric and cast-shadow. These are generated from the same source item, not successive temporal frames.
- `layer3_combined.npy`: aligned float16 activations `[5815,3,2,256,14,20]` (item, augmentation, full/ground, channels, height, width).
- `eval_features.pt`, `layer3_eval.npy`: 2,337 aligned development samples, six STOP clips plus two source-video GO audits.
- `baseline_seed2.pt`: seeded head-only initialization (`model`, `curb` state dictionaries), trained with all six validation clips excluded.
- `anchor_a855/{concepts.pt,curb.pt,manifest.json}`: previous deployed weights for final stabilization.

The original cache builder scripts and raw data remain in the local experiment workspace. They are not part of a self-contained public training dataset release. Cache labels were checked against a reconstructed 5,815-item source manifest with zero label disagreements. That audit checks consistency, not the semantic correctness of every motion-derived label.

Validate the selected recipe (six complete STOP clips excluded):

```bash
python experiments/day2_robustness/train.py --name combined_seed2 \
  --init baseline_seed2 --seed 20261202 \
  --cache-name combined_cache.pt --train-map layer3_combined.npy \
  --epochs 5 --schedule-epochs 30 --encoder-lr 1e-5 --head-lr 1e-4 \
  --l2sp .5 --new-weight 3 --stop-weight 2 --ema .99 --freeze-fusion
```

Use `--full --name full_combined` for the fixed-five-epoch all-data refit. The full fit saves the prescribed final epoch, rather than choosing an epoch on the now-consumed validation clips.

`workspace_export.py --reuse-completed` exports the refit with 50% compatible-parameter stabilization against a855d73, then verifies the runtime bundle. It defaults to export only. `--deploy` additionally requires the local `final_native_audit.json` to match every exact `.pt` checksum and pass GO/STOP gates. Retraining changes weights and requires a fresh native-video audit before deployment; an old audit cannot authorize a different checkpoint. The deployed bundle is already included under `weights/`.
