# Action-only refinement, 2026-12-06

The pre-rain snapshot is commit `28ef94b`; this revision contains the rainy GO refinement. Both snapshots keep the same six-concept network and fixed logic. Signal GO requires `signal_relevant AND signal_green`; it does not use NOT red.

The fine-tuning loss uses STOP/GO outcomes on clean and augmented views, augmentation consistency, red/green mutual exclusion, and STOP/GO exclusivity. No direct concept-target loss is used in these fine-tuning passes. The starting pretrained weights did have earlier concept supervision.

The pre-rain set contains 1,967 frames, including 140 mined GO frames, earlier C3 approach examples, and the user-reviewed T05 boundary (GO at 1.0–1.5 seconds, STOP from 2.0 seconds). The rain pass adds 266 GO-only frames from recordings 1 and 2, for 2,233 training frames. Rain recording 3 is excluded from fine-tuning and checkpoint selection. Existing genuine STOP examples are replayed during training.

Nine epochs were completed. Epoch 6 was selected with 25% parameter interpolation toward the rain-trained weights to retain all cached validation STOPs. The checkpoint checksum and byte size are in `weights/manifest.json`.

See `before_rain_report.json` and `after_rain_report.json` for results. Cached validation is development/model-selection validation, not a blind test. Rain recording 1 still has false STOPs. No real rainy STOP examples were supplied, so rainy true-STOP recall has not been established. Source recordings and rendered audit videos are not committed.
