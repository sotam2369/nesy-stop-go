# Experiment weights

This export contains:

- `concepts.pt`: latest NeSy checkpoint, including pretrained depth student and obstacle calibration.
- `curb.pt`: feature encoder and curb prior used by the checkpoint.
- `detector.pt`: trained YOLO pedestrian-signal/object detector.
- `resnet18.pt`: pretrained appearance encoder used to prepare model inputs.
- `manifest.json`: byte lengths, SHA-256 checksums, camera/domain note and original concept-checkpoint hash.

The runtime verifies checksums before loading. No download from an undocumented experiment path is performed. The converted concept/curb files contain tensor state dictionaries and load with `weights_only=True`. YOLO uses its own checkpoint loader; only load the trusted exported detector file.

The full bundle is approximately 100 MB. Keep these exported files with the program when sharing privately. A source-only copy without them cannot reproduce the predictions.

Version 0.1.3 also includes `curb_encoder.pt` (frozen pretrained spatial encoder) and `curb_spatial.pt` (learned curb concept head), both portable TorchScript modules covered by the manifest. Neither requires the original training package at inference. The full bundle is now approximately 190 MB; the earlier 100 MB estimate describes the preceding export. See `docs/SPATIAL_CURB.md`.

Version 0.1.4 replaces only `curb_spatial.pt` with the label-independent blur/consistency-trained head. It adds no inference models, passes or parameters. Checksums are updated in the manifest; encoder and all other weights remain unchanged. See `docs/BLUR_ROBUSTNESS.md`.
