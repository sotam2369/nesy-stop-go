# Full VIDVIP continuation recipes

These experiments produced candidates, not replacement production weights. Read ../../docs/VIDVIP_RETRAIN.md first.

Use the project's GPU environment with torch, ultralytics, OpenCV and numpy. The prepared VIDVIP YOLO dataset must include train.cache and val.cache (24,268/3,099 valid images). Set VIDVIP_ROOT to the dataset directory, VIDVIP_RETRAIN_OUTPUT to a writable experiment directory, and NESY_WORKSPACE to the workspace parent. Preserve the original detector from commit b738d7d as the initialization.

Run train.py --profile standard --epochs 20 --batch 64 --initial ORIGINAL_DETECTOR.pt. For the lighting trial use --profile robust with the original detector. For crop-aware continuation use --profile tiles --epochs 8 --lr 0.00015 --initial STANDARD_EPOCH15.pt. Each profile uses all 39 labels. GPU selection can be controlled with CUDA_VISIBLE_DEVICES.

Run evaluate.py --weights CANDIDATE.pt --name NAME for matched full validation operating points. Paths and argument details are exposed by --help. Runtime robot-camera review is a separate required gate; dataset AP alone was insufficient in this experiment.
