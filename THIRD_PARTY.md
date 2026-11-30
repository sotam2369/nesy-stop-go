# Third-party components

- Ultralytics YOLO: https://github.com/ultralytics/ultralytics (AGPL-3.0, or a separately obtained commercial license). The supplied trained detector uses this implementation.
- PyTorch: https://github.com/pytorch/pytorch (BSD-style license).
- Torchvision / ResNet: https://github.com/pytorch/vision (BSD-3-Clause). The appearance checkpoint is the torchvision ResNet18 ImageNet weight file identified in the checksum manifest.
- OpenCV: https://github.com/opencv/opencv (Apache-2.0 in current OpenCV 4.x).
- NumPy: https://github.com/numpy/numpy (BSD-3-Clause).

Original application code is shared privately by the repository owner; no public open-source license has been assigned. This statement does not relicense third-party software or pretrained weights. Preserve their notices and license terms when redistributing.

- Depth Anything V2 Small / DINOv2: https://github.com/DepthAnything/Depth-Anything-V2 and https://github.com/facebookresearch/dinov2 (Apache-2.0). `curb_encoder.pt` is a TorchScript conversion of the encoder portion of the existing outdoor metric ViT-S checkpoint. No depth decoder is included. Preserve [the bundled notice and license](weights/DEPTH_ENCODER_LICENSE.md).
