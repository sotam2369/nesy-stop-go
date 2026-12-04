# Current experiment model

Version 0.1.4 replaces only the learned spatial curb head with a blur-trained continuation. Encoder, detector, other concepts and action rules are unchanged. Native clean evaluation had no newly incorrect frames and one recovered STOP. Blur failures remain; see [training, tests and limits](BLUR_ROBUSTNESS.md). Probability-only output is now the CLI default; temporal commands require `--controller-mode`.

The subsequent [YOLO-input ablation](CURB_YOLO_ABLATION.md) did not justify replacing the spatial-only default. Optional study heads are included under `experiments/curb_yolo/checkpoints/`.

Current version 0.1.3 uses [spatial curb learning](SPATIAL_CURB.md): a frozen Depth Anything V2 Small encoder plus a learned spatial head supplies `at_curb`. It replaces the older fused curb prediction. Six Day 2 STOP clips remain excluded; 541 separated GO examples were added. The exported model was validated directly, without an all-data refit. The notes below describe earlier components and development history; the spatial report defines the current Day 2 split and runtime cost.

December 1 update: curb encoder adapted with ground-shadow augmentation and final all-data fitting. See [Day 2 results, training procedure and limitations](DAY2_ROBUSTNESS.md), which supersedes the earlier split description for the November 28/29 data. Signal/relevance/depth parameters are unchanged from a855d73. Person/vehicle/object path scores are diagnostic only and excluded from STOP/GO and latching.

This is the November 2026 single-c2-camera checkpoint exported from the working experiment. Input is one BGR camera frame. Full, near and ground crops are from that same frame. Approximate camera shape in the experiments was 1440×930; changing lens, pose, field of view or domain can change concept calibration and depth scale.

The object detector supplies 20 classes. ImageNet ResNet18 features, image-box geometry and transfer curb features feed the concept heads. A 44,196-parameter depth student was pretrained using automatically scale-aligned Depth Anything targets; the teacher is absent during runtime. Object-distance estimates are camera/domain dependent and saturated at the training target range. They are not calibrated closest-point sensor distances.

The NeSy heads were trained primarily through final STOP/GO supervision, with automatic signal-color anchors and sparse curb refinement. Signals are mutually exclusive by architecture. Person/vehicle/static path scores use explicit depth/confidence/geometry computations with shared monotonic calibration. There is no speed input to the neural model and no direct RGB-to-action head. Optional measured motion feedback only acknowledges physical curb resumption in the controller.

Recording splits: S03/S04 supplied the main training data; S05 informed validation/model selection; S06 became curb-development data after feedback and is no longer an independent test. S07 was excluded from NeSy and depth-student training, but has been visually reviewed repeatedly, so it is not an untouched blind test. It lacks reliable semantic action truth. Most action labels come from observed motion and can include external-control effects.

Known curb and signal errors remain, and separate validation contains few true STOP events. High aggregate frame accuracy should not be read as high stop-event recall or calibrated concepts. The controller included here explicitly implements the operator, pause and crossing protocol; it must be evaluated separately from the earlier perception-review action traces.

This program emits experimental decisions and diagnostics. It does not claim validated live robot safety or a proven deployment-device frame rate. Live RTX 5070 8 GB throughput has not been measured. Raw recordings and old training caches are not included in the source package.
