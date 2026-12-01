# YOLO inputs for the spatial curb concept

Eight controlled training runs compare `none`, `all`, `cues`, `cues_low` using seeds 20261203 and 20261204. The default deployed model is unchanged. See [results and limitations](../../docs/CURB_YOLO_ABLATION.md).

`checkpoints/` contains the eight optional trained heads with their configuration, selected epoch and exact split indices. They load with `torch.load(..., weights_only=True)`. They reuse the published frozen encoder and other perception weights; there are no duplicated encoder files or raw recordings here.

A portable comparison can run on an image without private training caches:

```python
import sys
sys.path[:0] = ["src", "experiments/curb_yolo"]
import cv2
from comparison import Comparison
model = Comparison(seed=1)  # CUDA; diagnostic comparison of five heads
scores, detections, boxes = model(cv2.imread("frame.jpg"))
for name, result in scores.items():
    print(name, result["concepts"]["at_curb"], result["stop"], result["go"])
```

`published` is the existing default; `none` is the matched image-only retraining control. Other concepts are fixed across these heads. All outputs are stateless fuzzy probabilities, not temporal controller commands. The default production CLI does not activate these optional heads.

To reproduce training, set `NESY_DATA_ROOT` to the private `passing_robot_prototype` directory and use the cache requirements from `experiments/spatial_curb/README.md`. Add `yolo_boxes_train.npy` (`5815,3,100,9`) and `yolo_boxes_eval.npy` (`2337,100,9`), float32. `build_yolo_boxes.py train` and `... eval` document their extraction, requiring the original images and the workspace augmentation helper. It resumes completed rows and regenerates deterministic augmentations to keep alignment. Full-view detections use size 960, NMS IoU 0.7, candidate score floor 0.02, and five boxes per class. Each token is class ID plus confidence, normalized center/size/area/bottom/centrality. Padded tokens have class -1 and confidence zero.

```bash
python experiments/curb_yolo/train_curb_yolo.py \
  --name yolo_fusion_all_s1 --box-mode all --dino --standalone --safe-go \
  --go-weight .5 --epochs 10 --schedule-epochs 50 --minimum-go .985
```

Repeat with `--box-mode none`, `cues`, `cues_low`; use `--seed 20261204` for the second seed. The matched image-only condition uses the same parameter capacity and stochastic schedule with detection inputs masked. Training does not update YOLO or the image encoders, introduce manual labels, add speed, or consume the six held-out STOP clips. The added GO set and buffers remain identical to the published model's split.
