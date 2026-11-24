# NeSy STOP/GO

A single-camera video stream becomes detected objects, learned concepts, explicit temporal rules, and a `STOP`, `GO`, or `UNCERTAIN` output. No speed, odometry, recording ID, or future frame is an inference input.

The portable perception model is the current experimental checkpoint, including its compact pretrained depth student. Depth Anything is not required at runtime. Full-frame and ground-crop features come from **one camera**, not two camera angles.

![Annotated runtime sample](assets/demo.jpg)

[Download the short S07 runtime demo](assets/demo.mp4). It shows the non-signal operator wait; a recorded video does not supply the external resume event. This is an excluded-from-training recording, not an accuracy result.

## Install and run

Python 3.11 is the tested version. Install in a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
nesy-stop-go --source input.mp4 --weights weights --jsonl output/decisions.jsonl --annotated-output output/review.mp4
```

The `weights/` folder must contain `concepts.pt`, `curb.pt`, `detector.pt`, `resnet18.pt`, and their checksum manifest. These are the exported experiment weights, not placeholders. No training recordings are required. See [weights/README.md](weights/README.md).

Webcam and network stream:

```bash
nesy-stop-go --source 0 --weights weights --show
nesy-stop-go --source rtsp://camera.local/stream --weights weights --jsonl output/live.jsonl
```

Live capture keeps only the latest frame. It does not accumulate an inference queue. If frames are absent or too old, the output becomes `UNCERTAIN`; stop/wait memory is preserved. A stream error exits with status 2 and an `UNCERTAIN` event. File EOF also emits `UNCERTAIN` with `reason: end_of_stream`.

One JSON object is written to stdout for each processed frame; diagnostic logs go to stderr. `--jsonl` saves the same objects. The optional video shows detections, estimated distance, all eight concepts, the action, phase, and operator wait. `--show` enables `r` for operator resume and `q` to exit.

## Decisions and rules

[docs/RULES.md](docs/RULES.md) specifies the controller. Important behavior:

- At the entry curb or confirmed white-line stop position, STOP for at least 3 seconds. A non-signal pause requires an operator resume event.
- At a relevant signal-controlled entry, arriving on green means wait for red, then the next confirmed green. Arriving on red means wait for the next confirmed green. Green can release the curb/line pause after its minimum duration and after obstacles clear.
- A pedestrian-only obstruction clears automatically. It does not create an operator latch. Vehicle and static-object stops require resume by default.
- A remote red signal alone does not arm a crossing wait. A signal wait starts only at a curb/line position with relevant signal evidence.
- White-line triggers are suppressed while crosswalk evidence is active, to avoid line-induced stops in the crossing.
- STOP confirmation is 0.3 seconds; GO confirmation is 1 second. All confirmation and dwell periods use timestamps, not frame counts. UNCERTAIN adds no action evidence and cannot authorize resume.

These deployment-facing pause/latch rules are **more complete than the recent review-video controller**. Neural concept weights are unchanged. The model/rules tests separately check concept parity and policy scenarios; these videos' historical action metrics are not deployment-controller accuracy numbers.

## Operator resume and timestamps

In headless mode, start with:

```bash
nesy-stop-go --source 0 --weights weights --operator-resume-file /tmp/nesy-resume
```

Touch `/tmp/nesy-resume` after a non-signal stop to send one resume event. A file existing before startup does not count. A resume request cannot skip the minimum pause, clear an obstacle, or override a red-light wait. The Python API also exposes `Controller.operator_resume()`.

A live camera uses a monotonic capture clock. A file uses its media timestamps, independently of how quickly it is processed. For exact experimental camera-header timing, pass `--timestamps-csv labels.csv`, with one `camera_time_s` or `timestamp_s` row for every input video frame. Starting a new run requires a new controller or explicit `reset()`.

The minimum pause is measured from the **confirmed STOP output**, not verified physical standstill: this program has no motion input. An actuator integration must account for braking time. The program emits decisions; it does not drive motors.

## Python integration

```python
import time
from nesy_stop_go.features import Perception
from nesy_stop_go.policy import Controller

perception = Perception('weights', device='auto')
controller = Controller()

def process_camera_frame(bgr_image):
    captured_at = time.monotonic()
    concepts, evidence, boxes = perception(bgr_image)
    return controller.update(concepts, captured_at, evidence)
```

For a live application, use `VideoSource` or your own freshness watchdog as in the CLI; the small integration example above omits capture/transport handling. Each controller belongs to one stream. Do not share its temporal state between cameras.

## Performance and validation

The reviewed camera source is approximately 10 FPS. The CLI evaluates every available file frame; a live source drops superseded frames. This does not guarantee 10 FPS on every device. The target RTX 5070 8 GB has not been benchmarked.

The default detector uses a 960-pixel full-frame pass plus four pedestrian-signal tiles, with low signal confidence thresholds. `--no-signal-tiles` is a faster option with reduced small-signal recall. It is not the reviewed detector configuration.

Run `pytest -q`. Tests cover the red→green protocol, curb/operator waits, minimum pause, person release, obstacle clearance, crossing line suppression, duplicate timestamps, stream gaps, and different update rates. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) and the generated `docs/VALIDATION.json` for measured checks and limitations.

## Reproducing this export

`scripts/export_workspace_weights.py` is the one-time export utility for the experiment owner. The installed program does not import the experimental workspace. `scripts/make_weight_bundle.py` creates a portable checkpoint archive; raw data and old generated videos are excluded.

This is an experimental research package with known perception errors, particularly curb entry/exit and small-signal detection. It is not a validated robot safety controller.


## Private GitHub publication

The intended destination is `sotam2369/nesy-stop-go`, private. After normal GitHub CLI sign-in, `scripts/publish_private.sh` checks the account and private visibility before pushing the reviewed local commit. It never force-pushes and refuses an unrelated existing origin.
