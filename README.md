# NeSy STOP/GO

A single-camera video stream becomes detected objects, learned concepts and STOP/GO probabilities by default. Add `--controller-mode` for temporal `STOP`, `GO`, or `UNCERTAIN` commands and pause/resume states. No speed, odometry, recording ID, or future frame enters the neural model. Optional measured motion feedback is used only to acknowledge curb resumption in the controller.

The portable perception model is the current experimental checkpoint, including its compact pretrained depth student. A converted Depth Anything V2 Small encoder supplies spatial curb features; its depth decoder and original source package are not required at runtime. Full-frame and ground-crop features come from **one camera**, not two camera angles.

![Annotated runtime sample](assets/demo.jpg)

[Download the S06 curb-resume runtime demo](assets/demo.mp4). It shows automatic non-traffic curb-latch release using past-only GLIM motion feedback. S06 is development data, not a held-out test. The video is annotated output, not a raw input sample.

## Install and run

Python 3.11 is the tested version. Install in a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
nesy-stop-go --source input.mp4 --weights weights --jsonl output/decisions.jsonl --annotated-output output/review.mp4
```

To also enable **Task E (passing-robot 3-digit plate recognition)** after a signalized crosswalk release (`WAIT_GREEN → READY`), pass `--controller-mode --plate-weights weights` (and optionally `--no-tts` to disable spoken announcements):

```bash
nesy-stop-go --source 0 --weights weights --controller-mode --plate-weights weights --show
```

**Probabilities-only mode is the default** (outputs `stop`/`go` probabilities and `reason` without issuing `STOP`/`GO` commands or using resume/latches):

```bash
nesy-stop-go --source input.mp4 --weights weights --jsonl output/probs.jsonl
```

The existing `--probabilities-only` flag remains supported. Use `--controller-mode` to explicitly enable commands, confirmation delays, latches and operator resume. The two mode flags cannot be combined.

To export a folder of completed uploads with the repo visualizer and concept-history heatmaps:

```bash
python scripts/export_probability_videos.py --input-dir /path/to/uploads --output-dir output --weights weights
```

This batch utility requires `ffmpeg` on PATH (or `--ffmpeg /path/to/ffmpeg`). It verifies every output by decoding it fully, saves per-frame JSON alongside the video, and creates a review page. Original uploads remain unchanged.

On macOS, run `bash scripts/setup_macos.sh` to create `.venv` and install the
package. It uses Python 3.11 if present, or installs it with Homebrew. Then
start the default camera with:

```bash
.venv/bin/nesy-stop-go --source 0 --weights weights --show
```

On Apple Silicon, `--device auto` uses the MPS GPU when PyTorch reports it as
available; otherwise it falls back to CPU. The first live run may prompt macOS
to grant camera access to the terminal app.

The `weights/` folder must contain `concepts.pt`, `curb.pt`, `detector.pt`, `resnet18.pt`, and their checksum manifest. These are the exported experiment weights, not placeholders. No training recordings are required. See [weights/README.md](weights/README.md).

Webcam and network stream:

```bash
nesy-stop-go --source 0 --weights weights --show
nesy-stop-go --source rtsp://camera.local/stream --weights weights --jsonl output/live.jsonl
```

Live capture keeps only the latest frame and does not accumulate an inference queue. In the default probability mode, missing/stale frames, file EOF and input errors emit null `stop`/`go` values with a reason; they do not emit an action or use a latch. In `--controller-mode`, those events emit `UNCERTAIN` and preserve pending stop/wait memory. Input errors exit with status 2.

One JSON object is written to stdout for each processed frame; diagnostic logs go to stderr. `--jsonl` saves the same objects. The default annotated video shows detections, estimated distance, six displayed concept percentages and a STOP/GO probability bar. Controller mode additionally shows the action, phase and operator wait. `--show` enables `q` to exit and `f` for full screen; Space/r and the resume button apply only in controller mode.

## Decisions and rules

[docs/RULES.md](docs/RULES.md) specifies the optional `--controller-mode` controller. Important behavior:

- At the entry curb or confirmed white-line stop position, STOP for at least 3 seconds. A non-signal pause requires an operator resume event.
- At a relevant signal-controlled entry, arriving on green means wait for red, then the next confirmed green. Arriving on red means wait for the next confirmed green. Green can release the curb/line pause after its minimum duration and after obstacles clear.
- At a non-signal curb, measured standstill followed by measured movement clears the operator latch automatically; see motion feedback below.
- A pedestrian-only obstruction clears automatically. It does not create an operator latch. Vehicle and static-object stops require resume by default.
- A remote red signal alone does not arm a crossing wait. A signal wait starts only at a curb/line position with relevant signal evidence.
- White-line triggers are suppressed while crosswalk evidence is active, to avoid line-induced stops in the crossing.
- STOP confirmation is 0.3 seconds; GO confirmation is 1 second. All confirmation and dwell periods use timestamps, not frame counts. UNCERTAIN adds no action evidence and cannot authorize resume.

These deployment-facing pause/latch rules are **more complete than the recent review-video controller**. Neural concept weights are unchanged. The model/rules tests separately check concept parity and policy scenarios; these videos' historical action metrics are not deployment-controller accuracy numbers.

## Operator resume and timestamps

In headless mode, start with:

```bash
nesy-stop-go --source 0 --weights weights --controller-mode --operator-resume-file /tmp/nesy-resume
```

Touch `/tmp/nesy-resume` after a non-signal stop to send one resume event. A file existing before startup does not count. An explicit resume request cannot skip the minimum pause, clear an obstacle, or override a red-light wait. The Python API also exposes `Controller.operator_resume()`.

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


## Automatic curb resume from measured movement

After a confirmed non-signal **curb** stop, measured standstill for 0.3 s followed by measured movement for 0.3 s clears the curb operator latch. Approach movement is ignored. The robot has already resumed physically in this case, so the stale curb latch is removed even if the commanded three-second dwell is unfinished. GO still requires its normal confirmation; obstacle STOP remains active. Traffic-light, white-line-only (without a confirmed curb), vehicle and static-object waits are not released by this motion acknowledgment.

Motion feedback is optional and **never enters the neural model**. Video pixels alone do not reliably establish physical robot motion, so this uses measured robot/odometry feedback rather than a GO prediction, a commanded velocity or unvalidated optical flow. Without motion feedback the explicit operator-resume behavior remains available.

For a recorded video, supply the measured motion CSV and a matching camera clock:

```bash
nesy-stop-go --source clip.mp4 --weights weights --controller-mode --timestamps-csv clip_labels.csv --motion-csv measured_motion.csv
```

CSV columns are `camera_time_s` (or `timestamp_s`) and `robot_moving` (`true`/`false`), or measured `linear_mps`. Speeds ≤0.03 m/s count as stationary, ≥0.10 m/s as moving; the intermediate band is unknown. Samples are causal and must be at most 0.5 s old. Use reliable measured motion, not weak/unreliable S07 motion labels.

For a live stream, an external motion subscriber can atomically update a JSON file:

```bash
nesy-stop-go --source 0 --weights weights --controller-mode --motion-feedback-file /tmp/robot-motion.json
```

File format: `{"timestamp_s": 12345.6, "robot_moving": true}`. The timestamp must use the same local monotonic clock as capture, ideally obtained from `time.monotonic()` on receipt of a fresh measured-motion sample. Write via a temporary file and atomic rename. Stale, future, malformed or unknown feedback cannot clear a latch. In the Python API, pass these as `robot_moving` and `motion_timestamp_s` in the evidence dictionary.

Latest checkpoint: [blur-robust curb training and validation](docs/BLUR_ROBUSTNESS.md), building on the [spatial curb model](docs/SPATIAL_CURB.md).

[VIDVIP detector retraining audit](docs/VIDVIP_RETRAIN.md): improved dataset metrics, but the candidate was rejected for robot-camera person-detection regression.

[Controlled comparison of YOLO inputs to the curb concept](docs/CURB_YOLO_ABLATION.md); the deployed model remains unchanged.

[STOP/GO confidence refinement and continuous-controller audit](docs/ACTION_REFINEMENT.md): small confidence gains, no demonstrated robustness gain; deployed weights unchanged.
