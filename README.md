# NeSy STOP/GO

Run object detection and experimental STOP/GO decisions on live or recorded video.

## Setup

From the repo root, run `bash scripts/setup_macos.sh` on macOS. On other platforms, use Python 3.11:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
```

## Run

```sh
.venv/bin/nesy-stop-go --source 0 --weights weights --show
```

Use a camera index, video file, or RTSP URL for `--source`. Press **Space** to request Resume when prompted, **F** to toggle full screen, or **Q** to quit.

Run `.venv/bin/nesy-stop-go --help` for recording and other options. See the [decision rules](docs/RULES.md) and [model limitations](docs/MODEL_CARD.md) for details.
