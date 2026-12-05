"""Task E (passing-robot recognition) wired to signalized-crosswalk completion."""
from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
import subprocess
import threading
import cv2
import numpy as np
import torch
from torch import nn
from .detector import iou


class PlateDigitReader(nn.Module):
    """Compact 3-head CNN predicting calibrated digit probabilities (3, 10)."""

    def __init__(self):
        super().__init__()
        from .network import _MPSAdaptiveAvgPool2d
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            _MPSAdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
        )
        feat = 192 * 2 * 3
        self.shared = nn.Sequential(nn.Dropout(0.2), nn.Linear(feat, 192), nn.ReLU(inplace=True))
        self.heads = nn.ModuleList([nn.Linear(192, 10) for _ in range(3)])

    def forward(self, x):
        h = self.shared(self.backbone(x))
        return torch.stack([head(h) for head in self.heads], dim=1)


@dataclass
class PlateTrack:
    track_id: int
    first_t: float
    last_t: float
    box: list
    prev_box: list = None
    first_cx: float = 0.5
    last_cx: float = 0.5
    first_d_m: float = 5.0
    min_d_m: float = 5.0
    max_d_m: float = 5.0
    last_d_m: float = 5.0
    frames: int = 1
    log_probs: np.ndarray = field(default_factory=lambda: np.zeros((3, 10), dtype=np.float64))

    def add_digit_probs(self, probs_3x10: np.ndarray, weight: float) -> None:
        clipped = np.clip(probs_3x10, 1e-5, 1.0)
        self.log_probs += weight * np.log(clipped)

    def decoded_number(self, max_robot_number: int = 105) -> tuple[str, float]:
        # Softmax per digit, then normalize over valid team numbers 001..max_robot_number
        probs = []
        for i in range(3):
            lp = self.log_probs[i] - np.max(self.log_probs[i])
            p = np.exp(lp)
            p /= p.sum()
            probs.append(p)
        best_num = "001"
        best_score = -1.0
        total_score = 0.0
        for n in range(1, max_robot_number + 1):
            s = f"{n:03d}"
            score = float(probs[0][int(s[0])] * probs[1][int(s[1])] * probs[2][int(s[2])])
            total_score += score
            if score > best_score:
                best_score = score
                best_num = s
        conf = best_score / max(total_score, 1e-12)
        return best_num, float(conf)


class PassingRobotTracker:
    """Tracks detected 2026 plates and latches once on the first confirmed pass."""

    def __init__(self, img_w: int = 960, focal_px: float = 520.0, grace_s: float = 0.5):
        self.img_w = img_w
        self.focal_px = focal_px
        self.grace_s = grace_s
        self.reported_number = None
        self.reported_event = None
        self.next_id = 1
        self.tracks: dict[int, PlateTrack] = {}

    def estimate_distance_m(self, box: list) -> float:
        w_px = max(4.0, box[2] - box[0])
        return (0.13 * self.focal_px) / w_px

    def _digit_vote_weight(self, box: list, conf: float) -> float:
        bw = max(1.0, box[2] - box[0])
        bh = max(1.0, box[3] - box[1])
        aspect = bw / bh
        touches_edge = box[0] <= 3.0 or box[2] >= self.img_w - 3.0
        partial_penalty = 0.15 if (touches_edge or not (0.75 <= aspect <= 1.75)) else 1.0
        return max(0.05, conf) * min(4.0, (bw / 40.0) ** 2) * partial_penalty

    def update(self, t: float, detections: list[dict], armed: bool = True) -> dict:
        if not armed or self.reported_number is not None:
            return {
                "reported_number": self.reported_number,
                "event": self.reported_event,
                "tracks": [],
            }

        unmatched_dets = list(range(len(detections)))
        for tid, tr in sorted(self.tracks.items()):
            best_i, best_score = None, 0.0
            tx = 0.5 * (tr.box[0] + tr.box[2])
            ty = 0.5 * (tr.box[1] + tr.box[3])
            if tr.prev_box is not None:
                px = 0.5 * (tr.prev_box[0] + tr.prev_box[2])
                py = 0.5 * (tr.prev_box[1] + tr.prev_box[3])
                pred_x, pred_y = tx + (tx - px), ty + (ty - py)
            else:
                pred_x, pred_y = tx, ty
            for idx in unmatched_dets:
                db = detections[idx]["box"]
                w_tr = max(1.0, tr.box[2] - tr.box[0])
                w_db = max(1.0, db[2] - db[0])
                if w_db < 0.55 * w_tr or w_tr < 0.55 * w_db:
                    continue
                v = iou(tr.box, db)
                dx = 0.5 * (db[0] + db[2]) - pred_x
                dy = 0.5 * (db[1] + db[3]) - pred_y
                dist_norm = math.hypot(dx / self.img_w, dy / self.img_w)
                score = v if v >= 0.20 else (max(0.0, 0.20 - dist_norm) if dist_norm <= 0.14 else 0.0)
                if score > best_score:
                    best_score = score
                    best_i = idx
            if best_i is not None:
                unmatched_dets.remove(best_i)
                d = detections[best_i]
                box = d["box"]
                cx = 0.5 * (box[0] + box[2]) / self.img_w
                d_m = self.estimate_distance_m(box)
                tr.prev_box = tr.box
                tr.box = box
                tr.last_t = t
                tr.last_cx = cx
                tr.last_d_m = d_m
                tr.min_d_m = min(tr.min_d_m, d_m)
                tr.max_d_m = max(tr.max_d_m, d_m)
                tr.frames += 1
                tr.add_digit_probs(d["digit_probs"], self._digit_vote_weight(box, d["conf"]))

        for idx in unmatched_dets:
            d = detections[idx]
            box = d["box"]
            cx = 0.5 * (box[0] + box[2]) / self.img_w
            d_m = self.estimate_distance_m(box)
            tr = PlateTrack(
                track_id=self.next_id,
                first_t=t,
                last_t=t,
                box=box,
                first_cx=cx,
                last_cx=cx,
                first_d_m=d_m,
                min_d_m=d_m,
                max_d_m=d_m,
                last_d_m=d_m,
            )
            tr.add_digit_probs(d["digit_probs"], self._digit_vote_weight(box, d["conf"]))
            self.tracks[self.next_id] = tr
            self.next_id += 1

        expired = [tid for tid, tr in self.tracks.items() if t - tr.last_t > self.grace_s]
        for tid in expired:
            tr = self.tracks.pop(tid)
            num, conf = tr.decoded_number()
            approached = tr.min_d_m <= tr.first_d_m - 0.35
            close = tr.min_d_m <= 3.2
            lateral_exit = tr.last_cx <= 0.24 or tr.last_cx >= 0.76
            if tr.frames >= 3 and approached and close and lateral_exit and conf >= 0.60:
                self.reported_number = num
                self.reported_event = {
                    "type": "ONCOMING_OR_OVERTAKING_PASS",
                    "number": num,
                    "digit_conf": round(conf, 4),
                    "time_s": round(t, 3),
                    "min_distance_m": round(tr.min_d_m, 2),
                    "last_cx": round(tr.last_cx, 3),
                    "frames": tr.frames,
                }
                self.tracks.clear()
                break

        if self.reported_number is None:
            for tid, tr in self.tracks.items():
                num, conf = tr.decoded_number()
                entered_edge = tr.first_cx <= 0.25 or tr.first_cx >= 0.75
                entered_close = tr.first_d_m <= 3.2
                receding_ahead = tr.last_d_m >= tr.first_d_m + 0.5 and 0.25 < tr.last_cx < 0.75
                if tr.frames >= 4 and entered_edge and entered_close and receding_ahead and conf >= 0.65:
                    self.reported_number = num
                    self.reported_event = {
                        "type": "BEING_OVERTAKEN_PASS",
                        "number": num,
                        "digit_conf": round(conf, 4),
                        "time_s": round(t, 3),
                        "first_distance_m": round(tr.first_d_m, 2),
                        "last_distance_m": round(tr.last_d_m, 2),
                        "frames": tr.frames,
                    }
                    self.tracks.clear()
                    break

        active_summary = []
        for tr in self.tracks.values():
            num, conf = tr.decoded_number()
            active_summary.append({
                "id": tr.track_id,
                "box": [round(v, 1) for v in tr.box],
                "d_m": round(tr.last_d_m, 2),
                "num": num,
                "conf": round(conf, 3),
                "frames": tr.frames,
            })

        return {
            "reported_number": self.reported_number,
            "event": self.reported_event,
            "tracks": active_summary,
        }


class PlatePerception:
    """Loads plate detector + 3-digit reader and runs inference on BGR frames."""

    def __init__(self, weights_dir: Path, device: str = "auto"):
        weights_dir = Path(weights_dir)
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        from ultralytics import YOLO

        self.detector = YOLO(str(weights_dir / "plate_detector.pt"))
        self.reader = PlateDigitReader().to(self.device).eval()
        ckpt = torch.load(weights_dir / "digit_reader.pt", map_location=self.device, weights_only=True)
        self.reader.load_state_dict(ckpt["state"])

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> list[dict]:
        h, w = image.shape[:2]
        dev = 0 if self.device.type == "cuda" else str(self.device)
        res = self.detector.predict(image, conf=0.45, imgsz=640, verbose=False, device=dev)[0]
        dets = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            conf = float(b.conf[0])
            ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
            bw, bh = ix2 - ix1, iy2 - iy1
            if bw <= 6 or bh <= 6 or y1 < 0.08 * h or not (0.5 <= bw / bh <= 2.0):
                continue
            crop = cv2.resize(image[iy1:iy2, ix1:ix2], (96, 80))
            tensor = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(self.device)
            probs = torch.softmax(self.reader(tensor), dim=-1)[0].cpu().numpy()
            dets.append({"box": [x1, y1, x2, y2], "conf": conf, "digit_probs": probs})
        return dets


def _speak_number(number_str: str) -> None:
    msg = f"Passing robot number {' '.join(number_str)}"
    for cmd in (["say", msg], ["espeak-ng", msg], ["espeak", msg], ["spd-say", msg]):
        if shutil.which(cmd[0]):
            threading.Thread(target=lambda c=cmd: subprocess.run(c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), daemon=True).start()
            return


class PassingMonitor:
    """Starts after signalized crosswalk completion and stops once the first pass is reported."""

    def __init__(self, img_w: int = 960, focal_px: float = 520.0, tts: bool = True):
        self.tracker = PassingRobotTracker(img_w=img_w, focal_px=focal_px)
        self.tts = tts
        self.state = "WAITING_FOR_SIGNAL_CROSSING"
        self.announced = False

    def is_armed(self, signal_crossing_completed: bool) -> bool:
        if self.tracker.reported_number is not None:
            self.state = "REPORTED"
            return False
        if signal_crossing_completed:
            self.state = "ARMED"
            return True
        self.state = "WAITING_FOR_SIGNAL_CROSSING"
        return False

    def update(self, t: float, signal_crossing_completed: bool, detections: list[dict] | None = None, img_w: int | None = None) -> dict:
        if img_w is not None and img_w > 0:
            self.tracker.img_w = img_w
        armed = self.is_armed(signal_crossing_completed)
        if not armed:
            return {
                "task_e_state": self.state,
                "passing_report": self.tracker.reported_event,
                "passing_tracks": [],
            }
        out = self.tracker.update(t, detections or [], armed=True)
        if out["reported_number"] is not None:
            self.state = "REPORTED"
            if self.tts and not self.announced:
                self.announced = True
                _speak_number(out["reported_number"])
        return {
            "task_e_state": self.state,
            "passing_report": out["event"],
            "passing_tracks": out["tracks"],
        }
