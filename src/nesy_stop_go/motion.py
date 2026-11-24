"""Optional measured movement feedback; never a neural feature or action label."""
from collections import deque
import csv
import json
import math
from pathlib import Path

class MotionFeedback:
    def __init__(self, csv_path=None, json_path=None, stop_mps=.03, move_mps=.10):
        if csv_path and json_path: raise ValueError('Choose CSV or JSON motion feedback')
        self.json_path = Path(json_path) if json_path else None
        self.rows = list(csv.DictReader(Path(csv_path).open())) if csv_path else []
        self.history = deque(maxlen=64)
        self.index = 0; self.stop_mps = stop_mps; self.move_mps = move_mps
        self.times = [float(r.get('camera_time_s', r.get('timestamp_s'))) for r in self.rows]
        if any(not math.isfinite(t) for t in self.times) or any(b <= a for a,b in zip(self.times,self.times[1:])):
            raise ValueError('Motion CSV timestamps must be finite and increasing')

    def _decode(self, row, t):
        try:
            timestamp = float(row.get('camera_time_s', row.get('timestamp_s')))
            if not math.isfinite(timestamp) or not 0 <= t-timestamp <= .5: return {}
            moving = row.get('robot_moving')
            if type(moving) is not bool:
                if isinstance(moving, str) and moving.lower() in ['true','false']: moving = moving.lower() == 'true'
                else:
                    speed = abs(float(row.get('linear_mps')))
                    if not math.isfinite(speed): return {}
                    moving = False if speed <= self.stop_mps else True if speed >= self.move_mps else None
            return {'robot_moving': moving, 'motion_timestamp_s': timestamp} if type(moving) is bool else {}
        except (TypeError, ValueError): return {}

    def at(self, timestamp_s):
        if self.json_path:
            try:
                row=json.loads(self.json_path.read_text())
                if not isinstance(row,dict): return {}
                stamp=float(row.get('camera_time_s',row.get('timestamp_s')))
                if not math.isfinite(stamp): return {}
                if not self.history or stamp>self.history[-1][0]: self.history.append((stamp,row))
                for t,sample in reversed(self.history):
                    if t<=timestamp_s: return self._decode(sample,timestamp_s)
                return {}
            except (OSError, ValueError, TypeError): return {}
        while self.index < len(self.rows) and self.times[self.index] <= timestamp_s: self.index += 1
        return self._decode(self.rows[self.index-1],timestamp_s) if self.index else {}
