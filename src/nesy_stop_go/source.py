"""File frames use media timestamps; live streams keep only the latest frame."""
from dataclasses import dataclass
import csv
from pathlib import Path
import queue
import sys
import threading
import time
import cv2

@dataclass
class Frame:
    index: int
    timestamp_s: float
    captured_at: float
    image: object

class VideoSource:
    def __init__(self, source, live=None, timestamps_csv=None, input_fps=None):
        self.source = int(source) if str(source).isdigit() else str(source)
        self.live = (isinstance(self.source, int) or str(source).startswith(('rtsp://', 'http://', 'https://', 'udp://', '/dev/video'))) if live is None else live
        if self.live and timestamps_csv: raise ValueError('Timestamp CSV is only supported for files')
        self.timestamps = None
        if timestamps_csv:
            rows = list(csv.DictReader(Path(timestamps_csv).open()))
            self.timestamps = [float(r.get('camera_time_s', r.get('timestamp_s'))) for r in rows]
            if any(b <= a for a,b in zip(self.timestamps,self.timestamps[1:])): raise ValueError('CSV timestamps must increase')
        self.cap = None; self.index = 0; self.eof = False
        self.stop = threading.Event(); self.items = queue.Queue(maxsize=1)
        self.fps = input_fps or 0.
        if self.live:
            self.worker = threading.Thread(target=self._capture, daemon=True)
            self.worker.start()
        else:
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened(): raise RuntimeError('Could not open video source')
            self.fps = input_fps or self.cap.get(cv2.CAP_PROP_FPS)
            if not 0 < self.fps < 1000 and self.timestamps is None:
                self.cap.release(); raise ValueError('Missing/invalid video FPS; supply --input-fps or --timestamps-csv')

    def _put(self, item):
        try: self.items.put_nowait(item)
        except queue.Full:
            try: self.items.get_nowait()
            except queue.Empty: pass
            try: self.items.put_nowait(item)
            except queue.Full: pass

    def _capture(self):
        cap = None
        try:
            if isinstance(self.source, str) and '://' in self.source:
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500])
            elif isinstance(self.source, int) and sys.platform == 'darwin':
                cap = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
            else:
                cap = cv2.VideoCapture(self.source)
            if not cap.isOpened(): raise RuntimeError('Could not open live video source')
            self.fps = self.fps or cap.get(cv2.CAP_PROP_FPS)
            last_good_frame = time.monotonic()
            while not self.stop.is_set():
                ok, image = cap.read()
                now = time.monotonic()
                if not ok:
                    if now - last_good_frame >= 5.0:
                        raise RuntimeError(f'Live source {self.source} stopped delivering frames')
                    self.stop.wait(.05)
                    continue
                last_good_frame = now
                self._put(Frame(self.index, now, now, image)); self.index += 1
        except Exception as exc:
            self._put(exc)
        finally:
            if cap is not None: cap.release()

    def read(self, timeout=.1):
        if self.live:
            try: item = self.items.get(timeout=timeout)
            except queue.Empty: return None
            if isinstance(item, Exception): raise item
            return item
        ok, image = self.cap.read()
        if not ok: self.eof = True; return None
        if self.timestamps is not None:
            if self.index >= len(self.timestamps): raise ValueError('Timestamp CSV shorter than video')
            t = self.timestamps[self.index]
        else:
            # Presentation timeline is independent of processing speed.
            pts = self.cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            t = pts if pts >= 0 and (self.index == 0 or pts > self.last_t) else self.index/self.fps
        if self.index and t <= self.last_t: raise ValueError('Video timestamps are not increasing')
        self.last_t = t
        result = Frame(self.index, t, time.monotonic(), image); self.index += 1
        return result

    def close(self):
        self.stop.set()
        if self.live: self.worker.join(timeout=2.)
        elif self.cap is not None: self.cap.release()
