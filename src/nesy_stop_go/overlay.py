import cv2
import numpy as np

from .detector import CLASSES

COLORS = {'GO': (115, 225, 125), 'STOP': (120, 125, 255), 'UNCERTAIN': (85, 220, 255)}
RESUME_BUTTON = (980, 659, 1300, 704)
FONT = cv2.FONT_HERSHEY_SIMPLEX


HIDDEN_CONCEPTS = {'person_in_path', 'vehicle_in_path', 'object_in_path'}


def _draw_time_chart(canvas, stop_history):
    """Draw rolling P(STOP) time-chart in the bottom-right sidebar (x: 980..1300, y: 458..614)."""
    if not stop_history:
        return
    x0, y0, x1, y1 = 980, 458, 1300, 614
    pw, ph = x1 - x0, y1 - y0
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (28, 25, 22), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (70, 64, 58), 1)
    t_min = float(stop_history[0][0])
    t_max = max(float(stop_history[-1][0]), t_min + 1e-3)

    def tx(t):
        return x0 + int(round((t - t_min) / (t_max - t_min) * (pw - 8))) + 4

    def py(p):
        return y1 - 18 - int(round(min(max(p, 0.0), 1.0) * (ph - 38)))

    y_mid = py(0.5)
    for xx in range(x0 + 4, x1 - 4, 8):
        cv2.line(canvas, (xx, y_mid), (min(xx + 4, x1 - 4), y_mid), (110, 105, 98), 1)
    cv2.putText(canvas, 'P(STOP) time-chart', (x0 + 6, y0 + 14), FONT, .42, (220, 220, 220), 1, cv2.LINE_AA)
    pts = np.array([[tx(t), py(p)] for t, p in stop_history], dtype=np.int32)
    if len(pts) >= 2:
        cv2.polylines(canvas, [pts], False, (90, 220, 255), 2, cv2.LINE_AA)
    cx, cy = int(pts[-1][0]), int(pts[-1][1])
    cv2.circle(canvas, (cx, cy), 4, (80, 120, 255) if stop_history[-1][1] >= 0.5 else (115, 225, 125), -1)
    cv2.putText(canvas, f'{t_max - t_min:.1f}s window', (x1 - 86, y1 - 5), FONT, .36, (165, 165, 165), 1, cv2.LINE_AA)


def annotate(frame, result, detections, stop_history=None):
    height, width = frame.shape[:2]
    scale = min(960 / width, 720 / height)
    video_width, video_height = round(width * scale), round(height * scale)
    canvas = np.full((720, 1320, 3), (26, 23, 20), np.uint8)
    left, top = (960 - video_width) // 2, (720 - video_height) // 2
    video = cv2.resize(frame, (video_width, video_height),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas[top:top + video_height, left:left + video_width] = video

    def text(value, x, y, size=.65, color=(245, 245, 245), thickness=1):
        cv2.putText(canvas, value, (x, y), FONT, size, color, thickness, cv2.LINE_AA)

    for detection in detections:
        x1, y1, x2, y2 = (round(value * scale) for value in detection['xyxy'])
        x1, x2 = left + x1, left + x2
        y1, y2 = top + y1, top + y2
        color = (255, 220, 100)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        name = CLASSES[detection['class_id']].replace('signal_blue', 'signal_green')
        label = f"{name.replace('_', ' ')}  {detection['confidence']:.0%}  ~{detection['depth_m']:.1f} m"
        label_width = cv2.getTextSize(label, FONT, .65, 2)[0][0] + 16
        label_x = max(0, min(x1, 960 - label_width))
        label_y = max(30, y1)
        cv2.rectangle(canvas, (label_x, label_y - 30), (label_x + label_width, label_y), (20, 20, 20), -1)
        text(label, label_x + 8, label_y - 8, .65, color, 2)

    for tr in result.get('passing_tracks', []):
        x1, y1, x2, y2 = (round(v * scale) for v in tr['box'])
        cv2.rectangle(canvas, (left + x1, top + y1), (left + x2, top + y2), (80, 175, 110), 2)
        text(f"Plate #{tr['num']} {tr['conf']:.0%}", left + x1, max(24, top + y1 - 8), .58, (120, 205, 145), 2)

    passing_report = result.get('passing_report')
    if passing_report:
        banner = canvas.copy()
        cv2.rectangle(banner, (20, 20), (470, 74), (30, 105, 130), -1)
        canvas = cv2.addWeighted(banner, 0.78, canvas, 0.22, 0)
        text(f"PASSING ROBOT: #{passing_report['number']}", 34, 56, .88, (240, 248, 255), 2)
    elif result.get('task_e_state') == 'ARMED':
        text('Task E: Armed', 22, 34, .58, (180, 205, 220), 1)

    canvas[:, 960:] = (40, 35, 31)
    x = 980
    action = result.get('action')
    stop_p, go_p = result.get('stop'), result.get('go')
    if stop_p is not None and go_p is not None:
        total_p = stop_p + go_p
        if total_p > 0:
            stop_p, go_p = stop_p / total_p, go_p / total_p
        else:
            stop_p, go_p = 0.5, 0.5
        stop_pct = round(100 * stop_p)
        go_pct = 100 - stop_pct
    reason = result.get('reason', '').replace('_', ' ')
    if action in COLORS:
        cv2.rectangle(canvas, (x, 18), (1300, 84), COLORS[action], -1)
        text(action, x + 14, 62, 1.18, (24, 24, 24), 3)
        text(result.get('phase', '').replace('_', ' '), x, 112, .74, thickness=2)
        text(reason, x, 138, .50)
        if stop_p is not None and go_p is not None:
            text(f'STOP {stop_pct}%   GO {go_pct}%', x, 165, .58, (220, 235, 245), 1)
    else:
        cv2.rectangle(canvas, (x, 18), (1300, 84), (85, 78, 70), -1)
        if stop_p is not None and go_p is not None:
            stop_w = max(0, min(320, round(320 * stop_p)))
            if stop_w > 0:
                cv2.rectangle(canvas, (x, 18), (x + stop_w, 84), COLORS['STOP'], -1)
            if stop_w < 320:
                cv2.rectangle(canvas, (x + stop_w, 18), (1300, 84), COLORS['GO'], -1)
            cv2.line(canvas, (x + 160, 18), (x + 160, 84), (26, 23, 20), 2)
            text(f'STOP {stop_pct}%', x, 116, .78, COLORS['STOP'], 2)
            text(f'GO {go_pct}%', x + 172, 116, .78, COLORS['GO'], 2)
        else:
            text('WAITING', x + 14, 60, 1.0, (220, 220, 220), 2)
        text(f'Reason: {reason}', x, 148, .58, (235, 235, 235), 1)
    if not detections and not result.get('concepts'):
        message = 'Waiting for camera' if reason == 'no fresh frame' else reason
        text(message, 30, 70, .92, thickness=2)

    displayed_concepts = [(name, value) for name, value in result.get('concepts', {}).items() if name not in HIDDEN_CONCEPTS]
    for index, (name, value) in enumerate(displayed_concepts):
        y = 196 + index * 44
        text(name.replace('_', ' '), x, y)
        text(f'{value:.0%}', 1238, y)
        cv2.rectangle(canvas, (x, y + 9), (1300, y + 16), (85, 78, 70), -1)
        cv2.rectangle(canvas, (x, y + 9), (x + round(320 * value), y + 16), (255, 210, 100), -1)

    if result.get('await_operator_resume'):
        if result.get('resume_requested'):
            if reason == 'no fresh frame':
                message = 'Waiting for a fresh frame'
            else:
                message = 'Waiting for minimum stop'
        else:
            message = 'Waiting for operator resume'
        text(message, x, 598, .62)
    if stop_history and not result.get('await_operator_resume'):
        _draw_time_chart(canvas, stop_history)
    if 'processing_ms' in result:
        text(f"Inference time  {result['processing_ms']:.0f} ms", x, 642, .62)
    if result.get('mode') != 'probabilities_only':
        x1, y1, x2, y2 = RESUME_BUTTON
        active = result.get('await_operator_resume', False)
        fill = (255, 210, 100) if active else (76, 67, 59)
        ink = (24, 24, 24) if active else (210, 210, 210)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)
        text('Resume requested' if result.get('resume_requested') else 'Resume  [Space]', x1 + 14, y1 + 29, .72, ink, 2)
    return canvas
