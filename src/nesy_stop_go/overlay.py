import cv2
import numpy as np

from .detector import CLASSES

COLORS = {'GO': (115, 225, 125), 'STOP': (120, 125, 255), 'UNCERTAIN': (85, 220, 255)}
RESUME_BUTTON = (980, 659, 1300, 704)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def annotate(frame, result, detections):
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
    action = result['action']
    cv2.rectangle(canvas, (x, 18), (1300, 84), COLORS[action], -1)
    text(action, x + 14, 62, 1.18, (24, 24, 24), 3)
    text(result['phase'].replace('_', ' '), x, 115, .76, thickness=2)
    reason = result.get('reason', '').replace('_', ' ')
    text(reason, x, 145, .52)
    if not detections and not result.get('concepts'):
        message = 'Waiting for camera' if reason == 'no fresh frame' else reason
        text(message, 30, 70, .92, thickness=2)

    for index, (name, value) in enumerate(result.get('concepts', {}).items()):
        y = 190 + index * 49
        text(name.replace('_', ' '), x, y)
        text(f'{value:.0%}', 1238, y)
        cv2.rectangle(canvas, (x, y + 10), (1300, y + 17), (85, 78, 70), -1)
        cv2.rectangle(canvas, (x, y + 10), (x + round(320 * value), y + 17), (255, 210, 100), -1)

    if result.get('await_operator_resume'):
        if result.get('resume_requested'):
            if reason == 'no fresh frame':
                message = 'Waiting for a fresh frame'
            elif result.get('resume_blocked_by_obstacle'):
                message = 'Waiting for path to clear'
            else:
                message = 'Waiting for minimum stop'
        else:
            message = 'Waiting for operator resume'
        text(message, x, 598, .62)
    if 'processing_ms' in result:
        text(f"Inference time  {result['processing_ms']:.0f} ms", x, 642, .62)
    x1, y1, x2, y2 = RESUME_BUTTON
    active = result.get('await_operator_resume', False)
    fill = (255, 210, 100) if active else (76, 67, 59)
    ink = (24, 24, 24) if active else (210, 210, 210)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)
    text('Resume requested' if result.get('resume_requested') else 'Resume  [Space]', x1 + 14, y1 + 29, .72, ink, 2)
    return canvas
