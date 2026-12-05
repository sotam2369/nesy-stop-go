import argparse
import contextlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch
from .features import Perception
from .overlay import RESUME_BUTTON, annotate
from .policy import Controller, PolicyConfig, score_probabilities
from .source import VideoSource
from .motion import MotionFeedback
from .passing import PassingMonitor, PlatePerception

def parser():
    p=argparse.ArgumentParser(description='Single-camera video -> concepts -> STOP/GO probabilities by default; optional temporal controller')
    p.add_argument('--source',required=True,help='Video path, camera index, or RTSP/HTTP URL')
    p.add_argument('--weights',type=Path,default=Path('weights'))
    p.add_argument('--device',default='auto',help='auto, cpu, cuda, or cuda:0')
    p.add_argument('--live',action='store_true',help='Force latest-frame live capture for nonstandard sources')
    p.add_argument('--timestamps-csv',type=Path,help='One camera_time_s or timestamp_s row per file frame')
    p.add_argument('--input-fps',type=float)
    p.add_argument('--jsonl',type=Path,help='Also save machine-readable output to this file')
    p.add_argument('--annotated-output',type=Path)
    p.add_argument('--show',action='store_true',help='Display preview; Space/r=resume, f=toggle full screen, q=quit')
    p.add_argument('--max-frames',type=int)
    p.add_argument('--max-frame-age',type=float,default=.5,help='Live frame freshness limit, seconds')
    p.add_argument('--stop-confirm',type=float,default=.3)
    p.add_argument('--go-confirm',type=float,default=1.)
    p.add_argument('--minimum-pause',type=float,default=3.)
    p.add_argument('--no-signal-tiles',action='store_true',help='Faster full-frame-only detection; reduces small-signal recall')
    p.add_argument('--operator-resume-file',type=Path,help='Touch this file to request non-signal operator resume')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--probabilities-only',dest='probabilities_only',action='store_true',help='Output STOP/GO probabilities and stop reason only (default); no commands or resume/latches')
    mode.add_argument('--controller-mode',dest='probabilities_only',action='store_false',help='Enable temporal STOP/GO commands, pause states and operator-resume latches')
    p.set_defaults(probabilities_only=True)
    p.add_argument('--plate-weights',type=Path,help='Optional directory with plate_detector.pt and digit_reader.pt for Task E')
    p.add_argument('--no-tts',action='store_true',help='Disable spoken Task E passing-robot announcement')
    motion=p.add_mutually_exclusive_group()
    motion.add_argument('--motion-csv',type=Path,help='Measured motion aligned to file timestamps; only releases non-signal curb latches')
    motion.add_argument('--motion-feedback-file',type=Path,help='Live JSON with monotonic timestamp_s and measured robot_moving')
    p.add_argument('--threads',type=int,default=4)
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    if args.max_frame_age<=0: raise SystemExit('--max-frame-age must be positive')
    if args.max_frames is not None and args.max_frames<=0: raise SystemExit('--max-frames must be positive')
    torch.set_num_threads(args.threads)
    controller=Controller(PolicyConfig(stop_confirm_s=args.stop_confirm,go_confirm_s=args.go_confirm,minimum_pause_s=args.minimum_pause))
    source=None;writer=None;out=None;last_emit=0.;last_frame_at=time.monotonic();processed=0;last_timestamp_s=0.;stop_history=[]
    resume_stamp=None
    if args.operator_resume_file and args.operator_resume_file.exists(): resume_stamp=args.operator_resume_file.stat().st_mtime_ns
    def emit(result):
        nonlocal last_emit
        line=json.dumps(result,allow_nan=False,separators=(',',':'))
        print(line,flush=True)
        if out: out.write(line+'\n');out.flush()
        last_emit=time.monotonic()
    def status_at(timestamp_s):
        if args.probabilities_only:
            return {'timestamp_s': float(timestamp_s), 'mode': 'probabilities_only',
                    'stop': None, 'go': None, 'reason': 'no_fresh_frame', 'concepts': {}}
        return controller.stale(timestamp_s)

    window = 'NeSy STOP/GO'
    window_open = False
    fullscreen = False

    def preview_controls():
        nonlocal fullscreen
        key = cv2.waitKey(1) & 255
        if not args.probabilities_only and key in (ord(' '), ord('r'), ord('R')):
            controller.operator_resume()
        if key == ord('f'):
            fullscreen = not fullscreen
            mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, mode)
        return key in (ord('q'), 27)

    def preview_click(event, x, y, flags, userdata):
        left, top, right, bottom = RESUME_BUTTON
        if not args.probabilities_only and event == cv2.EVENT_LBUTTONDOWN and left <= x <= right and top <= y <= bottom:
            controller.operator_resume()

    try:
        if args.show:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            window_open = True
            cv2.setMouseCallback(window, preview_click)
            cv2.resizeWindow(window, 1100, 680)
            waiting_frame = np.zeros((540, 640, 3), dtype=np.uint8)
            status = status_at(time.monotonic())
            status['reason'] = 'Starting camera and loading model'
            cv2.imshow(window, annotate(waiting_frame, status, []))
            cv2.waitKey(1)
            if args.live or args.source.isdigit() or args.source.startswith(
                ('rtsp://', 'http://', 'https://', 'udp://', '/dev/video')
            ):
                fullscreen = True
                cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        if args.jsonl:
            args.jsonl.parent.mkdir(parents=True,exist_ok=True);out=args.jsonl.open('w')
        with contextlib.redirect_stdout(sys.stderr):
            perception=Perception(args.weights,args.device,signal_tiles=not args.no_signal_tiles)
            if getattr(perception, 'spatial_curb', None):
                perception.warmup()
            plate_perception=PlatePerception(args.plate_weights,args.device) if args.plate_weights else None
        passing_monitor=PassingMonitor(tts=not args.no_tts) if plate_perception is not None else None
        source=VideoSource(args.source,live=True if args.live else None,timestamps_csv=args.timestamps_csv,input_fps=args.input_fps)
        if source.live and args.motion_csv: raise ValueError('--motion-csv requires file input')
        if not source.live and args.motion_feedback_file: raise ValueError('--motion-feedback-file requires live input')
        motion=MotionFeedback(args.motion_csv if not args.probabilities_only else None,args.motion_feedback_file if not args.probabilities_only else None)
        while True:
            packet=source.read()
            now=time.monotonic()
            if packet is None:
                if source.eof: break
                if now-last_frame_at>args.max_frame_age and now-last_emit>=.5:
                    status = status_at(now)
                    emit(status)
                    if args.show:
                        cv2.imshow(window, annotate(waiting_frame, status, []))
                if args.show and preview_controls():
                    break
                continue
            last_frame_at=packet.captured_at
            last_timestamp_s=packet.timestamp_s
            if not args.probabilities_only and args.operator_resume_file and args.operator_resume_file.exists():
                stamp=args.operator_resume_file.stat().st_mtime_ns
                if stamp!=resume_stamp: controller.operator_resume();resume_stamp=stamp
            if source.live and now-packet.captured_at>args.max_frame_age:
                status = status_at(now)
                emit(status)
                if args.show:
                    cv2.imshow(window, annotate(waiting_frame, status, []))
                    if preview_controls():
                        break
                continue
            motion_evidence=motion.at(packet.timestamp_s) if not args.probabilities_only else {}
            started=time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr): concepts,evidence,boxes=perception(packet.image)
            elapsed=time.perf_counter()-started
            if source.live and time.monotonic()-packet.captured_at>args.max_frame_age:
                result=status_at(time.monotonic())
            elif args.probabilities_only:
                result={'timestamp_s': float(packet.timestamp_s), **score_probabilities(concepts, evidence)}
            else:
                evidence.update(motion_evidence)
                result=controller.update(concepts,packet.timestamp_s,evidence)
                if passing_monitor is not None:
                    armed=passing_monitor.is_armed(bool(result.get('signal_crossing_completed')))
                    plate_dets=plate_perception(packet.image) if armed else []
                    result={**result,**passing_monitor.update(packet.timestamp_s,bool(result.get('signal_crossing_completed')),plate_dets,img_w=packet.image.shape[1])}
            result={**result,'frame_index':packet.index,'processing_ms':round(elapsed*1000,3),'detection_count':len(boxes),'stop_confirm_s':controller.config.stop_confirm_s,'go_confirm_s':controller.config.go_confirm_s,'source_mode':'live' if source.live else 'file','frame_age_ms':round((time.monotonic()-packet.captured_at)*1000,3) if source.live else None}
            emit(result);processed+=1
            if result.get('stop') is not None:
                stop_history.append((float(result['timestamp_s']), float(result['stop'])))
                if len(stop_history) > 300:
                    stop_history.pop(0)
            if args.show or args.annotated_output:
                image=annotate(packet.image,result,boxes,stop_history=stop_history)
                if args.annotated_output:
                    if writer is None:
                        args.annotated_output.parent.mkdir(parents=True,exist_ok=True)
                        fps=source.fps
                        if not 0<fps<1000: raise ValueError('Supply --input-fps for annotated output when source FPS is unavailable')
                        writer=cv2.VideoWriter(str(args.annotated_output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(image.shape[1],image.shape[0]))
                        if not writer.isOpened(): raise RuntimeError('Could not open annotated video writer')
                    writer.write(image)
                if args.show:
                    cv2.imshow(window, image)
                    if preview_controls():
                        break
            if args.max_frames and processed>=args.max_frames:break
        t_end=time.monotonic() if source.live else last_timestamp_s
        result=status_at(t_end)
        result['reason']='end_of_stream';emit(result)
        return 0
    except KeyboardInterrupt:
        result=status_at(time.monotonic());result['reason']='interrupted';emit(result);return 130
    except Exception as exc:
        emit(status_at(time.monotonic()))
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);return 2
    finally:
        if source:source.close()
        if writer:writer.release()
        if out:out.close()
        if window_open:cv2.destroyAllWindows()

if __name__=='__main__':raise SystemExit(main())
