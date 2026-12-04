"""Batch-export completed videos through the repo CLI and append concept histories.

Requires ffmpeg on PATH or --ffmpeg. Originals are read-only; outputs are replaced
only after inference, a complete output decode, and unchanged-input checks.
"""
import argparse
import contextlib
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from collections import deque

import cv2
import numpy as np
from nesy_stop_go import cli
from nesy_stop_go.overlay import HIDDEN_CONCEPTS

EXTENSIONS={'.mp4','.mov','.mkv','.avi','.m4v','.webm'}

def signature(path):
    stat=path.stat()
    return stat.st_size,stat.st_mtime_ns

def export_video(source,args,ffmpeg):
    before=signature(source)
    capture=cv2.VideoCapture(str(source))
    fps=capture.get(cv2.CAP_PROP_FPS)
    count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if not 0<fps<1000 or count<=0:
        raise ValueError(f'Video is incomplete or unreadable: {source.name}')
    # Retain the extension in the output stem so same-name MOV/MP4 inputs differ.
    stem=source.name.replace('.', '_')
    destination=args.output_dir/f'new_vids2_{stem}_probabilities.mp4'
    sidecar=destination.with_suffix('.jsonl')
    with tempfile.TemporaryDirectory(prefix='nesy-probability-export-') as folder:
        temporary=Path(folder)
        native=temporary/'repo_visualizer.mp4'
        predictions=temporary/'predictions.jsonl'
        with (temporary/'cli.log').open('w') as log,contextlib.redirect_stdout(log):
            # Intentionally no --probabilities-only: test/use the new CLI default.
            status=cli.main(['--source',str(source),'--weights',str(args.weights),
                             '--device',args.device,'--jsonl',str(predictions),
                             '--annotated-output',str(native)])
        if status!=0:
            raise RuntimeError(f'Inference failed for {source.name}: exit {status}')
        records=[json.loads(line) for line in predictions.read_text().splitlines()]
        if not records or records[-1].get('reason')!='end_of_stream':
            raise RuntimeError('Missing EOF marker')
        rows=[r for r in records if 'frame_index' in r]
        if len(rows)!=count or any(r.get('mode')!='probabilities_only' or 'action' in r for r in records):
            raise RuntimeError('Unexpected frame count or non-probability output')
        capture=cv2.VideoCapture(str(native))
        temp_video=destination.with_name(destination.stem+'.partial.mp4')
        command=[ffmpeg,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
                 '-s','1320x960','-r',str(fps),'-i','-','-an','-c:v','libx264',
                 '-preset','fast','-crf','21','-pix_fmt','yuv420p',
                 '-movflags','+faststart',str(temp_video)]
        process=subprocess.Popen(command,stdin=subprocess.PIPE)
        history=deque()
        try:
            for i,row in enumerate(rows):
                ok,frame=capture.read()
                if not ok:raise RuntimeError(f'Visualizer frame {i} missing')
                t=row['timestamp_s']
                values={k:v for k,v in row['concepts'].items() if k not in HIDDEN_CONCEPTS}
                values.update(STOP=row['stop'],GO=row['go'])
                history.append((t,values))
                while history and history[0][0]<t-8:history.popleft()
                canvas=np.full((960,1320,3),(26,23,20),np.uint8)
                canvas[:720]=frame
                cv2.rectangle(canvas,(0,0),(960,39),(25,25,25),-1)
                cv2.putText(canvas,'NEW_VIDS2 | PROBABILITIES ONLY',(10,27),0,.68,(245,245,245),2)
                cv2.rectangle(canvas,(0,685),(960,719),(25,25,25),-1)
                label=f'Clip {t:.2f}s | STOP {row["stop"]:.0%} / GO {row["go"]:.0%}'
                cv2.putText(canvas,label,(10,709),0,.6,(245,245,245),1)
                visible=list(history)
                left=max(rows[0]['timestamp_s'],t-8)
                for j,atom in enumerate(values):
                    y=731+j*24
                    cv2.putText(canvas,atom.replace('_',' '),(8,y+15),0,.47,(235,235,235),1)
                    for k,(tt,v) in enumerate(visible):
                        next_t=visible[k+1][0] if k+1<len(visible) else tt+1/fps
                        x1=min(1305,245+round((tt-left)*1060/8))
                        x2=min(1305,max(x1+1,245+round((next_t-left)*1060/8)))
                        p=v[atom]
                        color=(int(120*(1-p)),int(75+85*(1-p)),int(35+215*p))
                        cv2.rectangle(canvas,(x1,y),(x2,y+18),color,-1)
                cv2.putText(canvas,f'History {left:.1f}-{t:.1f}s | teal low / orange high',
                            (245,951),0,.43,(235,235,235),1)
                process.stdin.write(canvas.tobytes())
            process.stdin.close()
            if process.wait()!=0:raise RuntimeError('Video encoder failed')
        finally:
            capture.release()
            if process.poll() is None:
                process.kill();process.wait()
        subprocess.run([ffmpeg,'-v','error','-i',str(temp_video),'-f','null','-'],
                       check=True,capture_output=True)
        if signature(source)!=before:
            temp_video.unlink(missing_ok=True)
            raise RuntimeError(f'Input changed during export; wait for upload: {source.name}')
        os.replace(temp_video,destination)
        shutil.copy2(predictions,sidecar)
    return dict(input=str(source),output=str(destination),predictions=str(sidecar),
                input_bytes=before[0],input_mtime_ns=before[1],frames=count,fps=fps,
                seconds=count/fps,mode='probabilities_only',fully_decoded=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--weights',type=Path,default=Path('weights'))
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    if not args.ffmpeg:parser.error('Install ffmpeg or pass --ffmpeg')
    if args.input_dir.resolve()==args.output_dir.resolve():parser.error('Keep originals and exports in separate directories')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    sources=sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not sources:parser.error('No videos found; uploads may still be in progress')
    reports=[]
    manifest=args.output_dir/'new_vids2_export_manifest.json'
    for source in sources:
        print('EXPORTING',source.name,flush=True)
        report=export_video(source,args,args.ffmpeg)
        reports.append(report)
        manifest.write_text(json.dumps({'mode':'probabilities_only','clips':reports},indent=2))
        print('EXPORTED',json.dumps(report),flush=True)
    items=''.join(f'<article><h2>{html.escape(Path(r["input"]).name)}</h2><video controls preload="metadata" src="{html.escape(Path(r["output"]).name,quote=True)}"></video></article>' for r in reports)
    page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>new_vids2 probabilities</title><style>body{background:#111820;color:#eee;font:17px system-ui;margin:20px}video{width:100%;max-width:1320px}article{margin:24px 0}</style><h1>new_vids2 · STOP/GO probabilities</h1>'+items
    (args.output_dir/'new_vids2_probabilities.html').write_text(page)
    print('ALL_EXPORTS_VERIFIED',len(reports),flush=True)

if __name__=='__main__':main()
