"""Native continuous video audit; timestamps and actual evidence drive Controller."""
from pathlib import Path
import sys,json,csv,subprocess,argparse,os
import numpy as np,torch,cv2
REPO=Path(__file__).resolve().parents[2];DATA=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));O=DATA/'robust_day2';ROOT=DATA.parent;sys.path[:0]=[str(REPO/'src'),str(REPO/'experiments/spatial_curb')]
from train_spatial import SpatialCurbResidual
from nesy_stop_go.features import Perception
from nesy_stop_go.policy import Controller,score_probabilities
from nesy_stop_go.overlay import annotate,HIDDEN_CONCEPTS
ap=argparse.ArgumentParser();ap.add_argument('--candidate',required=True);a=ap.parse_args();torch.set_num_threads(4);cv2.setNumThreads(0)
p=Perception(REPO/'weights',device='cuda',verify=True,signal_tiles=True);ck=torch.load(O/f'{a.candidate}.pt',weights_only=False,map_location='cpu');head=SpatialCurbResidual(768).cuda().eval();head.load_state_dict(ck['spatial']);features=[]
class CaptureHead(torch.nn.Module):
 def __init__(self,old):super().__init__();self.old=old
 def forward(self,x):features.append(x.detach());return self.old(x)
p.curb_spatial_head=CaptureHead(p.curb_spatial_head);p.warmup();features.clear()
dest=ROOT/'passing_robot_prototype/day2_val_videos';ff=ROOT/'.video_deps/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2';rows=[];reports=[]
cases=[('curb09','102202',1315,1335,1325,1329),('white_line','104953',112,137,122,127),('signal','104953',131,188,141,181),('curb07','104953',543,566,553,555)]
for name,record,start,end,stop_start,stop_end in cases:
 cap=cv2.VideoCapture(str(ROOT/f'new_vids/tsukuchall-2026-11-29-{record}.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);assert fps>0;cap.set(1,round(start*fps));n=round((end-start)*fps);controllers={k:Controller() for k in ['baseline','refined']};history=[];case_rows=[];path=dest/f'action_review_{name}.mp4';proc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1320x1120','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
 for i in range(n):
  ok,image=cap.read();assert ok,(name,i);t=start+i/fps;features.clear()
  with torch.inference_mode():
   c,e,ds=p(image);assert len(features)==1;new=dict(c);new['at_curb']=torch.sigmoid(head(features[0])).item()
  concepts={'baseline':c,'refined':new};result={};raw={};h={}
  for key,cs in concepts.items():
   raw[key]=score_probabilities(cs);result[key]=controllers[key].update(cs,t,e);row=dict(clip=name,model=key,camera_time_s=t,annotated_STOP=stop_start<=t<stop_end,raw_stop=raw[key]['stop'],action=result[key]['action'],phase=result[key]['phase'],**cs);rows.append(row);case_rows.append(row)
   for atom in cs:
    if atom not in HIDDEN_CONCEPTS:h[key+' '+atom]=cs[atom]
   h[key+' raw STOP']=raw[key]['stop'];h[key+' command STOP']=1. if result[key]['action']=='STOP' else 0.
  history.append(h);r=result['refined'];canvas=np.full((1120,1320,3),(26,23,20),np.uint8);canvas[:720]=annotate(image,r,ds);cv2.rectangle(canvas,(0,0),(960,39),(25,25,25),-1);tag='DEV STOP WINDOW (EXCLUDED FROM TRAINING)' if stop_start<=t<stop_end else 'APPROACH/DEPARTURE CONTEXT (MIXED SPLIT)';cv2.putText(canvas,tag,(10,27),0,.56,(245,245,245),2)
  cv2.putText(canvas,f'{name} | camera {t:.2f}s | refined candidate',(10,690),0,.55,(245,245,245),2)
  for j,key in enumerate(['baseline','refined']):
   rr=result[key];cv2.putText(canvas,f'{key}: {rr["action"]} / raw {raw[key]["stop"]:.0%}',(975,587+j*48),0,.46,(235,235,235),1);cv2.putText(canvas,rr['phase'],(975,607+j*48),0,.45,(235,235,235),1)
  left=max(0,i-round(8*fps)+1);span=min(n,round(8*fps))
  for j,atom in enumerate(h):
   y=730+j*22;cv2.putText(canvas,atom.replace('_',' '),(8,y+14),0,.40,(235,235,235),1)
   for k in range(left,i+1):
    v=history[k][atom];x1=245+int((k-left)*1060/span);x2=245+int((k-left+1)*1060/span);cv2.rectangle(canvas,(x1,y),(x2,y+17),(int(120*(1-v)),int(75+85*(1-v)),int(35+215*v)),-1)
  cv2.putText(canvas,f'History {start+left/fps:.1f}-{t:.1f}s | teal low / orange high | no simulated operator resume',(245,1112),0,.4,(235,235,235),1);proc.stdin.write(canvas.tobytes())
  if i==n//2:cv2.imwrite(str(dest/f'action_review_{name}_preview.jpg'),canvas)
 cap.release();proc.stdin.close();assert proc.wait()==0;subprocess.run([str(ff),'-v','error','-i',str(path),'-f','null','-'],check=True,capture_output=True);report={'clip':name,'video':str(path),'fps':fps,'frames':n,'annotation':[stop_start,stop_end],'context_truth':'not independently reviewed; only annotated stop interval scored','candidate':a.candidate,'models':{}}
 for key in controllers:
  z=[r for r in case_rows if r['model']==key];ss=[r for r in z if r['annotated_STOP']];first=next((r['camera_time_s'] for r in z if r['action']=='STOP'),None);report['models'][key]={'STOP_interval_frames':len(ss),'raw_STOP_frames':sum(r['raw_stop']>=.5 for r in ss),'controller_STOP_frames':sum(r['action']=='STOP' for r in ss),'first_controller_STOP_s':first,'relative_to_annotated_start_s':None if first is None else first-stop_start,'transitions':[{'t':r['camera_time_s'],'action':r['action'],'phase':r['phase']} for j,r in enumerate(z) if j==0 or (r['action'],r['phase'])!=(z[j-1]['action'],z[j-1]['phase'])]}
 reports.append(report);(O/'action_temporal_review.json').write_text(json.dumps(reports,indent=2));print(json.dumps(report),flush=True)

with (dest/'action_review_predictions.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('REVIEW_COMPLETE',flush=True)
