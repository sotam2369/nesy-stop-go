from pathlib import Path
import sys,json,time,ast,os
import cv2,numpy as np,torch
REPO=Path(__file__).resolve().parents[2];R=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));W=R.parent;O=R/'robust_day2';sys.path[:0]=[str(R),str(REPO/'src')]
from ultralytics import YOLO
from train_augmented_concepts import augment_frame
from nesy_stop_go.detector import CLASSES
mode=sys.argv[1];torch.set_num_threads(4);cv2.setNumThreads(4);model=YOLO(str(REPO/'weights/detector.pt'));rng=np.random.default_rng(20261129);srng=np.random.default_rng(20261202)
s=(REPO/'experiments/spatial_curb/build_dino.py').read_text();fn=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='shadow');exec(ast.get_source_segment(s,fn))
rows=json.load(open(O/('source_manifest.json' if mode=='train' else 'eval_manifest.json')));nv=3 if mode=='train' else 1;arr=np.lib.format.open_memmap(O/f'yolo_boxes_{mode}.npy',mode='r+' if (O/f'yolo_boxes_{mode}.npy').exists() else 'w+',dtype=np.float32,shape=(len(rows),nv,100,9) if mode=='train' else (len(rows),100,9));cap=None;video=None;nextframe=0;pending=[];indices=[];start=time.time()
def encode(result,h,w):
 out=np.zeros((100,9),np.float32);out[:,0]=-1;found={k:[] for k in range(20)}
 # One transfer per image, rather than thousands of scalar CUDA synchronizations.
 for row in result.boxes.data.detach().cpu().numpy():
  x1,y1,x2,y2,conf,raw_id=map(float,row[:6]);name=result.names[int(raw_id)]
  if name not in CLASSES:continue
  k=CLASSES.index(name)
  if conf<.02:continue
  bw=x2-x1;bh=y2-y1;cx=(x1+x2)/2;cy=(y1+y2)/2;found[k].append([k,conf,cx/w,cy/h,bw/w,bh/h,bw*bh/w/h,y2/h,1-2*abs(cx/w-.5)])
 for k in range(20):
  for j,box in enumerate(sorted(found[k],key=lambda z:-z[1])[:5]):out[k*5+j]=box
 return out

def flush():
 if not pending:return
 results=model.predict(pending,conf=.02,iou=.7,imgsz=960,max_det=1000,verbose=False,device='cuda',rect=True)
 data=np.stack([encode(r,*im.shape[:2]) for r,im in zip(results,pending)])
 arr[indices]=data.reshape(len(indices),nv,100,9) if mode=='train' else data
 pending.clear();indices.clear()
completed=np.all(arr[:,:,99,0]!=0,axis=1) if mode=='train' else arr[:,99,0]!=0
print('RESUME',int(completed.sum()),flush=True)
for i,r in enumerate(rows):
 if video!=r['video']:
  flush()
  if cap:cap.release()
  video=r['video'];cap=cv2.VideoCapture(video);nextframe=0
 while nextframe<=r['frame']:
  ok,im=cap.read();assert ok;nextframe+=1
 views=[im,augment_frame(im,rng),shadow(im)] if mode=='train' else [im]
 if completed[i]:continue
 pending.extend(views);indices.append(i)
 if len(pending)>=24:flush()
 if i%500==0:print(mode,i,len(rows),round(time.time()-start),flush=True)
flush();arr.flush();cap.release();print('DONE',mode,time.time()-start,flush=True)
