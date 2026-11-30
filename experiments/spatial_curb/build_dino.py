from pathlib import Path
import json,sys,time,hashlib,os
import cv2,numpy as np,torch
from torch.nn import functional as F
REPO=Path(__file__).resolve().parents[2];R=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));W=R.parent;O=R/'robust_day2';sys.path[:0]=[str(W/'depth_anything_v2_official'),str(R)]
from depth_anything_v2.dinov2 import DINOv2
from train_augmented_concepts import augment_frame
torch.set_num_threads(4);cv2.setNumThreads(4);torch.manual_seed(20261203)
path=W/'depth_anything_v2_official/metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vits.pth';s=torch.load(path,weights_only=True,map_location='cpu');m=DINOv2(model_name='vits');m.load_state_dict({k[len('pretrained.'):]:v for k,v in s.items() if k.startswith('pretrained.')});m.cuda().eval();mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None];rng=np.random.default_rng(20261129);srng=np.random.default_rng(20261202);start=time.time()
def shadow(im):
 h,w=im.shape[:2];mask=np.zeros((h,w),np.float32)
 for _ in range(int(srng.integers(1,3))):
  cx=srng.uniform(.05,.95)*w;wide=srng.uniform(.2,.55)*w;top=srng.uniform(.48,.7)*h;offset=srng.uniform(-.3,.3)*w;pts=np.array([[cx-wide,h*1.1],[cx+offset-wide*.25,top],[cx+offset+wide*.3,top+srng.uniform(0,.15)*h],[cx+wide,h*1.1]],np.int32);cv2.fillConvexPoly(mask,pts,1.)
 mask=cv2.GaussianBlur(mask,(9,9),0);alpha=float(srng.uniform(.3,.65));return np.clip(im.astype(np.float32)*(1-mask[:,:,None]*(1-alpha))*srng.uniform(.9,1.1),0,255).astype(np.uint8)
for mode in ['train','eval']:
 rows=json.load(open(O/('source_manifest.json' if mode=='train' else 'eval_manifest.json')));nviews=3 if mode=='train' else 1;dest=O/f'dino_{mode}.npy';arr=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,shape=(len(rows),nviews,2,384,14,20) if mode=='train' else (len(rows),2,384,14,20));cap=None;video=None;next_frame=0;pending=[];ids=[]
 def flush():
  if not pending:return
  x=(torch.tensor(np.stack(pending),device='cuda').float()/255-mean)/std
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):z=m.get_intermediate_layers(x,[11],reshape=True)[0];z=F.adaptive_avg_pool2d(z,(14,20))
  arr[ids]=z.cpu().numpy().astype(np.float16).reshape((len(ids),nviews,2,384,14,20) if mode=='train' else (len(ids),2,384,14,20));ids.clear();pending.clear()
 for i,r in enumerate(rows):
  if video!=r['video']:
   if cap:cap.release()
   video=r['video'];cap=cv2.VideoCapture(video);next_frame=0
  while next_frame<=r['frame']:
   ok,im=cap.read();assert ok;next_frame+=1
  views=[im,augment_frame(im,rng),shadow(im)] if mode=='train' else [im]
  for v in views:
   for view in [v,v[int(.4*v.shape[0]):]]:pending.append(cv2.cvtColor(cv2.resize(view,(322,224)),cv2.COLOR_BGR2RGB).transpose(2,0,1))
  ids.append(i)
  if len(pending)>=24:flush()
  if i%500==0:print(mode,i,'/',len(rows),round(time.time()-start),flush=True)
 flush();cap.release();arr.flush();print('DONE',mode,time.time()-start,flush=True)
(O/'dino_manifest.json').write_text(json.dumps(dict(encoder_checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),input_size=[322,224],feature='metric Depth Anything v2 ViT-S DINOv2 last-layer patches; pooled 14x20 full/ground; RGB ImageNet normalization',train_views=['clean','geometric_photo','ground_shadow']),indent=2))
