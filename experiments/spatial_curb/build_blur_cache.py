"""Extract frozen runtime-encoder features for label-independent training blur."""
from pathlib import Path
import argparse,json,sys,os,time,hashlib
import numpy as np,cv2,torch
from blur_augment import training_blurs,evaluation_blurs
REPO=Path(__file__).resolve().parents[2];ROOT=REPO.parent;DATA=ROOT/'passing_robot_prototype';OLD=DATA/'robust_day2';OUT=DATA/'blur_robustness_20261204'
a=argparse.ArgumentParser();a.add_argument('--split',choices=['train','eval'],required=True);args=a.parse_args();torch.set_num_threads(4);cv2.setNumThreads(2);OUT.mkdir(exist_ok=True);ck=torch.load(OLD/'dino_balanced.pt',weights_only=False,map_location='cpu');original=json.loads((OLD/'source_manifest.json').read_text());ev=torch.load(OLD/'eval_features.pt',weights_only=False,map_location='cpu')
if args.split=='train':
 rows=[dict(original[i],source_index=i) for i in ck['train_source_indices']]+[dict(ev[i],GO_index=i) for i in ck['GO_train_indices']];views=2
else:rows=[dict(r,evaluation_index=i) for i,r in enumerate(ev)];views=4
encoder=torch.jit.load(str(REPO/'weights/curb_encoder.pt'),map_location='cuda').eval();mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None];dest=OUT/f'{args.split}_blur.npy';array=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,shape=(len(rows),views,2,384,14,20));cap=None;video=None;next_frame=0;pending=[];indices=[];start=time.time()
def flush():
 if not pending:return
 x=(torch.tensor(np.stack(pending),device='cuda').float()/255-mean)/std
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):maps=encoder(x)
 array[indices]=maps.cpu().numpy().astype(np.float16).reshape(len(indices),views,2,384,14,20);pending.clear();indices.clear()
for i,r in enumerate(rows):
 if video!=r['video'] or r['frame']<next_frame-1:
  if cap:cap.release()
  video=r['video'];cap=cv2.VideoCapture(video);cap.set(1,r['frame']);next_frame=r['frame']
 while next_frame<=r['frame']:
  ok,image=cap.read();assert ok,(i,video,r['frame']);next_frame+=1
 blurred=training_blurs(image,i) if args.split=='train' else evaluation_blurs(image)
 for im in blurred:
  for v in [im,im[int(.4*im.shape[0]):]]:pending.append(cv2.cvtColor(cv2.resize(v,(322,224)),cv2.COLOR_BGR2RGB).transpose(2,0,1))
 indices.append(i)
 if len(pending)>=32:flush()
 if i%250==0:print(args.split,i,'/',len(rows),'seconds',round(time.time()-start),flush=True)
flush();cap.release();array.flush();meta={'split':args.split,'rows':len(rows),'views':views,'shape':list(array.shape),'source_indices':ck['train_source_indices'] if args.split=='train' else None,'GO_train_indices':ck['GO_train_indices'] if args.split=='train' else None,'encoder_sha256':hashlib.sha256((REPO/'weights/curb_encoder.pt').read_bytes()).hexdigest(),'new_videos_2_used_for_training':False,'train_transforms':'Vertical 5..13px + random-direction 5..15px/Gaussian, both applied to every training item independent of label','eval_transforms':['gaussian5','vertical9','vertical21','diagonal13'],'elapsed_s':time.time()-start};(OUT/f'{args.split}_manifest.json').write_text(json.dumps(meta,indent=2));print('CACHE_COMPLETE',args.split,len(rows),flush=True)
