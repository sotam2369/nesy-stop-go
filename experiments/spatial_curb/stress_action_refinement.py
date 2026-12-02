from pathlib import Path
import torch,cv2,numpy as np,json,sys,os
REPO=Path(__file__).resolve().parents[2];DATA=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));O=DATA/'robust_day2';ROOT=DATA.parent;sys.path[:0]=[str(REPO/'src'),str(REPO/'experiments/spatial_curb')]
from nesy_stop_go.features import Perception
from nesy_stop_go.policy import score_probabilities
from train_spatial import SpatialCurbResidual
torch.set_num_threads(4);cv2.setNumThreads(0);p=Perception(REPO/'weights',device='cuda',verify=True,signal_tiles=True);ck=torch.load(O/'action_blend_0.25.pt',weights_only=False);head=SpatialCurbResidual(768).cuda().eval();head.load_state_dict(ck['spatial']);features=[]
class Capture(torch.nn.Module):
 def __init__(self,old):super().__init__();self.old=old
 def forward(self,x):features.append(x.detach());return self.old(x)
p.curb_spatial_head=Capture(p.curb_spatial_head);ev=torch.load(O/'eval_features.pt',weights_only=False);items=[]
for clip in ['09-22m05s-22m09s','104953-07-09m13s-09m15s','102202','104953']:
 ix=[i for i in ck['evaluation_indices'] if ev[i]['clip']==clip];ix=ix if ev[ix[0]]['label'] else ix[::max(1,len(ix)//30)][:30];items.extend(ev[i] for i in ix)
stats={};cap=None;video=None
for i,r in enumerate(items):
 if r['video']!=video:
  if cap:cap.release()
  video=r['video'];cap=cv2.VideoCapture(video)
 cap.set(1,r['frame']);ok,im=cap.read();assert ok
 conditions={'clean':im,'dark_gamma':np.clip(255*(im.astype(np.float32)/255)**1.35*.8,0,255).astype(np.uint8),'bright_gamma':np.clip(255*(im.astype(np.float32)/255)**.75,0,255).astype(np.uint8)}
 for condition,img in conditions.items():
  features.clear()
  with torch.inference_mode():c,_,_=p(img);new=dict(c);new['at_curb']=torch.sigmoid(head(features[0])).item()
  for name,cs in [('baseline',c),('refined',new)]:
   z=score_probabilities(cs)['stop'];key=f'{r["clip"]}:{condition}:{name}';stats.setdefault(key,[]).append({'stop':z,'correct':(z>=.5)==bool(r['label'])})
 if i%30==0:print('STRESS',i,flush=True)
cap.release();out={'candidate':'action_blend_0.25','scope':'Fixed clean/dark/bright checks on two STOP clips and 60 sampled unused assumed-GO frames; repeated development data, not fresh recordings. No training or checkpoint selection on altered frames.','groups':{k:{'n':len(v),'correct':sum(r['correct'] for r in v),'mean_stop':float(np.mean([r['stop'] for r in v]))} for k,v in stats.items()}};(O/'action_stress_report.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
