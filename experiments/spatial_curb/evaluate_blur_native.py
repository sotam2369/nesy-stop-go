from pathlib import Path
import sys,json,hashlib,time,argparse
import cv2,torch,numpy as np
ROOT=Path(__file__).resolve().parents[2].parent;OUT=ROOT/'passing_robot_prototype/blur_robustness_20261204';D=ROOT/'passing_robot_prototype/robust_day2';sys.path.insert(0,str(ROOT/'nesy-stop-go/src'))
from nesy_stop_go.features import Perception
from nesy_stop_go.policy import score_probabilities
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--weights',type=Path,required=True);ap.add_argument('--name',required=True);a=ap.parse_args();torch.set_num_threads(4);cv2.setNumThreads(0);p=Perception(a.weights,device='cuda',verify=True,signal_tiles=True);p.warmup();items=torch.load(D/'eval_features.pt',weights_only=False);ck=torch.load(D/'dino_balanced.pt',weights_only=True,map_location='cpu');ii=set(ck['evaluation_indices']);stats={};counts={};rows=[];cap=None;video=None;next_frame=0;start=time.time()
 for i,r in enumerate(items):
  if i not in ii:continue
  if video!=r['video']:
   if cap:cap.release()
   video=r['video'];cap=cv2.VideoCapture(video);next_frame=0
  while next_frame<=r['frame']:
   ok,image=cap.read();assert ok;next_frame+=1
  atoms,_,ds=p(image);s=score_probabilities(atoms);stats.setdefault(r['clip'],[]).append((s['stop']>=.5)==bool(r['label']));cue=[d for d in ds if d['class_id'] in [8,9,10,14,15]];counts.setdefault(r['clip'],[]).append(bool(cue));rows.append(dict(index=i,clip=r['clip'],time_s=r['time_s'],label=r['label'],stop=s['stop'],go=s['go'],concepts=atoms,curb_cue_boxes=cue))
  if i%400==0:print(a.name,'NATIVE',i,round(time.time()-start),flush=True)
 report={'name':a.name,'weights_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.weights.glob('*.pt')},'groups':{k:{'n':len(v),'correct':int(sum(v)),'accuracy':float(np.mean(v)),'frames_with_curb_cues':int(sum(counts[k]))} for k,v in stats.items()},'scope':'Native raw-video evaluation of blur-trained spatial curb head. Other deployed weights unchanged. Six STOP clips excluded from gradients; disjoint GO blocks, assumed GO labels; repeated development validation, not a blind test. Uploaded new_videos_2 clips not used for training.','elapsed_s':time.time()-start};(OUT/f'{a.name}_robot_report.json').write_text(json.dumps(report,indent=2));(OUT/f'{a.name}_robot_predictions.json').write_text(json.dumps(rows));print(json.dumps(report,indent=2),flush=True)
