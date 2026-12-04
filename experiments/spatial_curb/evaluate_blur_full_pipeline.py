"""End-to-end counterfactual blur checks on uploaded clips, without frozen atoms."""
from pathlib import Path
import sys,json,cv2,numpy as np,torch
from blur_augment import motion_kernel
REPO=Path(__file__).resolve().parents[2];ROOT=REPO.parent;OUT=ROOT/'passing_robot_prototype/blur_robustness_20261204';sys.path.insert(0,str(REPO/'src'))
from nesy_stop_go.features import Perception
from nesy_stop_go.policy import score_probabilities
torch.set_num_threads(4);cv2.setNumThreads(0);models={name:Perception(OUT/f'{bundle}_bundle',device='cuda',verify=True,signal_tiles=True) for name,bundle in [('baseline','baseline'),('candidate','candidate')]}
for p in models.values():p.warmup()
clips=json.loads((ROOT/'passing_robot_prototype/day2_val_videos/new_vids2_export_manifest.json').read_text())['clips'];rows=[]
for index,item in enumerate(clips,1):
 original=[json.loads(s) for s in Path(item['predictions']).read_text().splitlines()];original=[r for r in original if 'frame_index' in r];peak=int(np.argmax([r['stop'] for r in original]));cap=cv2.VideoCapture(item['input'])
 for kind,i in [(r['kind'],r['frame']) for r in json.loads((REPO/'docs/BLUR_TEST_SELECTION.json').read_text()) if r['clip']==index]:
  cap.set(1,i);ok,im=cap.read();assert ok;variants={'clean':im,'gaussian5':cv2.GaussianBlur(im,(5,5),1.2),'vertical9':cv2.filter2D(im,-1,motion_kernel(9,90),borderType=cv2.BORDER_REFLECT_101),'vertical21':cv2.filter2D(im,-1,motion_kernel(21,90),borderType=cv2.BORDER_REFLECT_101),'diagonal13':cv2.filter2D(im,-1,motion_kernel(13,45),borderType=cv2.BORDER_REFLECT_101)};record={'clip':index,'file':Path(item['input']).name,'kind':kind,'frame':i,'models':{}}
  for name,p in models.items():
   record['models'][name]={}
   for condition,img in variants.items():
    cs,e,ds=p(img);z=score_probabilities(cs,e);record['models'][name][condition]={'stop':z['stop'],'concepts':cs,'detections':len(ds)}
  rows.append(record)
 cap.release();print('FULL_PIPELINE',index,flush=True)
summary={}
for model in models:
 summary[model]={}
 for condition in ['gaussian5','vertical9','vertical21','diagonal13']:
  diffs=[r['models'][model][condition]['stop']-r['models'][model]['clean']['stop'] for r in rows];peaks=[r for r in rows if r['kind']=='peak_stop'];summary[model][condition]={'n':len(rows),'mean_absolute_stop_change':float(np.mean(np.abs(diffs))),'peak_STOP_to_GO_flips':sum(r['models'][model]['clean']['stop']>=.5 and r['models'][model][condition]['stop']<.5 for r in peaks),'all_threshold_flips':sum((r['models'][model]['clean']['stop']>=.5)!=(r['models'][model][condition]['stop']>=.5) for r in rows)}
report={'scope':'Full native perception rerun on 42 first/peak/last frames from the 14 uploads and their blurred counterparts. All atoms and detections recomputed; same scene, no ground-truth accuracy claim. No upload frames used for gradients.','summary':summary,'rows':rows};(OUT/'full_pipeline_blur_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2),flush=True)
