"""Fixed-image blur intervention on the deployed spatial curb head.

Other atoms are held fixed to isolate the blur-sensitive curb/action branch.
No labels, weights, thresholds or detections are fitted by this diagnostic.
"""
from pathlib import Path
import sys,json,cv2,numpy as np,torch,argparse
REPO=Path(__file__).resolve().parents[2];ROOT=REPO.parent;O=ROOT/'passing_robot_prototype/unseen_recording_audit/new_vids2_audit';ap=argparse.ArgumentParser();ap.add_argument('--weights',type=Path,default=REPO/'weights');ap.add_argument('--out',type=Path,default=O);args=ap.parse_args();O=args.out;O.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(REPO/'src'))
from nesy_stop_go.features import Perception
from nesy_stop_go.policy import score_probabilities
torch.set_num_threads(4);cv2.setNumThreads(0);p=Perception(args.weights,device='cuda',verify=True,signal_tiles=True);manifest=json.loads((ROOT/'passing_robot_prototype/day2_val_videos/new_vids2_export_manifest.json').read_text());results=[];examples=[]
def motion(im,k,vertical=False):
 kernel=np.zeros((k,k),np.float32)
 if vertical:kernel[:,k//2]=1/k
 else:kernel[k//2,:]=1/k
 return cv2.filter2D(im,-1,kernel,borderType=cv2.BORDER_REFLECT_101)
for clipnum,r in enumerate(manifest['clips'],1):
 rows=[json.loads(s) for s in Path(r['predictions']).read_text().splitlines()];rows=[x for x in rows if 'frame_index' in x];peak=int(np.argmax([x['stop'] for x in rows]));selected=[(r['kind'],r['frame']) for r in json.loads((REPO/'docs/BLUR_TEST_SELECTION.json').read_text()) if r['clip']==clipnum];capture=cv2.VideoCapture(r['input'])
 for kind,i in selected:
  capture.set(1,i);ok,im=capture.read();assert ok;row=rows[i];c=row['concepts'];gauss=cv2.GaussianBlur(im,(5,5),1.2);variants={'original':im,'gaussian5':gauss,'motion9_horizontal':motion(im,9),'motion9_vertical':motion(im,9,True),'motion17_horizontal':motion(im,17),'unsharp':cv2.addWeighted(im,1.7,gauss,-.7,0)};pred={}
  for name,image in variants.items():
   ground=image[int(.4*image.shape[0]):]
   with torch.inference_mode():
    pair=p._encode_input([image,ground],(322,224)).to(p.spatial_device)
    with torch.autocast('cuda',dtype=torch.float16):maps=p.curb_encoder(pair)
    curb=torch.sigmoid(p.curb_spatial_head(maps.half().float()[None])).item()
   counter=dict(c);counter['at_curb']=curb;stop=score_probabilities(counter)['stop'];pred[name]={'curb':curb,'stop_fixed_other_atoms':stop}
  # Candidate clean scores may differ; comparisons always use its own clean prediction.
  rec={'clip':clipnum,'file':Path(r['input']).name,'kind':kind,'frame':i,'time_s':row['timestamp_s'],'original_stop':pred['original']['stop_fixed_other_atoms'],'exported_original_stop':row['stop'],'predictions':pred};results.append(rec)
  if kind=='peak_stop':
   key=min(['gaussian5','motion9_horizontal','motion9_vertical','motion17_horizontal'],key=lambda k:pred[k]['stop_fixed_other_atoms']);drop=pred['original']['stop_fixed_other_atoms']-pred[key]['stop_fixed_other_atoms'];examples.append((drop,rec,im,variants[key],key))
 capture.release();print('BLUR_CHECK',clipnum,flush=True)
summary={}
for name in ['gaussian5','motion9_horizontal','motion9_vertical','motion17_horizontal','unsharp']:
 delta=np.array([r['predictions'][name]['stop_fixed_other_atoms']-r['original_stop'] for r in results]);selected=[r for r in results if r['kind']=='peak_stop'];summary[name]={'n':len(results),'mean_stop_change':float(delta.mean()),'mean_absolute_stop_change':float(np.abs(delta).mean()),'max_absolute_stop_change':float(np.abs(delta).max()),'peak_STOP_frames':len(selected),'peak_STOP_to_GO_flips':sum(r['original_stop']>=.5 and r['predictions'][name]['stop_fixed_other_atoms']<.5 for r in selected),'all_threshold_flips':sum((r['original_stop']>=.5)!=(r['predictions'][name]['stop_fixed_other_atoms']>=.5) for r in results)}
report={'scope':'42 fixed frames: first/peak-STOP/last from each of 14 uploaded clips. Same-scene interventions, original non-curb atoms frozen; spatial curb head and derived raw STOP only. No causal proof of original training strategy. Blur can also remove legitimate boundary detail.','weights_sha256':json.loads((args.weights/'manifest.json').read_text())['files']['curb_spatial.pt']['sha256'],'summary':summary,'rows':results};(O/'blur_intervention_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2),flush=True)
for j,(drop,rec,orig,variant,name) in enumerate(sorted(examples,key=lambda r:-r[0])[:4],1):
 pics=[]
 for label,im,score in [('Original',orig,rec['original_stop']),(name,variant,rec['predictions'][name]['stop_fixed_other_atoms'])]:
  x=np.full((400,600,3),22,np.uint8);x[:387]=cv2.resize(im,(600,387));cv2.rectangle(x,(0,0),(600,58),(20,20,20),-1);cv2.putText(x,f'Clip {rec["clip"]} {rec["time_s"]:.1f}s | {label}',(8,24),0,.6,(240,240,240),1);cv2.putText(x,f'STOP {score:.0%}',(8,49),0,.67,(80,220,250),2);pics.append(x)
 cv2.imwrite(str(O/f'blur_example_{j}.jpg'),np.hstack(pics))
