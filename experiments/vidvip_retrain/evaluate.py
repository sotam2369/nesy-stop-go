from pathlib import Path
import argparse,json,sys,torch,numpy as np,time,os
from ultralytics import YOLO
REPO=Path(__file__).resolve().parents[2];ROOT=Path(os.environ.get('NESY_WORKSPACE',REPO.parent));DATA=Path(os.environ.get('VIDVIP_ROOT',ROOT/'vidvip/yolo'));OUT=Path(os.environ.get('VIDVIP_RETRAIN_OUTPUT',ROOT/'passing_robot_prototype/vidvip_retrain_20261201'))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--weights',type=Path,required=True);ap.add_argument('--name',required=True);args=ap.parse_args();torch.set_num_threads(4);model=YOLO(str(args.weights));start=time.time();r=model.val(data=str(DATA/'vidvip.yaml'),imgsz=960,batch=32,device=0,workers=4,max_det=1000,conf=.001,plots=False,verbose=False,project=str(OUT),name=f'{args.name}_operating_validation',exist_ok=True);box=r.box;rows=[]
 for i,cid in enumerate(box.ap_class_index):
  points={}
  for threshold in [.02,.05,.10,.15,.30,.50]:points[str(threshold)]={'precision':float(np.interp(threshold,box.px,box.p_curve[i])),'recall':float(np.interp(threshold,box.px,box.r_curve[i]))}
  rows.append({'class_id':int(cid),'name':r.names[int(cid)],'AP50':float(box.ap50[i]),'AP50_95':float(box.ap[i]),'operating_points_IoU50':points})
 report={'weights':str(args.weights),'images':3099,'imgsz':960,'max_det':1000,'selection_split':'VIDVIP val; not independent after repeated model selection','all_classes':{k:float(v) for k,v in r.results_dict.items()},'per_class':rows,'elapsed_s':time.time()-start};(OUT/f'{args.name}_operating_points.json').write_text(json.dumps(report,indent=2));print('OPERATING_VALIDATION_COMPLETE',args.name,flush=True)
