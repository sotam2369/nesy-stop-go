"""Full VIDVIP continuation from deployed detector; balanced class selection."""
from pathlib import Path
import sys,os,json,hashlib,csv,random,time,argparse
import numpy as np,torch,cv2,yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
REPO=Path(__file__).resolve().parents[2];ROOT=Path(os.environ.get('NESY_WORKSPACE',REPO.parent));DATA=Path(os.environ.get('VIDVIP_ROOT',ROOT/'vidvip/yolo'));OUT=Path(os.environ.get('VIDVIP_RETRAIN_OUTPUT',ROOT/'passing_robot_prototype/vidvip_retrain_20261201'))
CUES=[10,12,13,17,19];SIGNALS=[15,16]
class GroundShadow:
 def __call__(self,labels):
  if random.random()>.35:return labels
  image=labels['img'];h,w=image.shape[:2];mask=np.zeros((h,w),np.float32);cx=random.uniform(.1,.9)*w;wide=random.uniform(.15,.55)*w;offset=random.uniform(-.3,.3)*w;top=random.uniform(.4,.7)*h;points=np.array([[cx-wide,h],[cx+offset-wide*.3,top],[cx+offset+wide*.3,top],[cx+wide,h]],np.int32);cv2.fillConvexPoly(mask,points,1);mask=cv2.GaussianBlur(mask,(9,9),0);alpha=random.uniform(.35,.8);labels['img']=np.clip(image.astype(np.float32)*(1-(1-alpha)*mask[:,:,None]),0,255).astype(np.uint8);return labels
class RandomTile:
 def __call__(self,labels):
  if random.random()>=.5:return labels
  image=labels['img'];h,w=image.shape[:2];tw,th=int(.6*w),int(.6*h);x,y=random.choice([(0,0),(w-tw,0),(0,h-th),(w-tw,h-th)]);instances=labels['instances'];instances.convert_bbox('xyxy');instances.denormalize(w,h);old=instances.bboxes.copy();old_area=(old[:,2]-old[:,0])*(old[:,3]-old[:,1]);instances.add_padding(-x,-y);instances.clip(tw,th);new=instances.bboxes;bw,bh=new[:,2]-new[:,0],new[:,3]-new[:,1];keep=(bw*w/tw>2)&(bh*h/th>2)&((bw*bh)/(old_area+1e-6)>=.3);labels['instances']=instances[keep];labels['instances'].scale(w/tw,h/th);labels['cls']=labels['cls'][keep];labels['img']=cv2.resize(np.ascontiguousarray(image[y:y+th,x:x+tw]),(w,h));labels['ori_shape']=(h,w);labels['resized_shape']=(h,w);labels['ratio_pad']=(1.,1.);return labels
class FullTrainer(DetectionTrainer):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);history=self.save_dir/'selection_history.json'
  if self.resume and history.exists():self.selection_history=json.loads(history.read_text())
 def read_results_csv(self):
  if not self.csv.exists():return {}
  rows=list(csv.DictReader(self.csv.open()));return {k:[float(r[k]) for r in rows] for k in rows[0]} if rows else {}
 def build_dataset(self,*args,**kwargs):
  dataset=super().build_dataset(*args,**kwargs);mode=kwargs.get('mode',args[1] if len(args)>1 else 'train')
  if mode=='train' and os.environ.get('VIDVIP_PROFILE')=='robust':dataset.transforms.transforms.insert(0,GroundShadow())
  if mode=='train' and os.environ.get('VIDVIP_PROFILE')=='tiles':dataset.transforms.transforms.insert(0,RandomTile())
  return dataset
 def validate(self):
  metrics=self.validator(self);metrics.pop('fitness',None);box=self.validator.metrics.box;by={int(k):i for i,k in enumerate(box.ap_class_index)}
  cue=float(np.mean([box.ap[by[k]] for k in CUES]));signal=float(np.mean([box.ap[by[k]] for k in SIGNALS]));overall=float(box.map);fitness=.45*cue+.30*signal+.25*overall;metrics['selection/curb_AP']=cue;metrics['selection/signal_AP']=signal;metrics['selection/balanced_fitness']=fitness
  if self.best_fitness is None or fitness>self.best_fitness:self.best_fitness=fitness
  row={'epoch':int(self.epoch)+1,'fitness':fitness,'curb_mAP50_95':cue,'signal_mAP50_95':signal,'all_mAP50_95':overall,'classes':{self.data['names'][k]:{'AP50':float(box.ap50[by[k]]),'AP50_95':float(box.ap[by[k]]),'precision':float(box.p[by[k]]),'recall':float(box.r[by[k]])} for k in CUES+SIGNALS}}
  history=getattr(self,'selection_history',[]);history.append(row);self.selection_history=history;(self.save_dir/'selection_history.json').write_text(json.dumps(history,indent=2));print('BALANCED_VALIDATION',json.dumps(row),flush=True);return metrics,fitness

def report(result):
 box=result.box;return {'all_classes':{k:float(v) for k,v in result.results_dict.items()},'per_class':[{'class_id':int(cid),'name':result.names[int(cid)],'precision':float(box.p[i]),'recall':float(box.r[i]),'AP50':float(box.ap50[i]),'AP50_95':float(box.ap[i])} for i,cid in enumerate(box.ap_class_index)]}
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--profile',choices=['standard','robust','tiles','baseline'],required=True);ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--batch',type=int,default=64);ap.add_argument('--resume',action='store_true');ap.add_argument('--initial',type=Path);ap.add_argument('--lr',type=float,default=.0003);args=ap.parse_args();torch.set_num_threads(6);cv2.setNumThreads(0);os.environ['VIDVIP_PROFILE']=args.profile;OUT.mkdir(parents=True,exist_ok=True);initial=args.initial or REPO/'weights/detector.pt';data=DATA/'vidvip.yaml';model=YOLO(str(initial))
 if args.profile=='baseline':
  result=model.val(data=str(data),imgsz=960,batch=args.batch,device=0,workers=4,plots=False,verbose=False,project=str(OUT),name='baseline_validation',exist_ok=True);(OUT/'baseline_validation.json').write_text(json.dumps(report(result),indent=2));sys.exit(0)
 d=np.load(DATA/'labels/train.cache',allow_pickle=True).item();valid=np.load(DATA/'labels/val.cache',allow_pickle=True).item();assert len(d['labels'])==24268 and len(valid['labels'])==3099;manifest={'profile':args.profile,'initial_checkpoint':str(initial),'initial_sha256':hashlib.sha256(initial.read_bytes()).hexdigest(),'train_images':24268,'validation_images':3099,'classes':model.names,'sampling':'All valid training images once per full epoch; all 39 class annotations retained','selection':'.45 curb-cue AP50-95 + .30 signal AP50-95 + .25 overall AP50-95; validation only','test_split':'Not used in this continuation; earlier experiments have already inspected VIDVIP test','robot_frames':'None used in detector training or selection','max_epochs':args.epochs,'batch':args.batch,'input_size':960,'learning_rate':args.lr,'pretraining':'Fresh AdamW optimizer; continue deployed weights, no backbone frozen','shadow':args.profile=='robust','tile_augmentation':args.profile=='tiles'};(OUT/f'{args.profile}_manifest.json').write_text(json.dumps(manifest,indent=2))
 start=time.time();
 if args.resume:
  source=OUT/args.profile/'weights/last.pt';model=YOLO(str(source));manifest['resume_checkpoint']=str(source);(OUT/f'{args.profile}_manifest.json').write_text(json.dumps(manifest,indent=2))
 model.train(trainer=FullTrainer,resume=args.resume,data=str(data),imgsz=960,epochs=args.epochs,patience=5,batch=args.batch,nbs=64,device=0,workers=6,freeze=0,optimizer='AdamW',lr0=args.lr,lrf=.05,warmup_epochs=1,warmup_bias_lr=args.lr,weight_decay=.0005,cos_lr=True,mosaic=0.,close_mosaic=0,hsv_h=0.,hsv_s=.35,hsv_v=.45 if args.profile=='robust' else .25,scale=.25 if args.profile=='robust' else .15,translate=.10 if args.profile=='robust' else .05,degrees=5. if args.profile=='robust' else 0.,fliplr=.5,amp=True,plots=False,save=True,save_period=5,project=str(OUT),name=args.profile,exist_ok=False,seed=20261201)
 best=Path(model.trainer.best);trained=YOLO(str(best));result=trained.val(data=str(data),imgsz=960,batch=args.batch,device=0,workers=4,plots=False,verbose=False,project=str(OUT),name=f'{args.profile}_final_validation',exist_ok=True);r=report(result);r.update(checkpoint=str(best),checkpoint_sha256=hashlib.sha256(best.read_bytes()).hexdigest(),epochs_completed=len(model.trainer.selection_history),elapsed_s=time.time()-start);(OUT/f'{args.profile}_report.json').write_text(json.dumps(r,indent=2));print('TRAINING_COMPLETE',args.profile,flush=True)
