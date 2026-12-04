"""Train the spatial curb atom on clean+blur views through unchanged STOP/GO logic."""
from pathlib import Path
import argparse,collections,json,sys,time
import numpy as np,torch
from torch.nn import functional as F
from train_spatial import SpatialCurbResidual
from blur_augment import teacher_consistency
REPO=Path(__file__).resolve().parents[2];ROOT=REPO.parent;DATA=ROOT/'passing_robot_prototype';OLD=DATA/'robust_day2';OUT=DATA/'blur_robustness_20261204';sys.path[:0]=[str(REPO/'src'),str(REPO/'experiments/day2_robustness')]
from nesy_stop_go.features import Perception
from train import pooled
from helpers import curb_forward_from_pooled,forward_all
CONDITIONS=['clean','gaussian5','vertical9','vertical21','diagonal13']

def predict(base,logit,red,green):
 c=logit.sigmoid();rel,wl,cr=base[:,1:4].unbind(1)
 return c,1-(1-red*rel*c)*(1-c*(1-green*rel))*(1-wl*cr)

def prepare(ck,cache,ev):
 path=OUT/'frozen_training.pt'
 if path.exists():return torch.load(path,weights_only=False,map_location='cpu')
 ix=ck['train_source_indices'];gi=ck['GO_train_indices'];items=[cache[i] for i in ix];p=Perception(REPO/'weights',device='cuda',verify=True,signal_tiles=True);base=torch.load(OLD/'combined_seed2.pt',weights_only=False,map_location='cpu');p.model.load_state_dict(base['model']);p.curb.load_state_dict(base['curb']);p.model.eval();p.curb.eval();lm=np.load(OLD/'layer3_combined.npy',mmap_mode='r');allbases=[]
 for k,key in enumerate(['o','a','s']):
  batches=[]
  with torch.inference_mode():
   for j in range(0,len(items),128):
    rr=items[j:j+128];maps=torch.tensor(np.array(lm[ix[j:j+128],k]),device='cuda');pf=pooled(p.curb,maps);cf,cp=curb_forward_from_pooled(p.curb,pf[:,0],pf[:,1]);v=torch.stack([r[key][0] for r in rr]).cuda();su=torch.stack([r[key][3] for r in rr]).cuda();hs,red,green=[torch.tensor([r[x] for r in rr],device='cuda') for x in ['has_sig','sig_red','sig_green']];b=forward_all(p.model,v,cf,cp,su,hs,torch.zeros_like(hs),red,green);batches.append(torch.stack(b,1).cpu())
  allbases.append(torch.cat(batches));print('PREPARED_BASE',k,flush=True)
 eb=torch.tensor(np.load(OLD/'dino_balanced_predictions.npy'))
 for i in gi:items.append(dict(cat='Day2_GO:'+ev[i]['clip'],y_st=0.,is_wl_only=0.,sig_red=ev[i]['sig_red'],sig_green=ev[i]['sig_green']))
 allbases=[torch.cat([b,eb[gi]]) for b in allbases];counts=collections.Counter(r['cat'] for r in items);weights=torch.tensor([(3. if r['cat'].startswith('new_') else .5 if r['cat'].startswith('Day2_GO') else .3)/counts[r['cat']]**.75 for r in items]);weights/=weights.mean();result={'base':allbases,'eval_base':eb,'weights':weights,'labels':torch.tensor([r['y_st'] for r in items]),'white':torch.tensor([bool(r['is_wl_only']) for r in items]),'red':torch.tensor([r['sig_red'] for r in items]),'green':torch.tensor([r['sig_green'] for r in items])};torch.save(result,path);return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--epochs',type=int,default=15);ap.add_argument('--lr',type=float,default=.00008);ap.add_argument('--blur-kd',type=float,default=2.);ap.add_argument('--clean-kd',type=float,default=1.);ap.add_argument('--seed',type=int,default=20261204);ap.add_argument('--prepare-only',action='store_true');a=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);start=time.time();ck=torch.load(OLD/'dino_balanced.pt',weights_only=False,map_location='cpu');meta=json.loads((OUT/'train_manifest.json').read_text());assert meta['source_indices']==ck['train_source_indices'] and meta['GO_train_indices']==ck['GO_train_indices'];assert not set(ck['GO_train_indices'])&set(ck['evaluation_indices']);cache=torch.load(OLD/'combined_cache.pt',weights_only=False,map_location='cpu');ev=torch.load(OLD/'eval_features.pt',weights_only=False,map_location='cpu');data=prepare(ck,cache,ev)
 if a.prepare_only:return
 del cache
 ix=ck['train_source_indices'];gi=ck['GO_train_indices'];ei=ck['evaluation_indices'];dm=np.load(OLD/'dino_train.npy',mmap_mode='r');de=np.load(OLD/'dino_eval.npy',mmap_mode='r');cm=torch.tensor(np.concatenate([np.array(dm[ix]),np.repeat(np.array(de[gi,None]),3,axis=1)]),device='cuda');bm=torch.tensor(np.array(np.load(OUT/'train_blur.npy',mmap_mode='r')),device='cuda');em=torch.tensor(np.array(de),device='cuda');be=torch.tensor(np.array(np.load(OUT/'eval_blur.npy',mmap_mode='r')),device='cuda');bases=[b.cuda() for b in data['base']];eb=data['eval_base'].cuda();w=data['weights'].cuda();y=data['labels'].cuda();white=data['white'].cuda();red=data['red'].cuda();green=data['green'].cuda();er=torch.tensor([r['sig_red'] for r in ev],device='cuda');eg=torch.tensor([r['sig_green'] for r in ev],device='cuda');model=SpatialCurbResidual(768).cuda();model.load_state_dict(ck['spatial']);model.eval();teachers=[]
 with torch.inference_mode():
  for k in range(3):teachers.append(torch.cat([model(cm[j:j+128,k]) for j in range(0,len(y),128)]).clone())
 groups={name:[i for i in ei if ev[i]['clip']==name] for name in sorted({ev[i]['clip'] for i in ei})};baseline=None
 def evaluate():
  model.eval();result={};predictions={}
  with torch.inference_mode():
   for k,name in enumerate(CONDITIONS):
    maps=em if k==0 else be[:,k-1];logits=torch.cat([model(maps[j:j+128]) for j in range(0,len(ev),128)]);curb,stop=predict(eb,logits,er,eg);arr=stop.cpu().numpy();gg={}
    for group,ids in groups.items():
     z=arr[ids];label=bool(ev[ids[0]]['label']);gg[group]={'n':len(ids),'correct':int(((z>=.5)==label).sum()),'mean_stop':float(z.mean())}
    stopids=[i for i in ei if ev[i]['label']];goids=[i for i in ei if not ev[i]['label']];result[name]={'groups':gg,'STOP_correct':int((arr[stopids]>=.5).sum()),'STOP_n':len(stopids),'GO_correct':int((arr[goids]<.5).sum()),'GO_n':len(goids)};predictions[name]=np.stack([curb.cpu().numpy(),arr],1)
  clean=result['clean']['groups'];lost=0 if baseline is None else sum(max(0,baseline[k]['correct']-v['correct']) for k,v in clean.items());robust=float(np.mean([.5*(v['STOP_correct']/v['STOP_n']+v['GO_correct']/v['GO_n']) for name,v in result.items() if name!='clean']));return {'conditions':result,'clean_lost_frames':lost,'clean_gate_pass':lost==0,'robust_balanced_accuracy':robust},predictions
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs);history=[];best=-1.;best_gated=-1.
 for epoch in range(a.epochs+1):
  total=0.
  if epoch:
   model.train();order=torch.randperm(len(y),device='cuda')
   for j in range(0,len(y),48):
    ids=order[j:j+48];loss=0.;clean_logit=None
    for k in range(5):
     original=k<3;maps=cm[ids,k] if original else bm[ids,k-3];base=bases[k] if original else bases[0];logit=model(maps);c,st=predict(base[ids],logit,red[ids],green[ids]);focal=1+1.5*(y[ids]-st.detach()).abs();loss+=(F.binary_cross_entropy(st.clamp(1e-5,1-1e-5),y[ids],reduction='none')*w[ids]*focal).mean()/5;loss+=.003*logit.square().mean()/5;target=teachers[k if original else 0][ids];loss+=(a.clean_kd if original else a.blur_kd)*teacher_consistency(logit,target,w[ids])/5
     if white[ids].any():loss+=.3*F.binary_cross_entropy(c[white[ids]].clamp(1e-5,1-1e-5),torch.zeros_like(c[white[ids]]))/5
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach())
   sched.step()
  metrics,preds=evaluate()
  if baseline is None:baseline=metrics['conditions']['clean']['groups']
  metrics.update(epoch=epoch,loss=total,elapsed_s=time.time()-start);history.append(metrics);summary={'epoch':epoch,'clean_lost':metrics['clean_lost_frames'],'robust_balanced':metrics['robust_balanced_accuracy'],'conditions':{k:[v['STOP_correct'],v['GO_correct']] for k,v in metrics['conditions'].items()}};print(a.name,json.dumps(summary),flush=True)
  gated=metrics['clean_gate_pass'] and metrics['robust_balanced_accuracy']>best_gated
  improved=metrics['robust_balanced_accuracy']>best
  if gated or improved:
   snapshot={**ck,'spatial':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'blur_config':vars(a),'blur_selected':metrics,'baseline_clean':baseline,'blur_training_items':len(y)}
   if improved:best=metrics['robust_balanced_accuracy'];torch.save(snapshot,OUT/f'{a.name}_best.pt')
   if gated:best_gated=metrics['robust_balanced_accuracy'];torch.save(snapshot,OUT/f'{a.name}_gated.pt');np.savez(OUT/f'{a.name}_gated_predictions.npz',**preds)
  (OUT/f'{a.name}_history.json').write_text(json.dumps(history,indent=2))
 print('TRAINING_COMPLETE',a.name,'best gated',best_gated,flush=True)
if __name__=='__main__':main()
