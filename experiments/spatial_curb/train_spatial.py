"""Ground-layout residual for at_curb; final-action supervision, six clips excluded."""
from pathlib import Path
import argparse,json,sys,time,collections,copy,re,os
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
REPO=Path(__file__).resolve().parents[2];R=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));W=R.parent;O=R/'robust_day2';sys.path[:0]=[str(REPO/'src'),str(REPO/'experiments/day2_robustness')]
from nesy_stop_go.features import Perception
from train import pooled
from helpers import curb_forward_from_pooled,forward_all,VAL_CLIPS
class SpatialCurbResidual(nn.Module):
 def __init__(self, channels=512):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(channels,48,1,bias=False),nn.GroupNorm(8,48),nn.SiLU(),nn.Conv2d(48,32,3,padding=1,bias=False),nn.GroupNorm(8,32),nn.SiLU(),nn.AdaptiveAvgPool2d((4,5)),nn.Flatten(),nn.Linear(640,64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):
  z=x.float().flatten(1,2);return 6*torch.tanh(self.net(z).squeeze(-1)/6)
def action_margin_loss(stop, target, weight, margin=2.2):
 """Only decisive training labels request a confidence margin; uncertain labels do not."""
 hard=(target<.05)|(target>.95)
 if not hard.any():return stop.sum()*0.
 signed=(2*target[hard]-1)*torch.logit(stop[hard].clamp(1e-5,1-1e-5))
 return (F.relu(margin-signed)*weight[hard]).mean()
def go_partition(r):
 t=r['time_s'];phase=t%60;return 'train' if int(t//60)%2==0 and 10<=phase<50 else 'buffer' if int(t//60)%2==0 and 5<=phase<55 else 'eval'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--action-margin-weight',type=float,default=0.);ap.add_argument('--name',default='spatial01');ap.add_argument('--epochs',type=int,default=35);ap.add_argument('--lr',type=float,default=.0004);ap.add_argument('--seed',type=int,default=20261203);ap.add_argument('--old-weight',type=float,default=.3);ap.add_argument('--go-weight',type=float,default=2.);ap.add_argument('--init',default='combined_seed2');ap.add_argument('--no-day2-go',action='store_true');ap.add_argument('--standalone',action='store_true');ap.add_argument('--dino',action='store_true');ap.add_argument('--safe-go',action='store_true');ap.add_argument('--teacher');ap.add_argument('--student-init');ap.add_argument('--kd-weight',type=float,default=1.);ap.add_argument('--schedule-epochs',type=int);ap.add_argument('--minimum-go',type=float,default=.98);ap.add_argument('--all-data',action='store_true');a=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);start=time.time();cache=torch.load(O/'combined_cache.pt',weights_only=False);ev=torch.load(O/'eval_features.pt',weights_only=False);excluded=set() if a.all_data else {Path(x).stem for x in VAL_CLIPS};ix=[i for i,r in enumerate(cache) if not(r['cat'].startswith('new_') and r['cat'].split(':',1)[1] in excluded) and not r['cat'].startswith('isobe_IGNORE')];items=[cache[i] for i in ix];maps=torch.tensor(np.array(np.load(O/'layer3_combined.npy',mmap_mode='r')[ix]),device='cuda');em=torch.tensor(np.array(np.load(O/'layer3_eval.npy',mmap_mode='r')),device='cuda');p=Perception(REPO/'weights',device='cuda',verify=True,signal_tiles=True);ck=torch.load(O/f'{a.init}.pt',weights_only=False,map_location='cpu');p.model.load_state_dict(ck['model']);p.curb.load_state_dict(ck['curb']);p.model.eval();p.curb.eval()
 for mod in [p.model,p.curb]:
  for q in mod.parameters():q.requires_grad_(False)
 # Compute exact base curb/action branches once, using the candidate's frozen layer4.
 def frozen(mm,vs,sums,hs,rr,gg):
  rows=[]
  with torch.inference_mode():
   for j in range(0,len(mm),128):
    pf=pooled(p.curb,mm[j:j+128]);cf,cp=curb_forward_from_pooled(p.curb,pf[:,0],pf[:,1]);b=forward_all(p.model,vs[j:j+128],cf,cp,sums[j:j+128],hs[j:j+128],torch.zeros_like(hs[j:j+128]),rr[j:j+128],gg[j:j+128]);rows.append(torch.stack(b,1))
  return torch.cat(rows).clone()
 tr=[]
 for k,key in enumerate(['o','a','s']):
  v=torch.stack([r[key][0] for r in items]).cuda();su=torch.stack([r[key][3] for r in items]).cuda();sc=[torch.tensor([r[x] for r in items],device='cuda') for x in ['has_sig','sig_red','sig_green']];tr.append(frozen(maps[:,k],v,su,*sc))
 vs=torch.stack([r['v'] for r in ev]).cuda();su=torch.stack([r['summary'] for r in ev]).cuda();sc=[torch.tensor([r[x] for r in ev],device='cuda') for x in ['has_sig','sig_red','sig_green']];eb=frozen(em,vs,su,*sc);ei=[i for i,r in enumerate(ev) if r['label'] or go_partition(r)=='eval'];gi=[i for i,r in enumerate(ev) if not r['label'] and go_partition(r)=='train'];print('ROWS',len(items),'Day2 GO train',len(gi),'dev',len(ei),flush=True)
 if a.dino:
  maps=torch.tensor(np.array(np.load(O/'dino_train.npy',mmap_mode='r')[ix]),device='cuda');em=torch.tensor(np.array(np.load(O/'dino_eval.npy',mmap_mode='r')),device='cuda')
 if not a.no_day2_go:
  # Exclude GO near any held-out event, despite an already wider action margin.
  from intervals import intervals
  iv=intervals();gi=[i for i in gi if not any(s-30<=ev[i]['time_s']<e+30 for s,e,name in iv[ev[i]['clip']] if name in VAL_CLIPS)]
  if a.safe_go:gi=[i for i in gi if eb[i,4]<.15]
  addmaps=em[gi,None].expand(-1,3,-1,-1,-1,-1);maps=torch.cat([maps,addmaps]);tr=[torch.cat([b,eb[gi]]) for b in tr]
  for i in gi:items.append(dict(cat='Day2_GO:'+ev[i]['clip'],y_st=0.,is_wl_only=0.,sig_red=ev[i]['sig_red'],sig_green=ev[i]['sig_green']))
 counts=collections.Counter(r['cat'] for r in items);w=torch.tensor([(3. if r['cat'].startswith('new_') else a.go_weight if r['cat'].startswith('Day2_GO') else a.old_weight)/counts[r['cat']]**.75 for r in items],device='cuda');w/=w.mean();y=torch.tensor([r['y_st'] for r in items],device='cuda');white=torch.tensor([bool(r['is_wl_only']) for r in items],device='cuda');reds=torch.tensor([r['sig_red'] for r in items],device='cuda');greens=torch.tensor([r['sig_green'] for r in items],device='cuda');ered=torch.tensor([r['sig_red'] for r in ev],device='cuda');egreen=torch.tensor([r['sig_green'] for r in ev],device='cuda');model=SpatialCurbResidual(768 if a.dino else 512).cuda();
 if a.student_init:model.load_state_dict(torch.load(O/f'{a.student_init}.pt',weights_only=False,map_location='cpu')['spatial'])
 teacher_logits=None
 if a.teacher:
  teacher=SpatialCurbResidual(768).cuda().eval();teacher.load_state_dict(torch.load(O/f'{a.teacher}.pt',weights_only=False,map_location='cpu')['spatial']);dm=np.load(O/'dino_train.npy',mmap_mode='r');de=np.load(O/'dino_eval.npy',mmap_mode='r');outs=[]
  with torch.inference_mode():
   for j in range(0,len(items),64):
    source=[]
    for index in range(j,min(j+64,len(items))):
     source.append(np.array(dm[ix[index]]) if index<len(ix) else np.repeat(np.array(de[gi[index-len(ix)]])[None],3,axis=0))
    z=torch.tensor(np.stack(source),device='cuda');zz=teacher(z.flatten(0,1)).reshape(-1,3);outs.append(zz)
  teacher_logits=torch.cat(outs);del teacher
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.schedule_epochs or a.epochs);history=[];best=None
 def predict(base,d,red,green):
  curb=torch.sigmoid(d if a.standalone else torch.logit(base[:,0].clamp(1e-5,1-1e-5))+d);rel,wl,cr=base[:,1:4].unbind(1);sig=red*rel*curb;cs=curb*(1-green*rel);st=1-(1-sig)*(1-cs)*(1-wl*cr);return curb,st
 def evaluate():
  model.eval()
  with torch.inference_mode():
   delta=torch.cat([model(em[j:j+128]) for j in range(0,len(em),128)]);curb,st=predict(eb,delta,ered,egreen);pr=eb.clone();pr[:,0]=curb;pr[:,4]=st
  arr=pr.cpu().numpy();groups={}
  for name in sorted({ev[i]['clip'] for i in ei}):
   ids=[i for i in ei if ev[i]['clip']==name];label=ev[ids[0]]['label'];z=arr[ids,4];groups[name]=dict(n=len(ids),correct=int(((z>=.5)==bool(label)).sum()),accuracy=float(((z>=.5)==bool(label)).mean()),mean_stop=float(z.mean()),minimum_stop=float(z.min()))
  stops=[v['accuracy'] for k,v in groups.items() if k not in ['102202','104953']];gos=[groups[k]['accuracy'] for k in ['102202','104953']];score=np.mean(stops)+.2*min(stops)+.01*np.mean(gos)-20*max(0,a.minimum_go-min(gos));return dict(groups=groups,score=float(score)),arr
 for epoch in range(a.epochs+1):
  if epoch:
   model.train();total=0.;perm=torch.randperm(len(items),device='cuda')
   for j in range(0,len(items),48):
    jj=perm[j:j+48];ds=[];loss=0.
    for k in range(3):
     delta=model(maps[jj,k]);c,s=predict(tr[k][jj],delta,reds[jj],greens[jj]);focal=1+1.5*(y[jj]-s.detach()).abs();loss+=(F.binary_cross_entropy(s.clamp(1e-5,1-1e-5),y[jj],reduction='none')*w[jj]*focal).mean()/3;loss+=.003*delta.square().mean()/3;ds.append(delta)
     if a.action_margin_weight:loss+=a.action_margin_weight*action_margin_loss(s,y[jj],w[jj])/3
     if teacher_logits is not None:loss+=a.kd_weight*4*F.binary_cross_entropy_with_logits(delta/2,torch.sigmoid(teacher_logits[jj,k]/2))/3
     if white[jj].any():loss+=.3*F.binary_cross_entropy(c[white[jj]].clamp(1e-5,1-1e-5),torch.zeros_like(c[white[jj]]))/3
    loss+=.1*sum(F.mse_loss(ds[0],d) for d in ds[1:])/2;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3);opt.step();total+=float(loss.detach())
   sched.step()
  metrics,pr=evaluate();metrics.update(epoch=epoch,loss=total if epoch else None,elapsed_s=time.time()-start);history.append(metrics);print(a.name,json.dumps(metrics),flush=True)
  if best is None or metrics['score']>best['score']:
   best=metrics;torch.save(dict(spatial=model.cpu().state_dict(),config=vars(a),selected=metrics,base=a.init,GO_train_indices=gi if not a.no_day2_go else [],evaluation_indices=ei,train_source_indices=ix),O/f'{a.name}.pt');model.cuda();np.save(O/f'{a.name}_predictions.npy',pr)
  (O/f'{a.name}_history.json').write_text(json.dumps(history,indent=2))
 print('SELECTED',json.dumps(best),flush=True)
if __name__=='__main__':main()
