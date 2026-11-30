"""Train only on the manifest's train indices; evaluation clips never enter gradients."""
from pathlib import Path
import sys,json,copy,collections,argparse,time,os
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
REPO=Path(__file__).resolve().parents[2];R=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));O=R/'robust_day2';sys.path.insert(0,str(REPO/'src'))
from nesy_stop_go.features import Perception
from helpers import forward_all,curb_forward_from_pooled,VAL_CLIPS

def pooled(curb,x,amp=False):
 n=x.shape[0]
 with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
  y=x.float().reshape(-1,*x.shape[-3:])
  if y.shape[1]==128:y=curb.encoder.layer3(y)
  y=curb.encoder.layer4(y);p=F.adaptive_avg_pool2d(y,(2,3)).flatten(1)
 return p.float().reshape(n,2,3072)

def eval_model(model,curb,maps,items):
 model.eval();curb.eval();c=[]
 with torch.inference_mode():
  for i in range(0,len(items),128):
   rr=items[i:i+128];p=pooled(curb,maps[i:i+128]);cf,cp=curb_forward_from_pooled(curb,p[:,0],p[:,1]);v=torch.stack([r['v'] for r in rr]).cuda();sm=torch.stack([r['summary'] for r in rr]).cuda();sc=[torch.tensor([r[k] for r in rr],device='cuda') for k in ['has_sig','sig_red','sig_green']];a=forward_all(model,v,cf,cp,sm,sc[0],torch.zeros(len(rr),device='cuda'),sc[1],sc[2]);c.append(torch.stack(a,1).cpu().numpy())
 pred=np.concatenate(c);groups={}
 for key in sorted({r['clip'] for r in items}):
  ix=[i for i,r in enumerate(items) if r['clip']==key];y=items[ix[0]]['label'];z=pred[ix];groups[key]=dict(n=len(ix),correct=int(((z[:,4]>=.5)==bool(y)).sum()),accuracy=float(((z[:,4]>=.5)==bool(y)).mean()),mean_stop=float(z[:,4].mean()),mean_curb=float(z[:,0].mean()),mean_relevance=float(z[:,1].mean()),mean_white_line=float(z[:,2].mean()),mean_crossing=float(z[:,3].mean()))
 stop=[v['accuracy'] for k,v in groups.items() if k not in ['102202','104953']];go=[groups[k]['accuracy'] for k in ['102202','104953']];score=float(np.mean(stop)+.1*min(stop)+.01*np.mean(go)-20*max(0,.98-min(go)))
 return dict(groups=groups,macro_stop=float(np.mean(stop)),minimum_stop=min(stop),minimum_GO=min(go),selection_score=score),pred

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--name',default='layer4_01');ap.add_argument('--epochs',type=int,default=40);ap.add_argument('--encoder-lr',type=float,default=3e-5);ap.add_argument('--head-lr',type=float,default=1e-4);ap.add_argument('--l2sp',type=float,default=.2);ap.add_argument('--seed',type=int,default=20261201);ap.add_argument('--init',default='baseline_heads');ap.add_argument('--new-weight',type=float,default=2.);ap.add_argument('--stop-weight',type=float,default=1.5);ap.add_argument('--ema',type=float,default=0.);ap.add_argument('--visual-drop',type=float,default=0.);ap.add_argument('--contrastive',type=float,default=0.);ap.add_argument('--freeze-fusion',action='store_true');ap.add_argument('--cache-name',default='all_data_cache.pt');ap.add_argument('--train-map');ap.add_argument('--eval-map');ap.add_argument('--train-layer3',action='store_true');ap.add_argument('--map-suffix',default='');ap.add_argument('--full',action='store_true');ap.add_argument('--schedule-epochs',type=int);a=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);start=time.time();cache=torch.load((R/a.cache_name if a.cache_name=='all_data_cache.pt' else O/a.cache_name),map_location='cpu',weights_only=False);excluded={Path(n).stem for n in VAL_CLIPS};ix=[i for i,r in enumerate(cache) if a.full or not(r['cat'].startswith('new_') and r['cat'].split(':',1)[1] in excluded)];items=[cache[i] for i in ix];print('TRAIN',len(ix),'held_out',len(cache)-len(ix),flush=True)
 maps=torch.tensor(np.array(np.load(O/(a.train_map or f'layer3_train{a.map_suffix}.npy'),mmap_mode='r')[ix]),device='cuda');evmaps=torch.tensor(np.array(np.load(O/(a.eval_map or f'layer3_eval{a.map_suffix}.npy'),mmap_mode='r')),device='cuda');evitems=torch.load(O/'eval_features.pt',map_location='cpu',weights_only=False);p=Perception(REPO/'weights',device='cuda',verify=True,signal_tiles=True);base=torch.load(O/f'{a.init}.pt',map_location='cpu',weights_only=False);p.model.load_state_dict(base['model']);p.curb.load_state_dict(base['curb']);model,curb=p.model,p.curb
 tr=[]
 for key in (['o','a','s'] if 's' in items[0] else ['o','a']):
  tr.append([torch.stack([r[key][j] for r in items]).cuda() for j in range(4)])
 scalars={k:torch.tensor([r[k] for r in items],device='cuda') for k in ['has_sig','obs','sig_red','sig_green','y_st','y_wl','y_cr','has_concept_lbl','is_wl_only']};counts=collections.Counter(r['cat'] for r in items);sw=np.array([(a.new_weight if r['cat'].startswith('new_') else a.stop_weight if 'STOP' in r['cat'] else 1.)/counts[r['cat']]**.75 for r in items],np.float32);sw=torch.tensor(sw/sw.mean(),device='cuda')
 for mod in [model,curb]:
  for q in mod.parameters():q.requires_grad_(False)
 def visual_dropout(module,args):
  if module.training and a.visual_drop:
   x=args[0];keep=(torch.rand(len(x),1,device=x.device)>=a.visual_drop).to(x.dtype);return (torch.cat([x[:,:1656]*keep,x[:,1656:]],1),)
 model.curb.register_forward_pre_hook(visual_dropout)
 heads=[curb.project,curb.head,curb.approach_guard]+([] if a.freeze_fusion else [model.curb,model.white_line_head,model.looking_at_crossing])
 for mod in heads:
  for q in mod.parameters():q.requires_grad_(True)
 enc=[]
 for name,q in curb.encoder.named_parameters():
  if q.ndim>1 and (name.startswith('layer4.') or (a.train_layer3 and name.startswith('layer3.'))):q.requires_grad_(True);enc.append(q)
 ema_params=[q for q in list(model.parameters())+list(curb.parameters()) if q.requires_grad];ema_values=[q.detach().clone() for q in ema_params]
 anchor=[q.detach().clone() for q in enc];opt=torch.optim.AdamW([{'params':enc,'lr':a.encoder_lr},{'params':[q for h in heads for q in h.parameters()],'lr':a.head_lr}],weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.schedule_epochs or a.epochs);history=[];best=None
 baseline,pre=eval_model(model,curb,evmaps,evitems);(O/f'{a.name}_baseline_eval.json').write_text(json.dumps(baseline,indent=2));print('BASELINE',json.dumps(baseline),flush=True)
 for epoch in range(a.epochs+1):
  if epoch:
   model.eval();curb.eval()
   for h in heads:h.train()
   total=0.;perm=torch.randperm(len(items),device='cuda')
   for st in range(0,len(items),32):
    jj=perm[st:st+32];out=[];feature_pairs=[]
    for k in range(len(tr)):
     pf=pooled(curb,maps[jj,k],amp=True);cf,cp=curb_forward_from_pooled(curb,pf[:,0],pf[:,1]);feature_pairs.append(cf[:,:192]);out.append(forward_all(model,tr[k][0][jj],cf,cp,tr[k][3][jj],scalars['has_sig'][jj],scalars['obs'][jj],scalars['sig_red'][jj],scalars['sig_green'][jj]))
    loss=0.;known=scalars['has_concept_lbl'][jj]>.5;white=scalars['is_wl_only'][jj]>.5
    for vals in out:
     c,rel,wl,cr,stop=vals;y=scalars['y_st'][jj];w=sw[jj];focal=1+1.5*(y-stop.detach()).abs();loss+=(1/len(tr))*(F.binary_cross_entropy(stop.clamp(1e-4,1-1e-4),y,reduction='none')*w*focal).mean()
     if known.any():loss+=(.8/len(tr))*(F.binary_cross_entropy(wl[known].clamp(1e-4,1-1e-4),scalars['y_wl'][jj][known],weight=w[known])+F.binary_cross_entropy(cr[known].clamp(1e-4,1-1e-4),scalars['y_cr'][jj][known],weight=w[known]))
     if white.any():loss+=(1.5/len(tr))*F.binary_cross_entropy(c[white].clamp(1e-4,1-1e-4),torch.zeros_like(c[white]))
    cons=sum(F.mse_loss(torch.logit(out[0][k].clamp(1e-4,1-1e-4)),torch.logit(out[j][k].clamp(1e-4,1-1e-4))) for j in range(1,len(out)) for k in [0,2,3])/(len(out)-1);sp=sum((q-z).square().mean()/(z.square().mean()+1e-6) for q,z in zip(enc,anchor))/len(enc);loss+=.25*cons+a.l2sp*sp
    if a.contrastive:
     yy=scalars['y_st'][jj];use=(~white)&((yy>.9)|((yy<.1)&(scalars['has_sig'][jj]<.5)))
     if use.sum()>1:
      emb=F.normalize(torch.cat([q[use] for q in feature_pairs]),dim=1);labels=torch.cat([(yy[use]>.5).long()]*2);sim=emb@emb.T/.2;eye=torch.eye(len(emb),device='cuda',dtype=torch.bool);logp=sim-sim.masked_fill(eye,-1e4).logsumexp(1,keepdim=True);positive=(labels[:,None]==labels[None,:])&~eye;count=positive.sum(1);contrast=-(logp*positive).sum(1)/count.clamp(min=1);loss+=a.contrastive*contrast[count>0].mean()
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad]+[q for q in curb.parameters() if q.requires_grad],3);opt.step();total+=float(loss.detach())
    if a.ema:
     with torch.no_grad():
      for avg,q in zip(ema_values,ema_params):avg.mul_(a.ema).add_(q,alpha=1-a.ema)
   schedule.step()
  if epoch%5==0 or epoch==a.epochs:
   raw_values=[q.detach().clone() for q in ema_params] if a.ema else None
   if a.ema:
    with torch.no_grad():
     for q,avg in zip(ema_params,ema_values):q.copy_(avg)
   metric,pr=eval_model(model,curb,evmaps,evitems);metric.update(epoch=epoch,loss=total if epoch else None,elapsed_s=time.time()-start);history.append(metric);print(a.name,json.dumps(metric),flush=True)
   if (a.full and epoch==a.epochs) or (not a.full and (best is None or metric['selection_score']>best['selection_score'])):
    best=metric;torch.save(dict(model={k:v.cpu() for k,v in model.state_dict().items()},curb={k:v.cpu() for k,v in curb.state_dict().items()},config=vars(a),selected=metric,baseline=baseline,full_training=a.full),O/f'{a.name}.pt');np.save(O/f'{a.name}_predictions.npy',pr)
   (O/f'{a.name}_history.json').write_text(json.dumps(history,indent=2))
   if a.ema:
    with torch.no_grad():
     for q,raw in zip(ema_params,raw_values):q.copy_(raw)
 print('SELECTED',a.name,json.dumps(best),flush=True)
if __name__=='__main__':main()
