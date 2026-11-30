from pathlib import Path
import sys,json,hashlib,shutil,os
import torch
from torch import nn
from torch.nn import functional as F
REPO=Path(__file__).resolve().parents[2];R=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));W=R.parent;O=R/'robust_day2';sys.path[:0]=[str(Path(__file__).resolve().parent),str(W/'depth_anything_v2_official'),str(REPO/'src')]
from train_spatial import SpatialCurbResidual
from depth_anything_v2.dinov2 import DINOv2
class CurbEncoder(nn.Module):
 def __init__(self,encoder):super().__init__();self.encoder=encoder
 def forward(self,x):return F.adaptive_avg_pool2d(self.encoder.get_intermediate_layers(x,[11],reshape=True)[0],(14,20))
if __name__=='__main__':
 torch.set_num_threads(4);torch.manual_seed(20261203);name=sys.argv[1] if len(sys.argv)>1 else 'dino_balanced';ck=torch.load(O/f'{name}.pt',weights_only=False,map_location='cpu');base=torch.load(O/f"{ck['base']}.pt",weights_only=False,map_location='cpu');out=O/'spatial_weights';out.mkdir(exist_ok=True)
 for p in (REPO/'weights').iterdir():
  if p.is_file() and p.name not in ['concepts.pt','curb.pt','manifest.json','curb_encoder.pt','curb_spatial.pt']:shutil.copy2(p,out/p.name)
 for name,key in [('concepts.pt','model'),('curb.pt','curb')]:torch.save(dict(format_version=1,state=base[key]),out/name)
 dino=DINOv2(model_name='vits');s=torch.load(W/'depth_anything_v2_official/metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vits.pth',weights_only=True,map_location='cpu');dino.load_state_dict({k[len('pretrained.'):]:v for k,v in s.items() if k.startswith('pretrained.')});encoder=CurbEncoder(dino).eval();head=SpatialCurbResidual(768).eval();head.load_state_dict(ck['spatial']);image=torch.randn(2,3,224,322);traced_encoder=torch.jit.trace(encoder,image,check_trace=False);traced_encoder.save(str(out/'curb_encoder.pt'));maps=torch.randn(1,2,384,14,20);traced_head=torch.jit.trace(head,maps);traced_head.save(str(out/'curb_spatial.pt'))
 for _ in range(3):
  x=torch.randn_like(image);a,b=encoder(x),traced_encoder(x);error=float((a-b).abs().max());print('TRACE_MAX_ERROR',error,flush=True);assert torch.allclose(a,b,atol=5e-4,rtol=1e-4)
 manifest=json.loads((O/'anchor_a855/manifest.json').read_text());manifest['files']={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.glob('*.pt')};manifest['spatial_curb']=dict(feature_source='depth_anything_v2_vits',encoder='Frozen metric Depth Anything V2 ViT-S/DINOv2 encoder, no depth decoder',input_size=[322,224],views=['full','ground_from_40pct_height'],feature_size=[2,384,14,20],feature_precision='float16 cache; float32 learned head',head_parameters=sum(q.numel() for q in head.parameters()),supervision='Final STOP/GO through unchanged fuzzy rules; existing white-line negatives; no new manual curb concepts',curb_fusion='Spatial head replaces only at_curb; other atoms retain the held-out combined_seed2 base',validation_clips_excluded=[k for k in ck['selected']['groups'] if k not in ['102202','104953']],Day2_GO_training_samples=len(ck['GO_train_indices']),config=ck['config'],selected=ck['selected'],validation_scope='Development selection, six STOP clips and adjacent GO buffers excluded; GO denominators differ from prior all-GO audit. No full-data refit.');manifest['training_update']={'method':'Spatial curb concept learning; see spatial_curb metadata and docs/SPATIAL_CURB.md','full_data_refit':False};(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('EXPORTED',out,flush=True)
