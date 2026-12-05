"""Portable architecture for the published checkpoint; no workspace file reads."""

import torch
from torch import nn
from torch.nn import functional as F

CONCEPT_NAMES=['signal_red','signal_green','signal_relevant','at_curb','person_in_path','vehicle_in_path','object_in_path','white_line_visible','looking_at_crossing']

class CompactGeometryDepthStudent(nn.Module):
 """Pruned exact equivalent of the winning geometry-only student."""
 def __init__(self):
  super().__init__();self.cls=nn.Embedding(20,8);self.head=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,2));self.appearance=False
 def forward(self,geometry,crops,classes,scene):
  if geometry.shape[-1]!=8:raise ValueError('Expected eight box values')
  return torch.sigmoid(self.head(torch.cat([geometry.float(),self.cls(classes)],-1)))
 def depth_m(self,prediction):return torch.expm1(prediction[...,0]*4.394449154672439)
 def from_full(self,full):
  self.cls.load_state_dict(full.cls.state_dict());self.head[0].weight.data.copy_(full.head[0].weight.data[:,64:]);self.head[0].bias.data.copy_(full.head[0].bias.data);self.head[3].load_state_dict(full.head[3].state_dict());return self

class RGBResidualObjectDepth(nn.Module):
 def __init__(self):
  super().__init__();self.base=CompactGeometryDepthStudent()
  for p in self.base.parameters():p.requires_grad_(False)
  self.crop=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,24),nn.GELU());self.scene=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,24),nn.GELU());self.head=nn.Sequential(nn.Linear(56,48),nn.GELU(),nn.Dropout(.25),nn.Linear(48,2));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,g,crops,classes,scene):
  if g.shape[-1]!=8:raise ValueError('Expected image-space geometry only')
  baseline=self.base(g,crops,classes,scene);p=self.crop(crops.float())*((classes<=7)|(classes==12)|(classes==13))[...,None];s=self.scene(scene.float())
  if s.ndim<g.ndim:s=s.unsqueeze(-2).expand(*g.shape[:-1],s.shape[-1])
  if self.training:s=s*(torch.rand_like(s[...,:1])>.25)
  residual=.15*torch.tanh(self.head(torch.cat([p,s,g.float()],-1)));return (baseline+residual).clamp(.001,.999)
 def depth_m(self,p):return torch.expm1(p[...,0]*4.394449154672439)

class ScaleAlignedRGBDepth(nn.Module):
 def __init__(self,scale=1.):
  super().__init__();self.student=RGBResidualObjectDepth();self.register_buffer('metric_scale',torch.tensor(float(scale)))
 def forward(self,g,crops,classes,scene):
  p=self.student(g,crops,classes,scene);metres=torch.expm1(p[...,0]*4.394449154672439)*self.metric_scale;log_depth=torch.log1p(metres)/4.394449154672439;return torch.stack([log_depth,p[...,1]],-1)
 def depth_m(self,p):return torch.expm1(p[...,0]*4.394449154672439)

class PathParameters(nn.Module):
 def __init__(self):
  super().__init__()
  for name in ['width_logit','strength_logit','gain_logit','bottom_logit','slope_log','size_log','size_threshold_logit','lateral_logit','conf_logit']:self.register_buffer(name,torch.zeros(3))
  self.register_buffer('center_offset',torch.tensor(0.))


class LiveDepthObstacles(nn.Module):
 def __init__(self):
  super().__init__();self.path=PathParameters()
  for n in ['depth_mix','metric_mix','metric_center','metric_width','relative_center','relative_width']:self.register_buffer(n,torch.zeros(3))
  self.depth_student=ScaleAlignedRGBDepth()
 def metric_fraction(self,j):return .75+.25*torch.sigmoid(self.metric_mix[j])
 def depth_fraction(self,j):return .75+.25*torch.sigmoid(self.depth_mix[j])
 def depth_obstacles(self,g,crops,classes,scene,depth_gradient_mask=None,teacher_override=None):
   prediction=self.depth_student(g,crops,classes,scene)
   if depth_gradient_mask is not None:prediction=torch.where(depth_gradient_mask[:,None,None],prediction,prediction.detach())
   used=prediction if teacher_override is None else torch.where((teacher_override[...,0]>=0)[...,None],teacher_override,prediction)
   distance=self.depth_student.depth_m(used);relative=used[...,1];center_path=.5+.08*torch.tanh(self.path.center_offset);cf=g[:,:,0].clamp(0,1);bottom=g[:,:,6].clamp(0,1);size=(g[:,:,3].clamp(0,1)*g[:,:,4].clamp(0,1)).sqrt();lateral=(g[:,:,1]-.5).abs()*2;values=[];detail=[];present=cf>=.15;masks=[(classes==0)&present,((classes>=1)&(classes<=7))&present,((classes==16)|(classes==17)|(classes==18)|(classes==19))&present]
   for j,mask in enumerate(masks):
    threshold=.45+.5*torch.sigmoid(self.path.bottom_logit[j]);slope=4+F.softplus(self.path.slope_log[j])*5;size_threshold=.1+.6*torch.sigmoid(self.path.size_threshold_logit[j]);extent=g[:,:,4].clamp(0,1) if j==0 else size;size_slope=4+F.softplus(self.path.size_log[j])*5;image_near=torch.sigmoid(slope*(bottom-threshold))*torch.sigmoid(size_slope*(extent-size_threshold));power=.5+torch.sigmoid(self.path.conf_logit[j]);lat=.05+.9*torch.sigmoid(self.path.lateral_logit[j]);gain=.5+torch.sigmoid(self.path.gain_logit[j]);full_half=.06+.39*torch.sigmoid(self.path.width_logit[j]);half=.03+(full_half-.03)*((bottom-.4)/.6).clamp(0,1);foot=g[:,:,3].clamp(min=1e-5)*(.5 if j in [0,2] else 1.);left=g[:,:,1]-foot/2;right=g[:,:,1]+foot/2;overlap=((torch.minimum(right,center_path+half)-torch.maximum(left,center_path-half)).clamp(min=0)/foot).clamp(0,1);strength=.5+.49*torch.sigmoid(self.path.strength_logit[j]);gate=1-strength+strength*overlap;close=torch.sigmoid((g[:,:,4]-.8)*40)*torch.sigmoid((bottom-.95)*60) if j==0 else torch.zeros_like(bottom);gate=torch.maximum(gate,close);center=.5+9.5*torch.sigmoid(self.metric_center[j]);width=.2+F.softplus(self.metric_width[j]);near_m=torch.sigmoid((center-distance)/width);center_r=.2+.7*torch.sigmoid(self.relative_center[j]);width_r=.04+.16*torch.sigmoid(self.relative_width[j]);near_r=torch.sigmoid((center_r-relative)/width_r);beta=self.metric_fraction(j);near=beta*near_m+(1-beta)*near_r;alpha=self.depth_fraction(j);mixed=(1-alpha)*image_near+alpha*near;support=(mixed*cf.pow(power)*(1-lat*lateral)*gate*gain*mask).clamp(0,1);values.append(support.amax(1));detail.append({'gate':gate,'overlap':overlap,'base_support':image_near*cf.pow(power)*(1-lat*lateral)*mask,'close_exception':close,'support':support,'student_depth_m':distance,'student_relative':relative,'depth_near':near})
   p,v,static=values;obj=torch.maximum(torch.maximum(p,v),static)
   return torch.stack([p,v,obj],1),static,prediction,detail

class AdaptedConcepts(nn.Module):
 def __init__(self):
  super().__init__();self.relevance=nn.Sequential(nn.LayerNorm(1656),nn.Linear(1656,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,1));self.curb=nn.Sequential(nn.LayerNorm(1881),nn.Linear(1881,96),nn.GELU(),nn.Dropout(.4),nn.Linear(96,1));nn.init.zeros_(self.curb[-1].weight);nn.init.zeros_(self.curb[-1].bias);self.obstacle_power=nn.Parameter(torch.zeros(3))
 def forward(self,visual,curb_features,curb_prior,base,static,geometry,classes):
  signal=((classes==12)|(classes==13))&(geometry[:,:,0]>=.02);rel=torch.sigmoid(self.relevance(visual).squeeze(-1))*signal.any(1)
  # Spatial curb residual receives full/near/ground RGB and all box context plus spatial transfer features.
  tokens=visual[:,-120:].reshape(-1,20,6)[:,[8,9,10,14,15]].flatten(1);cx=torch.cat([visual,curb_features,curb_prior[:,None]],1);at=torch.sigmoid(self.curb(cx).squeeze(-1))
  # Global monotonic calibration only; no image/scene network can invent occupancy.
  power=.5+1.5*torch.sigmoid(self.obstacle_power);vals=torch.stack([base[:,3],base[:,4],static],1).clamp(0,1).pow(power);obj=vals.amax(1)
  line=(geometry[:,:,0]*((geometry[:,:,6]-.55)/.4).clamp(0,1)*(classes==9)).amax(1)
  return torch.stack([base[:,0],base[:,1],rel,at,vals[:,0],vals[:,1],obj,line],1)

class CycleConcepts(AdaptedConcepts):
 def __init__(self):
  super().__init__();self.color_crop=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,16),nn.GELU());self.color_context=nn.Sequential(nn.LayerNorm(1656),nn.Linear(1656,16),nn.GELU());self.color_score=nn.Sequential(nn.Linear(40,24),nn.GELU(),nn.Linear(24,2))
 def forward(self,visual,curb_features,curb_prior,base,static,geometry,classes,crops):
  c=super().forward(visual,curb_features,curb_prior,base,static,geometry,classes)
  signal=((classes==12)|(classes==13))&(geometry[:,:,0]>=.02);ctx=self.color_context(visual)[:,None].expand(-1,geometry.shape[1],-1);local=torch.cat([self.color_crop(crops.float()),geometry,ctx],-1);hazard=F.softplus(self.color_score(local))*(geometry[:,:,:1]/.15).clamp(0,4)*signal[:,:,None];r,g=hazard.amax(1).unbind(1);signed=r-g;red=-torch.expm1(-F.relu(signed));green=-torch.expm1(-F.relu(-signed));return torch.cat([red[:,None],green[:,None],c[:,2:]],1)

class DepthCycleConcepts(CycleConcepts):
 def __init__(self):
  super().__init__();self.live_depth=LiveDepthObstacles();self.depth_context=nn.Sequential(nn.LayerNorm(1716),nn.Linear(1716,32),nn.GELU(),nn.Dropout(.15),nn.Linear(32,2));nn.init.zeros_(self.depth_context[-1].weight);nn.init.zeros_(self.depth_context[-1].bias)
  self.white_line_head=nn.Sequential(nn.LayerNorm(1881),nn.Linear(1881,96),nn.GELU(),nn.Dropout(.4),nn.Linear(96,1));nn.init.zeros_(self.white_line_head[-1].weight);nn.init.zeros_(self.white_line_head[-1].bias)
  self.looking_at_crossing=nn.Sequential(nn.LayerNorm(1881),nn.Linear(1881,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,1));nn.init.zeros_(self.looking_at_crossing[-1].weight);nn.init.zeros_(self.looking_at_crossing[-1].bias)
  for module in [self.color_crop,self.color_context,self.color_score]:
   for p in module.parameters():p.requires_grad_(False)
 def train(self,mode=True):
  super().train(mode);self.live_depth.eval();return self
 def forward(self,visual,curb_features,curb_prior,base,static,geometry,classes,crops,scene,return_depth=False,return_static=False):
  # Student inference uses only image/box/class features. Cached obstacle scores
  # are replaced here, not reused, and the teacher is never called.
  with torch.no_grad():obs,new_static,depth,detail=self.live_depth.depth_obstacles(geometry,crops,classes,scene)
  fresh=torch.cat([base[:,:3],obs],1);c=super().forward(visual,curb_features,curb_prior,fresh,new_static,geometry,classes,crops)
  summaries=[]
  for k in range(20):
   mask=(classes==k)&(geometry[:,:,0]>= (.02 if k in [12,13] else .15));w=geometry[:,:,0]*mask;total=w.sum(1).clamp(min=1e-6);mean=(depth*w[:,:,None]).sum(1)/total[:,None];nearest=depth[:,:,0].masked_fill(~mask,1).amin(1)*mask.any(1);summaries.extend([mean[:,0],nearest,mean[:,1]])
  summary=torch.stack(summaries,1);correction=.75*torch.tanh(self.depth_context(torch.cat([visual,summary],1)));signal=((classes==12)|(classes==13))&(geometry[:,:,0]>=.02);rel=torch.sigmoid(torch.logit(c[:,2].clamp(.0001,.9999))+correction[:,0])*signal.any(1);curb=torch.sigmoid(torch.logit(c[:,3].clamp(.0001,.9999))+correction[:,1])
  cx=torch.cat([visual,curb_features,curb_prior[:,None]],1)
  white_line=torch.sigmoid(self.white_line_head(cx).squeeze(-1))
  crossing=torch.sigmoid(self.looking_at_crossing(cx).squeeze(-1))
  out=torch.cat([c[:,:2],rel[:,None],curb[:,None],c[:,4:7],white_line[:,None],crossing[:,None]],1)
  if return_static:return out,depth,obs,new_static.pow(.5+1.5*torch.sigmoid(self.obstacle_power[2]))
  return (out,depth,obs) if return_depth else out


ACTIVE_CONCEPTS = [
    'signal_red',
    'signal_green',
    'signal_relevant',
    'at_curb',
    'white_line_visible',
    'looking_at_crossing',
]

CONCEPT_CLASS_FILTERS = {
    'signal_red': (12,),
    'signal_green': (13,),
    'signal_relevant': (8, 9, 10, 11, 12, 13),
    'at_curb': (8, 9, 10, 14, 15, 16),
    'white_line_visible': (8, 9, 10),
    'looking_at_crossing': (8, 9, 10, 12, 13),
}


class BoxSetEncoder(nn.Module):
    """Single shared permutation-invariant encoder over 35-d YOLO+depth box vectors."""

    def __init__(self, in_dim: int = 35, hid: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hid), nn.GELU())
        self.out_dim = hid * 2

    def forward(self, boxes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, m, _ = boxes.shape
        if m == 0:
            return boxes.new_zeros((b, self.out_dim))
        h = self.net(boxes)
        w = mask.unsqueeze(-1)
        any_present = mask.any(dim=1)
        count = mask.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        mean_pool = (h * w).sum(dim=1) / count
        max_pool = h.masked_fill(~w, -1e4).amax(dim=1)
        max_pool = torch.where(any_present.unsqueeze(-1), max_pool, torch.zeros_like(max_pool))
        return torch.cat([mean_pool, max_pool], dim=-1)


class _MPSAdaptiveAvgPool2d(nn.Module):
    """AdaptiveAvgPool2d with CPU fallback on MPS when input sizes aren't divisible by output_size."""

    def __init__(self, output_size: tuple[int, int]):
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == 'mps':
            h, w = x.shape[-2:]
            oh, ow = self.output_size
            if (h % oh != 0) or (w % ow != 0):
                return F.adaptive_avg_pool2d(x.cpu(), self.output_size).to(x.device)
        return F.adaptive_avg_pool2d(x, self.output_size)


class SpatialResNetEncoder(nn.Module):
    """Single shared ResNet-18 keeping a compact 2D spatial grid on (full, ground)."""

    def __init__(self, resnet_weights_path: str | None = None):
        super().__init__()
        from torchvision.models import resnet18
        enc = resnet18(weights=None)
        if resnet_weights_path is not None:
            enc.load_state_dict(torch.load(resnet_weights_path, map_location='cpu', weights_only=True))
        enc.fc = nn.Identity()
        self.backbone = enc
        for name, p in self.backbone.named_parameters():
            if not name.startswith('layer4'):
                p.requires_grad_(False)
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(512, 16, kernel_size=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            _MPSAdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
        )
        self.ground_dim = 16 * 2 * 4
        self.out_dim = self.ground_dim * 2

    def _encode_map(self, x: torch.Tensor) -> torch.Tensor:
        e = self.backbone
        x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
        x = e.layer4(e.layer3(e.layer2(e.layer1(x))))
        return self.spatial_proj(x)

    def forward(self, full: torch.Tensor, ground: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._encode_map(full), self._encode_map(ground)


class SignalCropHead(nn.Module):
    """Minimal 32x32 RGB ConvNet for signal red vs green classification."""

    def __init__(self, bdim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            _MPSAdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        self.fc_red = nn.Sequential(
            nn.LayerNorm(96 + bdim),
            nn.Linear(96 + bdim, 1),
        )
        self.fc_green = nn.Sequential(
            nn.LayerNorm(96 + bdim),
            nn.Linear(96 + bdim, 1),
        )

    def forward(self, crops32: torch.Tensor, b_red: torch.Tensor, b_green: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        crop_feat = self.conv(crops32)
        r_lg = self.fc_red(torch.cat([crop_feat, b_red], dim=-1)).squeeze(-1)
        g_lg = self.fc_green(torch.cat([crop_feat, b_green], dim=-1)).squeeze(-1)
        return r_lg, g_lg


class CleanConceptNet(nn.Module):
    """Minimal v2 concept bottleneck: 1 ResNet, 1 BoxSetEncoder, 1 SignalCropHead, 4 linear heads."""

    def __init__(self, resnet_weights_path: str | None = None):
        super().__init__()
        self.visual = SpatialResNetEncoder(resnet_weights_path)
        self.box_encoder = BoxSetEncoder(35, 32)
        bdim = self.box_encoder.out_dim
        vdim = self.visual.out_dim + bdim
        gdim = self.visual.ground_dim + bdim

        self.signal_crop_head = SignalCropHead(bdim)
        self.vis_heads = nn.ModuleDict({
            'signal_relevant': nn.Sequential(nn.LayerNorm(vdim), nn.Dropout(0.25), nn.Linear(vdim, 1)),
            'looking_at_crossing': nn.Sequential(nn.LayerNorm(vdim), nn.Dropout(0.25), nn.Linear(vdim, 1)),
            'at_curb': nn.Sequential(nn.LayerNorm(gdim), nn.Dropout(0.25), nn.Linear(gdim, 1)),
            'white_line_visible': nn.Sequential(nn.LayerNorm(gdim), nn.Dropout(0.25), nn.Linear(gdim, 1)),
        })

    def forward(
        self,
        full: torch.Tensor,
        ground: torch.Tensor,
        boxes: torch.Tensor,
        classes: torch.Tensor,
        valid_mask: torch.Tensor,
        sig_crops: torch.Tensor | None = None,
        return_go: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        full_feat, ground_feat = self.visual(full, ground)
        vis_feat = torch.cat([full_feat, ground_feat], dim=-1)
        logits = {}

        def encode_for(name: str) -> torch.Tensor:
            cls_mask = torch.zeros_like(valid_mask)
            for cid in CONCEPT_CLASS_FILTERS[name]:
                cls_mask = cls_mask | (classes == cid)
            return self.box_encoder(boxes, cls_mask & valid_mask)

        if sig_crops is None:
            sig_crops = full.new_zeros((full.shape[0], 3, 32, 32))
        r_lg, g_lg = self.signal_crop_head(sig_crops, encode_for('signal_red'), encode_for('signal_green'))
        logits['signal_red'] = r_lg
        logits['signal_green'] = g_lg

        for name, head in self.vis_heads.items():
            feat = ground_feat if name in ('at_curb', 'white_line_visible') else vis_feat
            logits[name] = head(torch.cat([feat, encode_for(name)], dim=-1)).squeeze(-1)

        s_red = torch.sigmoid(logits['signal_red'])
        s_grn = torch.sigmoid(logits['signal_green'])
        s_rel = torch.sigmoid(logits['signal_relevant'])
        at_curb = torch.sigmoid(logits['at_curb'])
        wl = torch.sigmoid(logits['white_line_visible'])
        crossing = torch.sigmoid(logits['looking_at_crossing'])

        p_sig_go = s_rel * s_grn
        p_sig_stop = s_rel * (1.0 - s_grn)
        p_curb_stop = at_curb * (1.0 - s_rel)
        p_wl_stop = wl * crossing * (1.0 - s_rel)
        raw_stop = 1.0 - (1.0 - p_sig_stop) * (1.0 - p_curb_stop) * (1.0 - p_wl_stop)
        p_stop = raw_stop.clamp(1e-5, 1.0 - 1e-5)
        if return_go:
            p_go = (p_sig_go + (1.0 - s_rel) * (1.0 - at_curb) * (1.0 - wl * crossing)).clamp(1e-5, 1.0 - 1e-5)
            return logits, p_stop, p_go
        return logits, p_stop
