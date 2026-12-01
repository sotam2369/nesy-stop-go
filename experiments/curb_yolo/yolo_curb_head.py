"""Paired ablation: identical spatial network, optional individual detection inputs."""
import torch
from torch import nn
from train_spatial import SpatialCurbResidual
class CurbWithBoxes(nn.Module):
 def __init__(self,mode='all'):
  super().__init__();self.mode=mode;vision=SpatialCurbResidual(768);self.net=vision.net[:8];self.cls=nn.Embedding(20,8);self.token=nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,32),nn.GELU());self.box_context=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Dropout(.2));self.fusion=nn.Sequential(nn.Linear(672,64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,1));nn.init.zeros_(self.fusion[-1].weight);nn.init.zeros_(self.fusion[-1].bias)
 def forward(self,x,boxes):
  visual=self.net(x.float().flatten(1,2));ids=boxes[:,:,0].long();geom=boxes[:,:,1:].float();valid=(ids>=0)&(geom[:,:,0]>=torch.where((ids==12)|(ids==13),.02,.15))
  if self.mode=='none':valid=valid&False
  elif self.mode in ['cues','cues_low']:
   if self.mode=='cues_low':valid=(ids>=0)&(geom[:,:,0]>=.02)
   valid=valid&((ids==8)|(ids==9)|(ids==10)|(ids==14)|(ids==15))
  features=self.token(torch.cat([self.cls(ids.clamp(min=0)),geom],2));weights=geom[:,:,0]*valid;weighted=features*weights[:,:,None];mean=weighted.sum(1)/weights.sum(1).clamp(min=1)[:,None];maximum=weighted.masked_fill(~valid[:,:,None],-1e4).amax(1);present=valid.any(1)[:,None];maximum=torch.where(present,maximum,torch.zeros_like(maximum));context=self.box_context(torch.cat([mean,maximum],1))*weights.sum(1).clamp(max=1)[:,None];return 6*torch.tanh(self.fusion(torch.cat([visual,context],1)).squeeze(-1)/6)
