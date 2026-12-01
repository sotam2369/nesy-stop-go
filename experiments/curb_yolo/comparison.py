from pathlib import Path
import sys
import cv2,numpy as np,torch
from torch import nn
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments/spatial_curb'),str(ROOT/'experiments/day2_robustness')]
from nesy_stop_go.features import Perception
from nesy_stop_go.policy import score_probabilities
from nesy_stop_go.detector import CLASSES
from yolo_curb_head import CurbWithBoxes
from box_features import encode
class CaptureHead(nn.Module):
 def __init__(self,head):super().__init__();self.head=head;self.features=None
 def forward(self,x):self.features=x;return self.head(x)
class Comparison:
 def __init__(self,seed=1):
  self.p=Perception(ROOT/'weights',device='cuda',verify=True,signal_tiles=True);self.p.curb_spatial_head=CaptureHead(self.p.curb_spatial_head);predict=self.p.detector.predict;self.full=None
  def capture(source,*a,**kw):
   out=predict(source,*a,**kw)
   if isinstance(source,np.ndarray):self.full=out[0]
   return out
  self.p.detector.predict=capture;self.heads={}
  for mode in ['none','all','cues','cues_low']:
   ck=torch.load(HERE/'checkpoints'/f'yolo_fusion_{mode}_s{seed}.pt',weights_only=True,map_location='cpu');m=CurbWithBoxes(mode).cuda().eval();m.load_state_dict(ck['spatial']);self.heads[mode]=m
 @torch.inference_mode()
 def __call__(self,image):
  c,_,detections=self.p(image);boxes=encode(self.full,*image.shape[:2]);b=torch.tensor(boxes,device='cuda')[None];out={'published':score_probabilities(c)}
  for mode,head in self.heads.items():
   z=dict(c);z['at_curb']=float(torch.sigmoid(head(self.p.curb_spatial_head.features,b)).item());out[mode]=score_probabilities(z)
  return out,detections,boxes
