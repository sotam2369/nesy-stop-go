import numpy as np
from nesy_stop_go.detector import CLASSES

def encode(result,h,w):
 out=np.zeros((100,9),np.float32);out[:,0]=-1;found={k:[] for k in range(20)}
 # One transfer per image, rather than thousands of scalar CUDA synchronizations.
 for row in result.boxes.data.detach().cpu().numpy():
  x1,y1,x2,y2,conf,raw_id=map(float,row[:6]);name=result.names[int(raw_id)]
  if name not in CLASSES:continue
  k=CLASSES.index(name)
  if conf<.02:continue
  bw=x2-x1;bh=y2-y1;cx=(x1+x2)/2;cy=(y1+y2)/2;found[k].append([k,conf,cx/w,cy/h,bw/w,bh/h,bw*bh/w/h,y2/h,1-2*abs(cx/w-.5)])
 for k in range(20):
  for j,box in enumerate(sorted(found[k],key=lambda z:-z[1])[:5]):out[k*5+j]=box
 return out
