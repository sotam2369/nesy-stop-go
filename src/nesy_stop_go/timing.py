"""Timestamp-based evidence confirmation; no frame/vote counts determine timing."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import torch

@dataclass
class TimeActionFilter:
 stop_confirm_s: float = 0.3
 go_confirm_s: float = 1.0
 maximum_gap_s: float = 1.5
 state: str = 'UNCERTAIN'
 pending: str | None = None
 pending_seconds: float = 0.0
 last_timestamp_s: float | None = None
 last_vote: str = 'UNCERTAIN'
 def update(self,vote,timestamp_s):
  if vote not in ['GO','STOP','UNCERTAIN']:raise ValueError(vote)
  t=float(timestamp_s)
  if self.last_timestamp_s is not None:
   dt=t-self.last_timestamp_s
   if dt<0:raise ValueError('Timestamps must be chronological')
   if dt==0:return self.state
   # Attribute the preceding interval to the evidence held during that interval.
   # UNCERTAIN intervals add no time; their boundary can close a prior known interval.
   if dt<=self.maximum_gap_s and self.pending==self.last_vote and self.last_vote!='UNCERTAIN':self.pending_seconds+=dt
  self.last_timestamp_s=t;self.last_vote=vote
  if vote=='UNCERTAIN':return self.state # cannot change action or pending target
  if vote==self.state:self.pending=None;self.pending_seconds=0.;return self.state
  if self.pending!=vote:self.pending=vote;self.pending_seconds=0.
  needed=self.stop_confirm_s if vote=='STOP' else self.go_confirm_s
  if self.pending_seconds+1e-6>=needed:self.state=vote;self.pending=None;self.pending_seconds=0.
  return self.state

@lru_cache(maxsize=128)
def _window_plan(timestamps,seconds,maximum_gap_s):
 t=np.array(timestamps,float)
 if len(t)==0 or np.any(np.diff(t)<0):raise ValueError('Need chronological timestamps')
 starts=np.searchsorted(t,t-seconds+1e-6,side='right')-1;valid=starts>=0;starts=np.maximum(starts,0);gaps=np.r_[0,np.cumsum(np.diff(t)>maximum_gap_s)];valid&=(gaps-gaps[starts])==0
 lengths=np.arange(len(t))-starts+1;width=int(lengths.max());indices=np.arange(len(t))[:,None]-np.arange(width)[None];use=(indices>=starts[:,None])&(indices>=0);indices=indices.clip(0,len(t)-1);return indices,use,valid

def confirm_for_seconds(values,timestamps_s,seconds=1.,maximum_gap_s=1.5):
 times=tuple(map(float,timestamps_s));indices,use,valid=_window_plan(times,float(seconds),float(maximum_gap_s));ix=torch.as_tensor(indices,device=values.device);mask=torch.as_tensor(use,device=values.device);good=torch.as_tensor(valid,device=values.device);return values[ix].masked_fill(~mask,1.).amin(1)*good
