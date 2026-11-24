#!/usr/bin/env python3
"""Class-specific thresholds and overlapping tiles for pedestrian-signal recall."""
import numpy as np
CLASSES=['person','bicycle','car','motorbike','bus','train','truck','bicycler','braille_block','white_line','crosswalk','signal_button','signal_red','signal_blue','stairs','steps','bollard','pole','fence','safety-cone']

def iou(a,b):
 x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3]);intersection=max(0,x2-x1)*max(0,y2-y1)
 return intersection/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection,1e-9)

def signal_nms(indices,records):
 keep=[]
 for index in sorted(indices,key=lambda j:records[j]['confidence'],reverse=True):
  if all(iou(records[index]['xyxy'],records[k]['xyxy'])<=.5 for k in keep):keep.append(index)
 return keep

def detect_variants(detector,image,device='cpu',tiles=True):
 h,w=image.shape[:2];records=[]
 def add(result,source,xoff=0,yoff=0):
  for b in result.boxes:
   name=result.names[int(b.cls.item())];confidence=float(b.conf.item())
   if name not in CLASSES:continue
   if name not in ['signal_red','signal_blue'] and (source!='full' or confidence<.15):continue
   box=list(map(float,b.xyxy[0]));box=[box[0]+xoff,box[1]+yoff,box[2]+xoff,box[3]+yoff];records.append({'class_id':CLASSES.index(name),'confidence':confidence,'xyxy':box,'source':source})
 full=detector.predict(image,conf=.02,iou=.7,imgsz=960,max_det=1000,verbose=False,device=device)[0];add(full,'full')
 tw=int(.6*w);th=int(.6*h);windows=[(0,0,tw,th),(w-tw,0,w,th),(0,h-th,tw,h),(w-tw,h-th,w,h)];signal_ids=[i for i,n in detector.names.items() if n in ['signal_red','signal_blue']]
 tile_images=[image[y1:y2,x1:x2] for x1,y1,x2,y2 in windows]
 results=detector.predict(tile_images,classes=signal_ids,conf=.02,iou=.7,imgsz=960,max_det=1000,verbose=False,device=device) if tiles else []
 for j,(result,window) in enumerate(zip(results,windows)):add(result,f'tile{j}',window[0],window[1])
 general=[j for j,r in enumerate(records) if r['class_id'] not in [12,13]];full_signals=[j for j,r in enumerate(records) if r['class_id'] in [12,13] and r['source']=='full'];signals=[j for j,r in enumerate(records) if r['class_id'] in [12,13]]
 selections=[general+signal_nms([j for j in full_signals if records[j]['confidence']>=.15],records),general+signal_nms(full_signals,records),general+signal_nms(signals,records)]
 # Keep the union required for the three comparisons; masks retain each method.
 used=sorted(set(j for selection in selections for j in selection));masks=np.asarray([[j in selection for j in used] for selection in selections],bool);selected=[records[j] for j in used];geometry=[]
 for r in selected:
  x1,y1,x2,y2=r['xyxy'];bw=x2-x1;bh=y2-y1;cx=(x1+x2)/2;cy=(y1+y2)/2;geometry.append([r['confidence'],cx/w,cy/h,bw/w,bh/h,bw*bh/(w*h),y2/h,1-2*abs(cx/w-.5)])
 return selected,np.asarray(geometry,np.float32).reshape(-1,8),masks
