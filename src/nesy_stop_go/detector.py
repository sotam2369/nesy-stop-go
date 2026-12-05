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


def detect_with_full_probs(detector, image, class_name_to_yolo_id, device='cpu', tiles=True):
 """Run YOLO on full frame (+ optional 4 signal tiles) and keep 20-class prob vector per box."""
 import cv2
 import torch

 h, w = image.shape[:2]
 records = []
 yolo_ids_20 = [class_name_to_yolo_id[c] for c in CLASSES]

 def run_and_extract(img_list, offsets, is_tile):
  results = detector.predict(img_list, conf=.02, iou=.7, imgsz=960, max_det=1000, verbose=False, device=device)
  for im, res, (xoff, yoff) in zip(img_list, results, offsets):
   boxes = res.boxes
   if boxes is None or len(boxes) == 0:
    continue
   ih, iw = im.shape[:2]
   scale = min(960 / ih, 960 / iw)
   nw, nh = int(round(iw * scale)), int(round(ih * scale))
   dw, dh = (960 - nw) / 2, (960 - nh) / 2
   top, bottom = int(round(dh - .1)), int(round(dh + .1))
   left, right = int(round(dw - .1)), int(round(dw + .1))
   resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
   padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
   inp = torch.from_numpy(padded[:, :, ::-1].copy()).to(device).float().permute(2, 0, 1).unsqueeze(0) / 255.0
   with torch.inference_mode():
    raw = detector.model(inp)[0][0]
   raw_xywh = raw[:4].T
   raw_probs = raw[4:].T
   keep_mask = raw_probs.max(dim=1).values >= .02
   cand_xywh = raw_xywh[keep_mask]
   cand_probs = raw_probs[keep_mask]
   if len(cand_xywh) == 0:
    continue
   cand_xyxy = torch.empty_like(cand_xywh)
   cand_xyxy[:, 0] = (cand_xywh[:, 0] - cand_xywh[:, 2] / 2 - left) / scale
   cand_xyxy[:, 1] = (cand_xywh[:, 1] - cand_xywh[:, 3] / 2 - top) / scale
   cand_xyxy[:, 2] = (cand_xywh[:, 0] + cand_xywh[:, 2] / 2 - left) / scale
   cand_xyxy[:, 3] = (cand_xywh[:, 1] + cand_xywh[:, 3] / 2 - top) / scale

   b_xyxy = boxes.xyxy.to(device)
   b_cls = boxes.cls.to(torch.long).cpu().tolist()
   b_conf = boxes.conf.cpu().tolist()
   for k in range(len(b_xyxy)):
    name = res.names[b_cls[k]]
    if name not in CLASSES:
     continue
    if is_tile and name not in ('signal_red', 'signal_blue'):
     continue
    if not is_tile and name not in ('signal_red', 'signal_blue') and b_conf[k] < .15:
     continue
    best_j = int((cand_xyxy - b_xyxy[k]).abs().sum(dim=1).argmin().item())
    p20 = cand_probs[best_j, yolo_ids_20].detach().cpu().numpy().astype(np.float32)
    x1, y1, x2, y2 = b_xyxy[k].detach().cpu().tolist()
    records.append({
        'class_id': CLASSES.index(name),
        'confidence': float(b_conf[k]),
        'xyxy': [x1 + xoff, y1 + yoff, x2 + xoff, y2 + yoff],
        'is_tile': 1.0 if is_tile else 0.0,
        'probs20': p20,
    })

 run_and_extract([image], [(0, 0)], is_tile=False)
 if tiles:
  tw, th = int(.6 * w), int(.6 * h)
  windows = [(0, 0, tw, th), (w - tw, 0, w, th), (0, h - th, tw, h), (w - tw, h - th, w, h)]
  run_and_extract([image[y1:y2, x1:x2] for x1, y1, x2, y2 in windows], [(x1, y1) for x1, y1, _, _ in windows], is_tile=True)
 general = [j for j, r in enumerate(records) if r['class_id'] not in (12, 13)]
 signals = signal_nms([j for j, r in enumerate(records) if r['class_id'] in (12, 13)], records)
 return [records[j] for j in general + signals]
