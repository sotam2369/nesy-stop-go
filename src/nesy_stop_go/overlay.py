import cv2
import numpy as np
from .detector import CLASSES

COLORS = {'GO':(110,215,80), 'STOP':(90,70,255), 'UNCERTAIN':(80,210,240)}
def annotate(frame, result, detections):
    h,w = frame.shape[:2]
    canvas = np.zeros((max(h,680),w+430,3),np.uint8);canvas[:h,:w]=frame
    for d in detections:
        x1,y1,x2,y2=map(int,d['xyxy']);color=(255,190,90)
        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
        label=CLASSES[d['class_id']].replace('signal_blue','signal_green')
        text=f"{label} {d['confidence']:.2f} ~{d['depth_m']:.1f}m"
        cv2.putText(canvas,text,(max(2,x1),max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    x=w+15
    def text(s,y,scale=.6,color=(235,235,235)):
        cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    text(result['action'],40,1.1,COLORS[result['action']]);text(f"{result['timestamp_s']:.2f}s",72)
    text('Phase: '+result['phase'],105);text('Raw: '+result.get('raw_action','UNCERTAIN'),135)
    text('Reason: '+result.get('reason',''),165,.5)
    y=205
    for name,value in result.get('concepts',{}).items():
        text(f'{name}: {value:.0%}',y,.52);cv2.rectangle(canvas,(x,y+6),(x+int(390*value),y+14),(220,160,85),-1);y+=43
    text('Operator wait: '+str(result.get('await_operator_resume',False)),y+8,.55)
    text(f"Inference: {result.get('processing_ms',0):.0f}ms",y+38,.55)
    text(f"STOP {result.get('stop_confirm_s',.3):.1f}s / GO {result.get('go_confirm_s',1.):.1f}s",y+66,.55)
    text('Motion feedback: '+str(result.get('motion_feedback_valid',False)),y+94,.5)
    text('Curb motion resume: '+str(result.get('motion_resume',False)),y+120,.5)
    return cv2.copyMakeBorder(canvas,0,canvas.shape[0]%2,0,canvas.shape[1]%2,cv2.BORDER_CONSTANT)
