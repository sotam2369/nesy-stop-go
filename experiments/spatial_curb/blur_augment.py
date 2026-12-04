"""Label-independent blur transformations and teacher consistency loss."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

def motion_kernel(length,angle):
    if length<3 or length%2!=1:raise ValueError('Use an odd kernel length >=3')
    kernel=np.zeros((length,length),np.float32)
    center=(length-1)/2
    radians=np.deg2rad(angle)
    dx,dy=np.cos(radians)*center,np.sin(radians)*center
    p1=(round(center-dx),round(center-dy));p2=(round(center+dx),round(center+dy))
    cv2.line(kernel,p1,p2,1.,1)
    return kernel/kernel.sum()

def training_blurs(image,index,seed=20261204):
    """Every frame gets vertical AND mixed blur, regardless of its action label."""
    rng=np.random.default_rng(np.random.SeedSequence([seed,index]))
    vertical=motion_kernel(int(rng.choice([5,7,9,11,13])),90)
    a=cv2.filter2D(image,-1,vertical,borderType=cv2.BORDER_REFLECT_101)
    if rng.random()<.25:
        k=int(rng.choice([3,5,7]));b=cv2.GaussianBlur(image,(k,k),float(rng.uniform(.7,1.8)))
    else:
        kernel=motion_kernel(int(rng.choice([5,7,9,11,13,15])),float(rng.choice([0,25,45,65,115,135,155,180])))
        b=cv2.filter2D(image,-1,kernel,borderType=cv2.BORDER_REFLECT_101)
    return [a,b]

def evaluation_blurs(image):
    """Fixed dev conditions; 21px vertical is beyond training's maximum support."""
    return [cv2.GaussianBlur(image,(5,5),1.2),
            cv2.filter2D(image,-1,motion_kernel(9,90),borderType=cv2.BORDER_REFLECT_101),
            cv2.filter2D(image,-1,motion_kernel(21,90),borderType=cv2.BORDER_REFLECT_101),
            cv2.filter2D(image,-1,motion_kernel(13,45),borderType=cv2.BORDER_REFLECT_101)]

def teacher_consistency(logits,clean_teacher_logits,weights):
    """Fixed clean teacher: gradients flow only to the student's concept logits."""
    return (F.binary_cross_entropy_with_logits(logits,clean_teacher_logits.detach().sigmoid(),reduction='none')*weights).mean()
