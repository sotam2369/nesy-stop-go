"""Structural checks for the experimental detector-to-concept interface."""
from pathlib import Path
import sys
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
for name in ['curb_yolo','spatial_curb','day2_robustness']:
    sys.path.insert(0,str(ROOT/'experiments'/name))
from yolo_curb_head import CurbWithBoxes

@pytest.fixture
def sample():
    previous=torch.get_num_threads();torch.set_num_threads(1);torch.manual_seed(17)
    image=torch.randn(1,2,384,4,5)
    boxes=torch.zeros(1,100,9);boxes[:,:,0]=-1
    yield image,boxes
    torch.set_num_threads(previous)

def active_model(mode):
    model=CurbWithBoxes(mode).eval()
    with torch.no_grad():
        model.fusion[-1].weight.normal_(std=.1)
    return model

def test_detection_order_does_not_change_concept(sample):
    image,boxes=sample
    boxes[0,0]=torch.tensor([8,.8,.3,.8,.2,.1,.02,.85,.6])
    boxes[0,1]=torch.tensor([10,.6,.5,.6,.7,.2,.14,.7,1.])
    boxes[0,2]=torch.tensor([0,.9,.6,.5,.1,.4,.04,.7,.8])
    model=active_model('all')
    with torch.inference_mode():
        assert torch.allclose(model(image,boxes),model(image,boxes[:,torch.randperm(100)]),atol=1e-5)

def test_curb_cue_mode_ignores_person_and_vehicle_boxes(sample):
    image,boxes=sample;model=active_model('cues')
    with torch.inference_mode():
        before=model(image,boxes)
        boxes[0,0]=torch.tensor([0,.95,.5,.8,.2,.3,.06,.95,1.])
        boxes[0,1]=torch.tensor([2,.9,.5,.7,.8,.5,.4,.95,1.])
        assert torch.allclose(before,model(image,boxes),atol=1e-6)

def test_low_threshold_is_separate_from_standard_curb_mode(sample):
    image,boxes=sample;boxes[0,0]=torch.tensor([8,.03,.5,.8,.5,.2,.1,.9,1.])
    for mode,expected in [('cues',False),('cues_low',True)]:
        model=active_model(mode);captured=[]
        handle=model.fusion.register_forward_pre_hook(lambda module,args:captured.append(args[0][:,640:].detach()))
        with torch.inference_mode():model(image,boxes)
        handle.remove()
        assert bool(torch.count_nonzero(captured[0])) is expected

def test_box_tokens_preserve_top_five_and_normalized_geometry():
    from types import SimpleNamespace
    import numpy as np
    from box_features import encode
    data=[[0,0,10,10,confidence,3] for confidence in [.9,.8,.7,.6,.5,.4,.3]]
    data.append([10,20,30,40,.03,0])
    result=SimpleNamespace(names={3:'person',0:'white_line'},boxes=SimpleNamespace(data=torch.tensor(data)))
    tokens=encode(result,50,100)
    assert tokens.shape==(100,9)
    assert np.allclose(tokens[:5,1],[.9,.8,.7,.6,.5])
    assert np.all(tokens[:5,0]==0) and np.all(tokens[5:10,0]==-1)
    assert tokens[45,0]==9
    assert np.allclose(tokens[45,1:],[.03,.2,.6,.2,.4,.08,.8,.4])
