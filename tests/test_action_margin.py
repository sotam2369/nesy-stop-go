"""Confidence training must preserve uncertain transition labels."""
import importlib.util
from pathlib import Path
import torch

def _loss():
    path=Path(__file__).resolve().parents[1]/'experiments/spatial_curb/train_spatial.py'
    spec=importlib.util.spec_from_file_location('action_training_recipe',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.action_margin_loss

def test_margin_rewards_correct_confidence_and_penalizes_wrong_confidence():
    loss=_loss();labels=torch.tensor([0.,1.]);weights=torch.ones(2)
    assert loss(torch.tensor([.05,.95]),labels,weights)==0
    assert loss(torch.tensor([.8,.2]),labels,weights)>loss(torch.tensor([.4,.6]),labels,weights)>0

def test_margin_ignores_ambiguous_transition_labels():
    loss=_loss();scores=torch.tensor([.99,.01],requires_grad=True)
    value=loss(scores,torch.tensor([.4,.6]),torch.ones(2))
    value.backward()
    assert value==0
    assert torch.equal(scores.grad,torch.zeros(2))
