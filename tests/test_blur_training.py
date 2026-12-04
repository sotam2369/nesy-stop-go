import sys
from pathlib import Path
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/spatial_curb'))
from blur_augment import motion_kernel,training_blurs,evaluation_blurs,teacher_consistency

def test_motion_kernels_preserve_brightness_and_direction():
    for angle in [0,25,45,90,135]:
        kernel=motion_kernel(9,angle)
        assert kernel.shape==(9,9)
        assert np.isclose(kernel.sum(),1.)
        assert np.all(kernel>=0)
    assert np.count_nonzero(motion_kernel(9,90)[:,4])==9
    assert np.count_nonzero(motion_kernel(9,0)[4,:])==9
    with pytest.raises(ValueError):motion_kernel(8,90)

def test_blur_views_are_deterministic_and_do_not_change_original():
    image=np.random.default_rng(4).integers(0,256,size=(45,67,3),dtype=np.uint8)
    original=image.copy();a=training_blurs(image,123);b=training_blurs(image,123)
    assert np.array_equal(image,original)
    assert len(a)==2
    assert all(x.dtype==image.dtype and x.shape==image.shape for x in a)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert any(not np.array_equal(x,image) for x in a)
    constant=np.full_like(image,127)
    assert all(np.array_equal(x,constant) for x in training_blurs(constant,1)+evaluation_blurs(constant))

def test_consistency_updates_student_without_training_teacher():
    student=torch.tensor([-2.,2.],requires_grad=True)
    teacher=torch.tensor([2.,-2.],requires_grad=True)
    loss=teacher_consistency(student,teacher,torch.ones(2));loss.backward()
    assert student.grad[0]<0 and student.grad[1]>0
    assert teacher.grad is None
