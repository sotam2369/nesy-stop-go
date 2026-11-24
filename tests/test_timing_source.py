import queue
import cv2
import numpy as np
import pytest
from nesy_stop_go.timing import TimeActionFilter
from nesy_stop_go.source import VideoSource

@pytest.mark.parametrize('hz',[10,20,40])
def test_stop_point_three_go_one_second(hz):
    f=TimeActionFilter(state='GO');stops=[]
    for t in np.arange(0,2.5+1e-6,1/hz):
        a=f.update('STOP' if t<1 else 'GO',float(t))
        if a=='STOP':stops.append(float(t))
    assert stops[0]==pytest.approx(.3);assert f.state=='GO'

def test_unknown_and_duplicates_do_not_add_evidence():
    f=TimeActionFilter(state='GO')
    for _ in range(50):assert f.update('STOP',0.)=='GO'
    assert f.update('UNCERTAIN',.1)=='GO'
    assert f.update('UNCERTAIN',1.)=='GO'
    assert f.update('STOP',2.)=='GO'
    assert f.update('STOP',2.2)=='STOP'

def test_live_queue_is_bounded_and_keeps_newest():
    s=VideoSource.__new__(VideoSource);s.items=queue.Queue(maxsize=1)
    for i in range(100):s._put(i)
    assert s.items.qsize()==1;assert s.items.get_nowait()==99

def test_file_clock_does_not_depend_on_processing_time(tmp_path):
    path=tmp_path/'sample.avi'
    w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(64,48))
    assert w.isOpened()
    for _ in range(5):w.write(np.zeros((48,64,3),np.uint8))
    w.release();s=VideoSource(path);times=[]
    while True:
        f=s.read()
        if f is None:break
        times.append(f.timestamp_s)
    s.close();assert times==pytest.approx([0,.1,.2,.3,.4])
