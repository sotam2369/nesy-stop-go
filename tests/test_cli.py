import json
import cv2
import numpy as np
from nesy_stop_go import cli
from nesy_stop_go.network import CONCEPT_NAMES

class FakePerception:
    def __init__(self,*a,**kw):pass
    def __call__(self,image):return dict.fromkeys(CONCEPT_NAMES,0.),{},[]

def test_cli_emits_json_only_and_invalidates_eof(tmp_path,monkeypatch,capsys):
    path=tmp_path/'input.avi'
    w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(64,48))
    for _ in range(15):w.write(np.zeros((48,64,3),np.uint8))
    w.release();monkeypatch.setattr(cli,'Perception',FakePerception)
    result=cli.main(['--controller-mode','--source',str(path),'--jsonl',str(tmp_path/'out.jsonl')])
    assert result==0
    rows=[json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(rows)==16
    assert rows[-2]['action']=='GO'
    assert rows[-1]['action']=='UNCERTAIN' and rows[-1]['reason']=='end_of_stream'
    assert [json.loads(x) for x in (tmp_path/'out.jsonl').read_text().splitlines()]==rows

def test_cli_invalid_input_emits_uncertain(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(cli,'Perception',FakePerception)
    assert cli.main(['--controller-mode','--source',str(tmp_path/'missing.mp4')])==2
    assert json.loads(capsys.readouterr().out)['action']=='UNCERTAIN'

def test_spatial_model_warms_before_capture_starts(tmp_path,monkeypatch,capsys):
    state={'warm':False}
    class SpatialPerception(FakePerception):
        spatial_curb=True
        def warmup(self):state['warm']=True
    source=cli.VideoSource
    def guarded_source(*args,**kwargs):
        assert state['warm'], 'Cold model initialization must not age live frames'
        return source(*args,**kwargs)
    path=tmp_path/'input.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(64,48))
    writer.write(np.zeros((48,64,3),np.uint8));writer.release()
    monkeypatch.setattr(cli,'Perception',SpatialPerception)
    monkeypatch.setattr(cli,'VideoSource',guarded_source)
    assert cli.main(['--source',str(path),'--max-frames','1'])==0
    assert state['warm']


def test_probability_mode_is_default_with_no_action_or_latch(tmp_path,monkeypatch,capsys):
    path=tmp_path/'input.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(64,48))
    for _ in range(15):writer.write(np.zeros((48,64,3),np.uint8))
    writer.release()
    monkeypatch.setattr(cli,'Perception',FakePerception)
    def controller_must_not_run(*args,**kwargs):
        raise AssertionError('Default probability mode must not update the controller')
    monkeypatch.setattr(cli.Controller,'update',controller_must_not_run)
    assert cli.main(['--source',str(path),'--annotated-output',str(tmp_path/'review.mp4')])==0
    rows=[json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(rows)==16
    assert all(r['mode']=='probabilities_only' and 'action' not in r and 'phase' not in r for r in rows)
    assert all(r['go']==1. and r['stop']==0. for r in rows[:-1])
    assert rows[-1]['stop'] is None and rows[-1]['go'] is None
    assert rows[-1]['reason']=='end_of_stream'
    assert abs(rows[-1]['timestamp_s']-rows[-2]['timestamp_s'])<1e-6
    assert rows[-1]['timestamp_s']>1.
    cap=cv2.VideoCapture(str(tmp_path/'review.mp4'))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==15
    cap.release()


def test_default_probability_input_error_has_no_action(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(cli,'Perception',FakePerception)
    assert cli.main(['--source',str(tmp_path/'missing.mp4')])==2
    row=json.loads(capsys.readouterr().out)
    assert row['mode']=='probabilities_only'
    assert row['stop'] is None and row['go'] is None and 'action' not in row


def test_probability_flag_compatibility_and_explicit_controller_mode():
    import pytest
    assert cli.parser().parse_args(['--source','0']).probabilities_only
    assert cli.parser().parse_args(['--source','0','--probabilities-only']).probabilities_only
    assert not cli.parser().parse_args(['--source','0','--controller-mode']).probabilities_only
    with pytest.raises(SystemExit):
        cli.parser().parse_args(['--source','0','--controller-mode','--probabilities-only'])
