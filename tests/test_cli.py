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
    result=cli.main(['--source',str(path),'--jsonl',str(tmp_path/'out.jsonl')])
    assert result==0
    rows=[json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(rows)==16
    assert rows[-2]['action']=='GO'
    assert rows[-1]['action']=='UNCERTAIN' and rows[-1]['reason']=='end_of_stream'
    assert [json.loads(x) for x in (tmp_path/'out.jsonl').read_text().splitlines()]==rows

def test_cli_invalid_input_emits_uncertain(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(cli,'Perception',FakePerception)
    assert cli.main(['--source',str(tmp_path/'missing.mp4')])==2
    assert json.loads(capsys.readouterr().out)['action']=='UNCERTAIN'
