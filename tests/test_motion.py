import json
from nesy_stop_go.motion import MotionFeedback

def test_csv_is_causal_and_ignores_ambiguous_speed(tmp_path):
    path=tmp_path/'motion.csv'
    path.write_text('camera_time_s,linear_mps\n1,0\n2,0.06\n3,0.2\n')
    m=MotionFeedback(csv_path=path)
    assert m.at(.9)=={}
    assert m.at(1.1)['robot_moving'] is False
    assert m.at(1.9)=={}
    assert m.at(2.1)=={}
    assert m.at(3.1)['robot_moving'] is True

def test_live_json_requires_fresh_measured_feedback(tmp_path):
    path=tmp_path/'motion.json';m=MotionFeedback(json_path=path)
    assert m.at(10)=={}
    path.write_text(json.dumps({'timestamp_s':10,'robot_moving':True}))
    assert m.at(9.9)=={};assert m.at(10.2)['robot_moving'] is True;assert m.at(11)=={}
    path.write_text('{partial')
    assert m.at(10.2)=={}


def test_live_feedback_buffers_a_causal_sample_when_latest_is_newer(tmp_path):
    path=tmp_path/'motion.json';m=MotionFeedback(json_path=path)
    path.write_text(json.dumps({'timestamp_s':10.,'robot_moving':False}))
    assert m.at(10.01)['robot_moving'] is False
    path.write_text(json.dumps({'timestamp_s':10.12,'robot_moving':True}))
    # Use the older measured sample for the earlier camera frame, never the future one.
    assert m.at(10.1)['robot_moving'] is False
    assert m.at(10.2)['robot_moving'] is True
