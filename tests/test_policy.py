import numpy as np
import pytest
from nesy_stop_go.policy import Controller, PolicyConfig, score_probabilities
from nesy_stop_go.network import CONCEPT_NAMES

def concepts(**kwargs):
    c=dict.fromkeys(CONCEPT_NAMES,0.);c.update(kwargs);return c

def run(controller, end, fn, hz=10, start=0.):
    result=[]
    for t in np.arange(start,end+1e-6,1/hz):
        c,e=fn(float(t))
        result.append(controller.update(c,float(t),e))
    return result

def test_curb_stops_and_requires_resume_after_minimum_pause():
    p=Controller()
    results=run(p,7,lambda t:(concepts(at_curb=.95 if t>=2 else 0.),{}))
    assert results[-1]['action']=='STOP'
    assert results[-1]['await_operator_resume']
    p.operator_resume()
    r=run(p,8.2,lambda t:(concepts(at_curb=.95),{}),start=7.1)
    assert r[-1]['action']=='GO'
    # No repeated curb event while the same curb remains visible.
    assert all(x['phase']=='READY' for x in r)

def test_early_resume_does_not_skip_three_second_pause():
    p=Controller()
    run(p,2.4,lambda t:(concepts(at_curb=.9 if t>=2 else 0),{}));p.operator_resume()
    r=run(p,5.2,lambda t:(concepts(at_curb=.9),{}),start=2.5)
    assert all(x['action']=='STOP' for x in r)

def test_arrive_green_wait_red_then_next_green():
    p=Controller()
    def scene(t):
        return concepts(at_curb=.95 if t>=2 else 0,signal_relevant=.95,signal_green=1. if t<6 or t>=10 else 0,signal_red=1. if 6<=t<10 else 0),{}
    r=run(p,13,scene)
    assert next(x for x in r if x['timestamp_s']>=3)['await_red']
    assert all(x['action']=='STOP' for x in r if 3<=x['timestamp_s']<11)
    assert r[-1]['action']=='GO'
    assert any(x['await_next_green'] for x in r)

def test_arrive_red_wait_next_green_and_minimum_pause():
    p=Controller()
    r=run(p,9,lambda t:(concepts(at_curb=.9 if t>=2 else 0,signal_relevant=.9,signal_red=1. if t<5 else 0,signal_green=1. if t>=5 else 0),{}))
    assert r[-1]['action']=='GO'
    assert any(x['await_next_green'] for x in r)
    assert not any(x['await_red'] for x in r)

def test_far_signal_does_not_arm_wait():
    # A distant signal is not yet relevant to the robot's current crossing.
    r=run(Controller(),8,lambda t:(concepts(signal_red=1.,signal_relevant=0.),{}))
    assert r[-1]['action']=='GO';assert all(x['phase']=='READY' for x in r)

def test_in_path_obstacles_do_not_trigger_stop():
    r_ctrl = run(Controller(), 4, lambda t: (concepts(person_in_path=.95, vehicle_in_path=.95, object_in_path=.95), {}))
    assert r_ctrl[-1]['action'] == 'GO' and all(x['phase'] == 'READY' for x in r_ctrl)
    r_probs = score_probabilities(concepts(person_in_path=.95, vehicle_in_path=.95, object_in_path=.95))
    assert r_probs['go'] == 1.0 and r_probs['stop'] == 0.0 and r_probs['reason'] == 'clear'

def test_white_line_pause_after_near_line_leaves_view():
    def scene(t):
        return concepts(),{'line_near':1<=t<2,'line_visible':1<=t<2}
    r=run(Controller(),6,scene)
    assert all(x['phase']=='READY' for x in r if x['timestamp_s']<2)
    assert r[-1]['await_operator_resume']
    assert r[-1]['reason']=='white_line'

def test_crosswalk_suppresses_white_line_pause():
    r=run(Controller(),6,lambda t:(concepts(),{'line_near':1<=t<2,'line_visible':1<=t<2,'crosswalk':True}))
    assert all(x['phase']=='READY' for x in r);assert r[-1]['action']=='GO'

def test_gap_does_not_clear_operator_latch():
    p=Controller();run(p,3,lambda t:(concepts(at_curb=.9),{}))
    assert p.stale(10)['action']=='UNCERTAIN'
    assert p.update(concepts(),11)['await_operator_resume']

def test_resume_event_before_wait_is_not_banked():
    p=Controller();p.operator_resume();r=run(p,6,lambda t:(concepts(at_curb=.9),{}))
    assert r[-1]['action']=='STOP'

def test_invalid_values_and_conflicting_signal_do_not_authorize_go():
    p=Controller()
    with pytest.raises(ValueError):p.update(concepts(at_curb=float('nan')),0.)
    r=p.update(concepts(signal_red=1.,signal_green=1.),0.)
    assert r['raw_action']=='UNCERTAIN'
    with pytest.raises(ValueError):p.update(concepts(),-1.)
    with pytest.raises(ValueError):PolicyConfig(minimum_pause_s=-1.)


def test_score_probabilities_omits_command_and_reports_reason():
    r_wl = score_probabilities(concepts(white_line_visible=0.9, looking_at_crossing=0.9))
    assert 'action' not in r_wl and 'raw_action' not in r_wl
    assert r_wl['mode'] == 'probabilities_only'
    assert r_wl['stop'] > 0.7 and r_wl['go'] < 0.3
    assert r_wl['reason'] == 'white_line'

    r_sig = score_probabilities(concepts(signal_red=0.95, signal_relevant=0.95, at_curb=0.95))
    assert r_sig['reason'] == 'signal_stop'

    r_green_curb = score_probabilities(concepts(signal_green=0.9, signal_relevant=0.8, at_curb=0.8))
    assert r_green_curb['go'] > 0.7 and r_green_curb['stop'] < 0.3
    assert r_green_curb['reason'] == 'clear'

    r_unsig_curb = score_probabilities(concepts(at_curb=0.85, signal_relevant=0.0))
    assert r_unsig_curb['stop'] > 0.8 and r_unsig_curb['reason'] == 'at_curb'

    r_dark_sig_curb = score_probabilities(concepts(at_curb=0.85, signal_relevant=0.9, signal_red=0.0, signal_green=0.0))
    assert abs(r_dark_sig_curb['stop'] + r_dark_sig_curb['go'] - 1.0) < 1e-6 and r_dark_sig_curb['reason'] == 'signal_stop'

    r_irrel_green_curb = score_probabilities(concepts(at_curb=0.85, signal_relevant=0.0, signal_green=0.95))
    assert r_irrel_green_curb['stop'] > 0.8 and r_irrel_green_curb['reason'] == 'at_curb'

    r_clear = score_probabilities(concepts())
    assert r_clear['reason'] == 'clear' and r_clear['go'] == 1.0 and r_clear['stop'] == 0.0


@pytest.mark.parametrize('hz',[5,10,20,40])
def test_signal_protocol_uses_seconds_at_different_rates(hz):
    p=Controller()
    r=run(p,13,lambda t:(concepts(at_curb=.95 if t>=2 else 0,signal_relevant=.95,signal_green=1. if t<6 or t>=10 else 0,signal_red=1. if 6<=t<10 else 0),{}),hz=hz)
    after=[x for x in r if x['timestamp_s']>=10 and x['action']=='GO']
    assert 12-1e-6<=after[0]['timestamp_s']<=12+2/hz+1e-6


def test_curb_dropout_during_wait_does_not_rearm_same_stop():
    p=Controller();run(p,4,lambda t:(concepts(at_curb=.95),{}))
    run(p,7,lambda t:(concepts(),{}),start=4.1)
    run(p,8,lambda t:(concepts(at_curb=.95),{}),start=7.1)
    p.operator_resume()
    r=run(p,10,lambda t:(concepts(at_curb=.95),{}),start=8.1)
    assert r[-1]['action']=='GO'


def test_missing_frames_cannot_be_a_white_line_loss():
    p=Controller();run(p,1,lambda t:(concepts(),{'line_near':True,'line_visible':True}))
    p.stale(3.)
    r=run(p,6,lambda t:(concepts(),{}),start=4.)
    assert all(x['phase']=='READY' for x in r)


def motion_scene(t, moving, **kwargs):
    return concepts(at_curb=.95, **kwargs), {'robot_moving':moving,'motion_timestamp_s':t}


def test_curb_latch_clears_after_observed_stop_then_motion():
    p=Controller()
    run(p,2,lambda t:motion_scene(t,True))
    assert p.phase=='WAIT_OPERATOR'  # approach movement cannot release it
    run(p,3,lambda t:motion_scene(t,False),start=2.1)
    assert p.standstill_seen
    r=run(p,4.5,lambda t:motion_scene(t,True),start=3.1)
    assert any(x['motion_resume'] for x in r)
    assert r[-1]['action']=='GO' and not r[-1]['await_operator_resume']
    assert all(x['phase']=='READY' for x in r if x['timestamp_s']>=3.5)


def test_actual_resumption_clears_latch_even_before_command_dwell_finishes():
    p=Controller()
    run(p,1,lambda t:motion_scene(t,False))
    r=run(p,1.5,lambda t:motion_scene(t,True),start=1.1)
    assert r[-1]['phase']=='READY'  # actual resumption, not early GO authorization
    assert r[-1]['action']=='STOP'  # GO still needs its own confirmation


@pytest.mark.parametrize('green',[False,True])
def test_movement_never_clears_traffic_light_wait(green):
    p=Controller()
    c={'signal_relevant':1.,'signal_red':0. if green else 1.,'signal_green':1. if green else 0.}
    run(p,2,lambda t:motion_scene(t,False,**c))
    r=run(p,5,lambda t:motion_scene(t,True,**c),start=2.1)
    assert r[-1]['action']=='STOP'
    assert r[-1]['phase'] in ['WAIT_RED','WAIT_GREEN']
    assert not any(x['motion_resume'] for x in r)


@pytest.mark.parametrize('kind',['missing','stale','future','unknown','spike'])
def test_unreliable_movement_cannot_clear_curb_latch(kind):
    p=Controller();run(p,2,lambda t:motion_scene(t,False))
    def scene(t):
        e={} if kind=='missing' else {'robot_moving':True,'motion_timestamp_s':t-1 if kind=='stale' else t+1 if kind=='future' else t}
        if kind=='unknown':e['robot_moving']=None
        if kind=='spike':e['robot_moving']=t<2.3
        return concepts(at_curb=.95),e
    r=run(p,4,scene,start=2.1)
    assert r[-1]['await_operator_resume']


def test_movement_release_clears_even_with_in_path_concept():
    p=Controller();run(p,2,lambda t:motion_scene(t,False))
    r=run(p,3.5,lambda t:motion_scene(t,True,person_in_path=.9,object_in_path=.9),start=2.1)
    assert any(x['motion_resume'] for x in r)
    assert r[-1]['phase']=='READY' and r[-1]['action']=='GO'


def test_movement_does_not_clear_white_line_only_latch():
    p=Controller();run(p,4,lambda t:(concepts(),{'line_near':t<1,'line_visible':t<1,'robot_moving':False,'motion_timestamp_s':t}))
    r=run(p,6,lambda t:(concepts(),{'robot_moving':True,'motion_timestamp_s':t}),start=4.1)
    assert r[-1]['await_operator_resume'] and r[-1]['reason']=='white_line'



def test_white_line_wait_at_confirmed_curb_can_acknowledge_movement():
    p=Controller()
    run(p,4,lambda t:(concepts(at_curb=.95 if t>=3 else 0),{'line_near':t<1,'line_visible':t<1,'robot_moving':False,'motion_timestamp_s':t}))
    assert p.stop_reason=='white_line' and p.curb_stop_confirmed
    r=run(p,5.5,lambda t:motion_scene(t,True),start=4.1)
    assert r[-1]['phase']=='READY' and r[-1]['action']=='GO'


def test_signal_go_requires_green_even_when_red_missing():
    missing = score_probabilities(concepts(signal_relevant=1., at_curb=1.))
    assert missing['stop'] == 1. and missing['go'] == 0.
    green = score_probabilities(concepts(signal_relevant=1., at_curb=1., signal_green=1.))
    assert green['go'] == 1. and green['stop'] == 0.

def test_signal_go_does_not_depend_on_not_red():
    low_red = score_probabilities(concepts(signal_relevant=1., signal_green=.8, signal_red=0.))
    high_red = score_probabilities(concepts(signal_relevant=1., signal_green=.8, signal_red=.9))
    assert low_red['go'] == high_red['go']
    assert low_red['stop'] == high_red['stop']
