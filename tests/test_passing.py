import numpy as np
from nesy_stop_go.network import CONCEPT_NAMES
from nesy_stop_go.passing import PassingMonitor
from nesy_stop_go.policy import Controller


def _concepts(**kwargs):
    c = dict.fromkeys(CONCEPT_NAMES, 0.0)
    c.update(kwargs)
    return c


def _plate_det(box, digit_str, conf=0.9):
    probs = np.full((3, 10), 1e-3, dtype=np.float32)
    for i, ch in enumerate(digit_str):
        probs[i, int(ch)] = 0.99
    return {"box": box, "conf": conf, "digit_probs": probs}


def test_signal_crossing_arms_task_e_and_stops_after_first_report():
    ctrl = Controller()
    mon = PassingMonitor(img_w=960, focal_px=520.0, tts=False)

    # 1. Before crossing the signalized crosswalk: plates are ignored
    r0 = ctrl.update(_concepts(at_curb=0.95, signal_relevant=0.95, signal_red=1.0), 0.0)
    assert not r0["signal_crossing_completed"]
    assert not mon.is_armed(r0["signal_crossing_completed"])
    out0 = mon.update(0.0, r0["signal_crossing_completed"], [_plate_det([440, 300, 480, 335], "999")])
    assert out0["task_e_state"] == "WAITING_FOR_SIGNAL_CROSSING"
    assert out0["passing_report"] is None

    # 2. Complete red -> green crossing
    for t in np.arange(0.1, 3.6, 0.1):
        r = ctrl.update(_concepts(at_curb=0.95, signal_relevant=0.95, signal_red=1.0), float(t))
    assert r["phase"] == "WAIT_GREEN"
    assert not r["signal_crossing_completed"]

    for t in np.arange(3.6, 6.0, 0.1):
        r = ctrl.update(_concepts(at_curb=0.0, signal_relevant=0.0, signal_green=1.0), float(t))
    assert r["phase"] == "READY"
    assert r["signal_crossing_completed"] is True

    # 3. Now Task E is ARMED: oncoming robot #042 approaches and exits left
    assert mon.is_armed(r["signal_crossing_completed"])
    seq = [
        (6.1, [340, 320, 362, 338]),
        (6.2, [280, 335, 310, 360]),
        (6.3, [190, 355, 232, 390]),
        (6.4, [40, 380, 102, 432]),
    ]
    for t, box in seq:
        out = mon.update(t, True, [_plate_det(box, "042")])
        assert out["task_e_state"] == "ARMED"

    # After grace period, lateral exit confirms and reports #042
    out_done = mon.update(7.1, True, [])
    assert out_done["task_e_state"] == "REPORTED"
    assert out_done["passing_report"]["number"] == "042"

    # 4. Mechanism stops after first report: subsequent robots are ignored
    assert not mon.is_armed(True)
    out_next = mon.update(7.5, True, [_plate_det([400, 320, 450, 360], "123")])
    assert out_next["task_e_state"] == "REPORTED"
    assert out_next["passing_report"]["number"] == "042"
    assert out_next["passing_tracks"] == []


def test_following_robot_does_not_trigger_report():
    mon = PassingMonitor(img_w=960, focal_px=520.0, tts=False)
    for k in range(25):
        out = mon.update(k * 0.1, True, [_plate_det([465, 310, 491, 332], "315")])
        assert out["passing_report"] is None
    out_end = mon.update(4.0, True, [])
    assert out_end["task_e_state"] == "ARMED"
    assert out_end["passing_report"] is None


def test_border_clipped_partial_exit_preserves_number():
    mon = PassingMonitor(img_w=960, focal_px=520.0, tts=False)
    # Full plates during approach read 042; final half-clipped plate at left edge misreads 999
    seq = [
        (1.0, [300, 320, 330, 345], "042"),
        (1.1, [200, 340, 245, 378], "042"),
        (1.2, [80, 365, 145, 420], "042"),
        (1.3, [0, 385, 28, 440], "999"),
    ]
    for t, box, num in seq:
        mon.update(t, True, [_plate_det(box, num)])
    out = mon.update(2.0, True, [])
    assert out["task_e_state"] == "REPORTED"
    assert out["passing_report"]["number"] == "042"
