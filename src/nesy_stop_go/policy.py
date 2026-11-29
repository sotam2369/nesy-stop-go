"""Timestamp-based experimental controller on top of learned concepts.

No image, filename, sample count or recording identity is used here.
Optional timestamped physical motion feedback is used only to acknowledge curb resume.
"""
from dataclasses import asdict, dataclass
import math
from .detector import iou
from .network import CONCEPT_NAMES
from .timing import TimeActionFilter

@dataclass(frozen=True)
class PolicyConfig:
    threshold: float = .5
    stop_confirm_s: float = .3
    go_confirm_s: float = 1.
    color_confirm_s: float = 1.
    red_detection_grace_s: float = 1.0
    curb_confirm_s: float = .3
    minimum_pause_s: float = 3.
    curb_rearm_s: float = 2.
    line_confirm_s: float = .3
    line_lost_s: float = .3
    line_after_loss_s: float = .3
    maximum_gap_s: float = 1.5
    motion_confirm_s: float = .3
    motion_feedback_max_age_s: float = .5
    latch_vehicle: bool = True
    latch_static: bool = True

    def __post_init__(self):
        if not 0 < self.threshold < 1: raise ValueError('threshold must be between 0 and 1')
        for key, value in asdict(self).items():
            if key.endswith('_s') and (not math.isfinite(value) or value < 0): raise ValueError(key)
        if self.maximum_gap_s <= 0: raise ValueError('maximum_gap_s must be positive')

class DurationGate:
    def __init__(self): self.since = None
    def update(self, value, t, duration):
        if not value: self.since = None; return False
        if self.since is None: self.since = t
        return t-self.since+1e-6 >= duration
    def reset(self): self.since = None

def score_probabilities(concepts, evidence=None, threshold=.5):
    """Stateless, command-free STOP/GO probability scoring with stop reason; ignores resume/latches."""
    e = evidence or {}
    c = {k: float(concepts[k]) for k in CONCEPT_NAMES}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in c.values()):
        raise ValueError('concepts must be finite probabilities')
    red, green, relevant, curb = (c[k] for k in CONCEPT_NAMES[:4])
    obj = c['object_in_path']; person = c['person_in_path']; vehicle = c['vehicle_in_path']
    static = float(e.get('static_object_in_path', max(0., obj - max(person, vehicle))))
    if not math.isfinite(static) or not 0 <= static <= 1:
        raise ValueError('invalid static obstacle evidence')
    signal_stop = red * relevant * curb
    curb_stop = curb * (1. - green * relevant)
    white_line_stop = c['white_line_visible'] * c.get('looking_at_crossing', 0.)
    stop = 1. - (1. - obj) * (1. - signal_stop) * (1. - curb_stop) * (1. - white_line_stop)
    go = (1. - obj) * (1. - signal_stop) * (1. - curb_stop) * (1. - white_line_stop)
    obs_reason = 'person_in_path' if person >= max(vehicle, static) else 'vehicle_in_path' if vehicle >= static else 'object_in_path'
    candidates = [
        (signal_stop, 'signal_stop'),
        (white_line_stop, 'white_line'),
        (curb_stop, 'at_curb'),
        (obj, obs_reason),
    ]
    best_val, best_name = max(candidates, key=lambda x: x[0])
    if signal_stop >= threshold or (signal_stop >= threshold * 0.5 and signal_stop >= obj and signal_stop >= white_line_stop):
        reason = 'signal_stop'
    else:
        reason = best_name if (stop >= threshold or best_val >= threshold * 0.5) else 'clear'
    return {
        'mode': 'probabilities_only',
        'stop': stop,
        'go': go,
        'reason': reason,
        'concepts': c,
        'stop_terms': {
            'object_in_path': obj,
            'signal_stop': signal_stop,
            'curb_stop': curb_stop,
            'white_line_stop': white_line_stop,
        },
    }


class Controller:
    def __init__(self, config=None):
        self.config = config or PolicyConfig()
        c = self.config
        self.filter = TimeActionFilter(c.stop_confirm_s, c.go_confirm_s, c.maximum_gap_s)
        self.phase = 'READY'
        self.last_t = None; self.last_result = None
        self.curb_gate = DurationGate(); self.curb_clear = DurationGate()
        self.line_gate = DurationGate(); self.line_missing = DurationGate()
        self.crosswalk_clear = DurationGate()
        self.curb_armed = True; self.line_armed = False; self.line_position_since = None
        self.in_crosswalk = False; self.color_history = []
        self.red_track = None
        self.red_seen = False; self.pause_started = None; self.required_pause = 0.
        self.signal_crossing_completed = False
        self.resume_requested = False; self.stop_reason = None
        self.standstill_gate = DurationGate(); self.movement_gate = DurationGate(); self.standstill_seen = False; self.curb_stop_confirmed = False

    def operator_resume(self):
        """Explicit event for the current non-signal wait; never overrides a red signal."""
        if self.phase == 'WAIT_OPERATOR': self.resume_requested = True

    def reset(self):
        """Explicit new-run reset. Do not use this to simulate operator authorization."""
        self.__init__(self.config)

    def _clear_short_evidence(self):
        self.curb_gate.reset(); self.curb_clear.reset(); self.line_gate.reset()
        self.line_missing.reset(); self.crosswalk_clear.reset(); self.color_history.clear()
        self.red_track = None
        self.line_position_since = None; self.line_armed = False
        self.standstill_gate.reset(); self.movement_gate.reset()

    def stale(self, timestamp_s):
        """Missing frames invalidate the current output, preserving pending stop latches."""
        self._clear_short_evidence()
        return {'timestamp_s': float(timestamp_s), 'action': 'UNCERTAIN', 'raw_action': 'UNCERTAIN',
                'phase': self.phase, 'reason': 'no_fresh_frame', 'stop': None, 'go': None,
                'await_operator_resume': self.phase == 'WAIT_OPERATOR',
                'resume_requested': self.resume_requested, 'concepts': {}}

    def _pause(self, phase, reason, minimum):
        self.phase = phase; self.stop_reason = reason
        self.required_pause = minimum; self.pause_started = None; self.resume_requested = False
        self.standstill_seen = False; self.curb_stop_confirmed = False; self.standstill_gate.reset(); self.movement_gate.reset()

    def _tracked_red_confirmed(self, boxes, red, green, t):
        cfg = self.config
        if self.red_track is not None and t - self.red_track[2] > cfg.red_detection_grace_s:
            self.red_track = None
        if green >= cfg.threshold:
            self.red_track = None
            return False
        if not boxes:
            return False
        # The color score is frame-level. Link evidence only while a single
        # proposal can be associated with the same signal.
        if len(boxes) != 1:
            self.red_track = None
            return False
        box = boxes[0]
        since = t
        if self.red_track is not None:
            previous_box, previous_since, last_red = self.red_track
            if iou(box, previous_box) >= .3:
                since = previous_since
                self.red_track = (box, since, last_red)
            else:
                self.red_track = None
        # Weak frames can preserve the track, but only fresh red evidence
        # can extend its lifetime or confirm the crossing phase.
        if red < cfg.threshold:
            return False
        self.red_track = (box, since, t)
        return t - since + 1e-6 >= cfg.color_confirm_s

    def update(self, concepts, timestamp_s, evidence=None):
        t = float(timestamp_s); e = evidence or {}; cfg = self.config; th = cfg.threshold
        if not math.isfinite(t): raise ValueError('timestamp must be finite')
        c = {k: float(concepts[k]) for k in CONCEPT_NAMES}
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in c.values()): raise ValueError('concepts must be finite probabilities')
        if self.last_t is not None:
            if t < self.last_t: raise ValueError('timestamps must be chronological')
            if t == self.last_t: return self.last_result
            if t-self.last_t > cfg.maximum_gap_s: self._clear_short_evidence()
        self.last_t = t
        red, green, relevant, curb = (c[k] for k in CONCEPT_NAMES[:4])
        # An invalid external concept combination does not become a GO or clear a latch.
        if red > th and green > th:
            self.color_history.clear()
            self.red_track = None
            action = self.filter.update('UNCERTAIN', t)
            self.last_result = dict(timestamp_s=t, action=action, raw_action='UNCERTAIN', phase=self.phase,
                reason='conflicting_signal_concepts', stop=None, go=None, concepts=c,
                await_operator_resume=self.phase == 'WAIT_OPERATOR')
            return self.last_result
        self.color_history.append((t, red, green))
        while len(self.color_history) > 1 and self.color_history[1][0] <= t-cfg.color_confirm_s+1e-6:
            self.color_history.pop(0)
        covered = self.color_history[0][0] <= t-cfg.color_confirm_s+1e-6
        red_confirmed = covered and min(x[1] for x in self.color_history) >= th
        if 'signal_boxes' in e:
            tracked_red = self._tracked_red_confirmed(e['signal_boxes'], red, green, t)
            red_confirmed = red_confirmed or (self.phase == 'WAIT_RED' and tracked_red)
        green_confirmed = covered and min(x[2] for x in self.color_history) >= th
        stable_curb = self.curb_gate.update(curb >= th, t, cfg.curb_confirm_s)
        if self.curb_clear.update(self.phase == 'READY' and curb < .2, t, cfg.curb_rearm_s): self.curb_armed = True
        crosswalk = bool(e.get('crosswalk', False))
        if crosswalk: self.in_crosswalk = True; self.crosswalk_clear.reset()
        elif self.crosswalk_clear.update(True, t, cfg.curb_rearm_s): self.in_crosswalk = False
        # Crossing stripes must not create new white-line pauses halfway across.
        line_event = False
        if self.in_crosswalk:
            self.line_armed = False; self.line_position_since = None
            self.line_gate.reset(); self.line_missing.reset()
        else:
            if self.line_gate.update(bool(e.get('line_near', False)), t, cfg.line_confirm_s): self.line_armed = True
            lost = self.line_missing.update(not bool(e.get('line_visible', False)), t, cfg.line_lost_s)
            if self.line_armed and lost:
                if self.line_position_since is None: self.line_position_since = t
                line_event = t-self.line_position_since+1e-6 >= cfg.line_after_loss_s
            elif e.get('line_visible', False): self.line_position_since = None
        obj = c['object_in_path']; person = c['person_in_path']; vehicle = c['vehicle_in_path']
        static = float(e.get('static_object_in_path', max(0., obj-max(person, vehicle))))
        if not math.isfinite(static) or not 0 <= static <= 1: raise ValueError('invalid static obstacle evidence')
        signal_here = relevant >= th and max(red, green) >= th
        if self.phase == 'READY':
            if (stable_curb and self.curb_armed) or line_event:
                self.curb_armed = False; self.line_armed = False; self.line_position_since = None
                self.red_seen = bool(red_confirmed)
                self._pause('WAIT_GREEN' if signal_here and self.red_seen else 'WAIT_RED' if signal_here else 'WAIT_OPERATOR',
                            'white_line' if line_event else 'at_curb', cfg.minimum_pause_s)
            elif (cfg.latch_vehicle and vehicle >= th) or (cfg.latch_static and static >= th):
                self._pause('WAIT_OPERATOR', 'vehicle_in_path' if vehicle >= th else 'object_in_path', 0.)
        if self.phase == 'WAIT_OPERATOR' and self.stop_reason in ['at_curb','white_line'] and stable_curb:
            self.curb_stop_confirmed = True
        # Signal relevance starts a wait only at a verified curb/line position.
        if self.phase == 'WAIT_OPERATOR' and self.stop_reason in ['at_curb', 'white_line'] and signal_here:
            self.phase = 'WAIT_GREEN' if red_confirmed else 'WAIT_RED'
            self.red_seen = bool(red_confirmed); self.resume_requested = False
        if self.phase == 'WAIT_RED' and red_confirmed:
            self.red_seen = True; self.phase = 'WAIT_GREEN'
        # A real stop->movement transition acknowledges external/operator resume.
        # Never infer this from a GO prediction, optical flow, or a commanded speed.
        moving = e.get('robot_moving')
        motion_time = e.get('motion_timestamp_s')
        valid_motion = (type(moving) is bool and isinstance(motion_time, (int, float))
                        and math.isfinite(motion_time) and 0 <= t-motion_time <= cfg.motion_feedback_max_age_s)
        motion_resume = False
        eligible = self.phase == 'WAIT_OPERATOR' and self.curb_stop_confirmed and self.stop_reason in ['at_curb','white_line'] and self.pause_started is not None
        if eligible and valid_motion:
            if self.standstill_gate.update(not moving, t, cfg.motion_confirm_s): self.standstill_seen = True
            motion_resume = self.movement_gate.update(self.standstill_seen and moving, t, cfg.motion_confirm_s)
        else:
            self.standstill_gate.reset(); self.movement_gate.reset()
        elapsed = t-self.pause_started if self.pause_started is not None else 0.
        minimum_done = self.pause_started is not None and elapsed+1e-6 >= self.required_pause
        release = (self.phase == 'WAIT_GREEN' and self.red_seen and green_confirmed and minimum_done)
        release |= self.phase == 'WAIT_OPERATOR' and self.resume_requested and minimum_done
        if (release and obj < th) or motion_resume:
            if self.phase == 'WAIT_GREEN':
                self.signal_crossing_completed = True
            self.phase = 'READY'; self.pause_started = None; self.resume_requested = False; self.stop_reason = None
        # Product AND and probabilistic OR, applied only to concepts and state.
        signal_stop = red*relevant*curb
        curb_stop = curb if self.curb_armed else 0.
        white_line_stop = c['white_line_visible'] * c.get('looking_at_crossing', 0.)
        held_stop = 1. if self.phase != 'READY' else 0.
        stop = 1-(1-obj)*(1-signal_stop)*(1-curb_stop)*(1-white_line_stop)*(1-held_stop)
        go = (1-obj)*(1-signal_stop)*(1-curb_stop)*(1-white_line_stop)*(1-held_stop)
        raw = 'STOP' if stop >= th and go < th else 'GO' if go >= th and stop < th else 'UNCERTAIN'
        action = self.filter.update(raw, t)
        if action == 'STOP' and self.phase != 'READY' and self.pause_started is None: self.pause_started = t
        reason = self.stop_reason or ('person_in_path' if person >= th else 'vehicle_in_path' if vehicle >= th else 'object_in_path' if obj >= th else 'clear')
        self.last_result = dict(timestamp_s=t, action=action, raw_action=raw, stop=stop, go=go, concepts=c,
            phase=self.phase, reason=reason, pause_elapsed_s=0. if self.pause_started is None else max(0., t-self.pause_started),
            await_operator_resume=self.phase == 'WAIT_OPERATOR', resume_requested=self.resume_requested,
            resume_blocked_by_obstacle=obj >= th, red_seen=self.red_seen,
            await_red=self.phase == 'WAIT_RED', await_next_green=self.phase == 'WAIT_GREEN',
            signal_crossing_completed=self.signal_crossing_completed,
            motion_resume=motion_resume, standstill_seen=self.standstill_seen, motion_feedback_valid=valid_motion,
            stop_terms={'object_in_path':obj, 'signal_stop':signal_stop, 'curb_stop':curb_stop, 'white_line_stop':white_line_stop, 'held_stop':held_stop})
        return self.last_result
