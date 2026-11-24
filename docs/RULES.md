# Concepts, logic and temporal states

## Perception

| Atom | Method |
|---|---|
| signal_red, signal_green | A shared trained crop/context neural head over pedestrian-signal proposals. Signed evidence makes red and green mutually exclusive. No signal proposals gives both zero. |
| signal_relevant | Learned full-image/context head, gated by signal candidate presence, with learned depth-context correction. |
| at_curb | Learned full-image, ground-crop, curb-feature and box-context head, with depth-context correction. Intended to indicate a departure-side stop position; errors remain. |
| person_in_path | Confidence-weighted geometric/depth calculation with shared monotonic calibration. |
| vehicle_in_path | Same calculation for bicycle/car/motorbike/bus/train/truck/bicycler classes. |
| object_in_path | Maximum of calibrated person, vehicle and static obstacle support. |
| white_line_visible | White-line detection confidence multiplied by a normalized bottom-position term. |

Static support uses bollard, pole, fence and safety-cone classes. The detector retains up to five candidates per class. A separate static support value is exposed to the controller so a person stop is not accidentally treated as a static-object latch.

There is no image-to-action classifier bypassing these atoms. The runtime does not retrain anything. The depth student is inside the checkpoint; its camera-specific scale is not an independent physical range measurement.

## Fuzzy operators

AND(a,b) = a × b

OR(a,b) = 1 − (1−a) × (1−b)

NOT(a) = 1−a

signal_stop = signal_red ∧ signal_relevant ∧ at_curb

STOP = object_in_path ∨ signal_stop ∨ curb_stop ∨ held_stop

GO = ¬object_in_path ∧ ¬signal_stop ∧ ¬curb_stop ∧ ¬held_stop

`curb_stop` applies only while the curb event is armed. `held_stop` is the symbolic wait state. No softmax is used. A decision requires its score to be at least 0.5 and the opposing score below 0.5; ties/conflicts are UNCERTAIN.

## Seconds, not samples

| Parameter | Default |
|---|---:|
| STOP evidence | 0.3 s |
| GO evidence | 1.0 s |
| Color confirmation | 1.0 s |
| Curb event confirmation | 0.3 s, overlaps action confirmation |
| Minimum curb/line pause | 3.0 s after confirmed STOP output |
| Curb rearm | 2.0 s below 0.2 |
| Near-line confirmation | 0.3 s |
| Line missing confirmation | 0.3 s |
| Additional delay after confirmed line loss | 0.3 s |
| Missing-observation gap | 1.5 s resets short evidence, never clears a wait |
| Live frame freshness | 0.5 s |

Discrete observation times can add up to an update interval to a threshold crossing. Duplicate timestamps add no time. Uncertain intervals pause action evidence. A later opposite decisive vote resets the pending transition.

## Crossing protocol

1. A stable curb or white-line stop-position event arms the pause.
2. If a relevant pedestrian signal is present there, a confirmed red is required before green can release the wait. Initial green is not permission to depart.
3. After red, subsequent green must remain confirmed for one second.
4. The minimum pause must have elapsed and the path must be clear. Then GO still needs its one-second action confirmation.
5. An operator event never overrides this red/green sequence.

The signal context is armed at the stop position, rather than remembered indefinitely from a far-away light. Signal evidence acquired while waiting at a curb can promote a non-signal wait to a signal wait. Detection dropout does not clear a wait.

## Other stops

- Non-signal curb and white-line stops require operator resume after the minimum pause, with the physical curb-resume acknowledgment below.
- Person-only stops are transient and clear without operator authorization once the obstacle clears and GO confirms.
- Vehicle/static stops are latched by default, consistent with the operator-resume experiment protocol; the Python `PolicyConfig` can disable those two latch types explicitly.
- Resume events are only accepted while a non-signal wait exists. They are not banked for future stops.
- A latched stop never releases while object_in_path is active.

## White-line position

A class-9 box is "near" when confidence ≥0.15 and its bottom reaches 92% of image height. The line must be seen near for 0.3 s, then disappear for 0.3 s, then an additional 0.3 s elapses before the stop-position event. This is image-position logic, not metric curb distance or a newly trained stop-position head. A visible class-10 crosswalk near the foreground (confidence ≥0.3, bottom ≥55%) suppresses line triggers, including two seconds after its disappearance. Missing camera frames do not count as a line disappearing.

## Remaining limits

Curb entry versus opposite-side exit is not reliably solved by this checkpoint. Re-arming after a cleared curb prevents repeated requests at the same detected curb; it does not establish crossing direction. Painted edges, curb distance and line loss can still be misclassified. A missing signal can leave the system waiting for operator input. These outcomes are exposed through concepts and phases rather than hidden.


## Physical curb-resume acknowledgment

Only a `WAIT_OPERATOR` caused by a curb/line stop, with confirmed curb presence and a confirmed STOP output, is eligible. A line stop that is also at a confirmed curb qualifies; a line-only stop does not. Causal measured feedback must show 0.3 s of standstill and then 0.3 s of movement. Each sample must be no more than 0.5 s old. This clears the curb latch as an acknowledgment of actual external resumption, even before the commanded minimum dwell has elapsed. It never commands early departure from rest. GO confirmation and independent obstacle scores remain in force, and the consumed curb stays disarmed until cleared. Movement during approach, stale/unknown feedback and brief motion spikes cannot release the wait. Traffic-light waits and white-line-only/vehicle/static waits retain their existing release rules. No speed feature or image motion is added to the neural network.
