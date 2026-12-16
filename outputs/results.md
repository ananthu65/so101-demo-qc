# SO-101 demo checker results

lerobot/svla_so101_pickplace (Apache-2.0), 50 episodes, 11939 frames, 30 fps

Motion thresholds were fitted on 25 even-numbered episodes.

## Unmodified episodes

- Canonical phase sequences: 48/50
- Flagged recordings: 2
- Reach duration: 2.1 s (SD 0.37 s)
- Hold duration: 1.69 s (SD 0.37 s)
- Release return duration: 0.43 s (SD 0.04 s)
- Episode 32 (EMPTY > OPEN > HOLD > OPEN): incomplete at 9.0 s (episode ends in OPEN, not back at rest)
- Episode 33 (OPEN > EMPTY > OPEN > HOLD > OPEN > EMPTY): missed_grasp at 1.0 s (gripper closed fully after reaching: nothing grasped), pause at 0.0 s (arm still for 1.0 s in the middle of the task)

## Held-out fault injection

Rules flagged 1/25 unmodified holdouts. Isolation Forest flagged 1.

| Injected fault | Cases | Rules flagged | Correct label | Median onset error (s) | Isolation Forest flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| missed grasp | 25 | 25 | 25 | 0.0 | 2 |
| drop | 25 | 25 | 25 | 0.0 | 0 |
| regrasp | 25 | 20 | 20 | 0.0 | 3 |
| pause | 25 | 25 | 25 | 0.03 | 13 |
| glitch | 25 | 25 | 25 | 0.0 | 9 |
| incomplete | 25 | 25 | 25 | 0.0 | 7 |

Isolation Forest on 8 episode statistics. The strict score cutoff uses a quantile of clean holdout scores, targeting the rules' false-alarm rate with a minimum budget of one episode. Ties can reduce the observed rate.

### Fault classification

Precision includes flags from every trial, including unmodified holdouts. Intervals resample source episodes with all of their variants together.

| Fault | Precision (95% CI) | Recall (95% CI) |
| --- | ---: | ---: |
| missed grasp | 80.7% [58.1%, 100.0%] | 100.0% [100.0%, 100.0%] |
| drop | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| regrasp | 100.0% [100.0%, 100.0%] | 80.0% [64.0%, 96.0%] |
| pause | 80.7% [58.1%, 100.0%] | 100.0% [100.0%, 100.0%] |
| glitch | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| incomplete | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |

### Learned baseline

Logistic regression correctly labeled 144/150 faults and flagged 1/25 unmodified holdouts. The rules correctly labeled 145 with 1 alarms on the same holdouts.

| Injected fault | Logistic regression, correct label | Rules, correct label |
| --- | ---: | ---: |
| missed grasp | 25 | 25 |
| drop | 23 | 25 |
| regrasp | 23 | 20 |
| pause | 23 | 25 |
| glitch | 25 | 25 |
| incomplete | 25 | 25 |

### Glitch detector comparison

The pilot jump rule correctly flagged 12/25 injected glitches. The median residual flagged 25/25.
On 25 unmodified holdouts, the jump rule emitted 0 glitch alarms and the median residual emitted 0.

[Confusion matrix](fig_confusion.png)

[Threshold sensitivity](fig_sensitivity.png) reuses the same holdout trials at every grid point and refits motion limits on the even episodes.

## Streaming replay

Streaming caught 144/150 faults by type at or after the injected onset, and flagged 1/25 unmodified holdouts.
Delay is the time from injection to the first emitted alert of the correct type.

| Fault | Detected | Early matching alerts | Median delay (s) |
| --- | ---: | ---: | ---: |
| missed grasp | 24/25 | 1 | 0.267 |
| drop | 25/25 | 0 | 0.267 |
| regrasp | 20/25 | 0 | 0.267 |
| pause | 25/25 | 0 | 0.967 |
| glitch | 25/25 | 0 | 0.1 |
| incomplete | 25/25 | 0 | 0.0 |

## Limits

Injected faults are cleaner than real failures. The dataset covers one task on one robot, and the recordings have no human-labeled real failures.
