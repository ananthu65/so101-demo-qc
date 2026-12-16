# SO-101 Demo QC

This CPU-only checker audits teleoperated pick-and-place demonstrations before they go into a training set. It reads measured joints and operator commands, labels the gripper phases, and flags missed grasps, drops, regrasping, incomplete runs, pauses, and glitches with a reason and timestamp.

## How it works

When a closed command leaves a gap between the commanded and measured gripper positions, an object may be blocking the fingers. The checker uses that gap to infer a hold from joint telemetry alone, so it needs no camera.

Each frame becomes **EMPTY**, **OPEN**, or **HOLD**. After smoothing brief flickers, the expected sequence is `EMPTY → OPEN → HOLD → OPEN → EMPTY` (rest, reach, hold, release, return). A transition from HOLD to EMPTY without an OPEN command signals a possible drop. Motion thresholds flag unusually long pauses and single-joint spikes relative to a local median.

## Quick start

Use Python 3.13.

```sh
pip install -r requirements.txt
python scripts/fetch_data.py
python run.py
```

Use `python scripts/fetch_data.py --resume` to reuse valid cached pages. The runner defaults to `--data data/pages --out outputs`. Edit [config.yaml](config.yaml) or pass `--config` with a YAML file of threshold overrides. Fault variants are built using the repository defaults so the ground truth stays fixed across overrides. It writes [JSON results](outputs/results.json), a [Markdown report](outputs/results.md), and figures.

To inspect one recording, run `python run.py --episode 33`. The command prints its phases and flags and writes `outputs/episode_33.png`.

## Results

The canonical sequence occurred in **48 of 50** recordings. Motion thresholds were fitted on the even-numbered episodes. Faults were injected into copies of the odd-numbered episodes, and the unmodified versions served as clean holdouts for false-alarm accounting.

The rules assigned the correct label to **145 of 150** injected faults. Isolation Forest flagged **34 of 150** as anomalous. The Isolation Forest cutoff was chosen to match the rules’ false-alarm count on the unmodified holdouts, and each flagged **1 of 25**. The rules predict a fault type, while Isolation Forest produces a generic anomaly score.

| Injected fault | Rules, correct label | Isolation Forest, any flag |
| --- | ---: | ---: |
| Missed grasp | 25/25 | 2/25 |
| Drop | 25/25 | 0/25 |
| Regrasp | 20/25 | 3/25 |
| Pause | 25/25 | 13/25 |
| Glitch | 25/25 | 9/25 |
| Incomplete | 25/25 | 7/25 |

![Gripper commands and measurements in an unmodified demonstration and its injected-drop variant](outputs/fig_timeline.png)

![Share of injected faults found by the rules and Isolation Forest](outputs/fig_recall.png)

The [results report](outputs/results.md) gives per-fault precision and recall with bootstrap confidence intervals. The confusion matrix splits a trial’s weight evenly across its distinct flags and resamples whole source episodes with all their fault variants.

![Episode-cluster bootstrap confusion matrix for the rules](outputs/fig_confusion.png)

### Learned baseline

Logistic regression pools windowed joint features and trains on even episodes and their injected variants. On the same odd episodes it correctly labeled **144 of 150** faults and flagged **1 of 25** unmodified holdouts. It predicts the most probable class using training-fit scaling and weights. The [per-fault comparison](outputs/results.md) includes the rules, which correctly labeled 145 faults with 1 alarm on the unmodified holdouts.

## Threshold sensitivity

The sweep changes the commanded opening and gripper gap cutoffs while reusing the same injected trials. Motion limits are refitted on the even episodes at each grid point. The plot shows how correctly labeled fault recall and alarms on unmodified holdouts respond to the two cutoffs.

![Held-out recall and false-alarm rate across the gripper thresholds](outputs/fig_sensitivity.png)

## What changed after the first pilot

The original smoothing erased some quick release commands and incorrectly flagged drops. Allowing shorter OPEN runs kept those releases visible to the grammar.

The pilot’s jump detector found **12 of 25** glitches. The default median-residual detector found **25 of 25** on the same trials. Both methods recorded zero glitch flags on the unmodified holdouts. This improvement is specific to the injected, brief joint spikes. The [results](outputs/results.json) record both methods, and setting `glitch_method: jump` in YAML selects the pilot rule.

## Streaming replay

Run `python run.py --stream` for held-out streaming results or add `--episode 33` to see a recording’s alerts. The online checker consumes frames in order, confirms symbols as their runs grow and emits the first alert of each type. Its median filter waits for nearby frames, and incomplete recordings can be flagged when the stream ends.

It detected **144 of 150** injected faults by type at or after their onset and flagged **1 of 25** unmodified holdouts. Median alert delay was **0.1 s** for detected glitches. The [results report](outputs/results.md) gives delays by fault type and counts alerts emitted before the injected onset separately.

## Limits

Injected faults are cleaner than real failures. This study covers one task on one robot, and the dataset has no human-labeled real failures. The unmodified recordings are treated as clean for the test, so a counted false alarm can still be worth reviewing.

## Development

```sh
pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

## Dataset credit

LeRobot provides [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace) under Apache-2.0. The dataset card names the capture metadata’s robot type as `so100_follower`. The project name follows the dataset identifier. The checker code is [MIT-licensed](LICENSE).
