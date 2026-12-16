"""Write human-readable experiment summaries."""

from pathlib import Path

from .config import Settings
from .data import Episode
from .grammar import Thresholds, check


def write_markdown(results: dict, path: Path) -> None:
    """Write a compact Markdown view of the JSON results."""
    audit, test = results["real_audit"], results["fault_test"]
    lines = [
        "# SO-101 demo checker results",
        "",
        results["dataset"],
        "",
        f"Motion thresholds were fitted on {results['calibration_episodes']} even-numbered episodes.",
        "",
        "## Unmodified episodes",
        "",
        f"- Canonical phase sequences: {audit['canonical_parse']}/{audit['episodes']}",
        f"- Flagged recordings: {len(audit['flagged'])}",
    ]
    for name, stats in audit["phase_seconds_mean_sd"].items():
        if stats is not None:
            lines.append(
                f"- {name.replace('_', ' ').capitalize()} duration: {stats[0]} s (SD {stats[1]} s)"
            )
    for ep in audit["flagged"]:
        flags = ", ".join(f"{kind} at {time} s ({reason})" for kind, time, reason in ep["flags"])
        lines.append(f"- Episode {ep['episode']} ({ep['phases']}): {flags}")
    lines.extend(
        [
            "",
            "## Held-out fault injection",
            "",
            f"Rules flagged {test['false_alarms_on_clean']}/{test['heldout_clean_episodes']} "
            f"unmodified holdouts. Isolation Forest flagged {test['baseline_false_alarms_on_clean']}.",
            "",
            "| Injected fault | Cases | Rules flagged | Correct label | Median onset error (s) |"
            " Isolation Forest flagged |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for kind, scores in test["per_fault"].items():
        timing = scores["rules_median_onset_err_s"]
        lines.append(
            f"| {kind.replace('_', ' ')} | {scores['n']} | {scores['rules_detected']} | "
            f"{scores['rules_right_type']} | {timing if timing is not None else '—'} | "
            f"{scores['baseline_detected']} |"
        )
    lines.extend(
        [
            "",
            test["baseline_note"],
            "",
            "### Fault classification",
            "",
            "Precision includes flags from every trial, including unmodified holdouts. "
            "Intervals resample source episodes with all of their variants together.",
            "",
            "| Fault | Precision (95% CI) | Recall (95% CI) |",
            "| --- | ---: | ---: |",
        ]
    )
    for kind, metrics in test["classification"]["per_fault"].items():
        precision = format_interval(metrics["precision"], metrics["precision_ci"])
        recall = format_interval(metrics["recall"], metrics["recall_ci"])
        lines.append(f"| {kind.replace('_', ' ')} | {precision} | {recall} |")
    learned = results["learned_baseline"]
    if learned["available"]:
        rules_total = sum(row["rules_right_type"] for row in test["per_fault"].values())
        lines.extend(
            [
                "",
                "### Learned baseline",
                "",
                f"Logistic regression correctly labeled {learned['correct_labels']}/{learned['faulty_trials']} "
                f"faults and flagged {learned['false_alarms_on_clean']}/{learned['clean_trials']} "
                f"unmodified holdouts. The rules correctly labeled {rules_total} "
                f"with {test['false_alarms_on_clean']} alarms on the same holdouts.",
                "",
                "| Injected fault | Logistic regression, correct label | Rules, correct label |",
                "| --- | ---: | ---: |",
            ]
        )
        for kind, summary in learned["per_fault"].items():
            rules = test["per_fault"][kind]["rules_right_type"]
            lines.append(f"| {kind.replace('_', ' ')} | {summary['correct_labels']} | {rules} |")
    glitch = results["glitch_comparison"]
    jump, median = glitch["detectors"]["jump"], glitch["detectors"]["median_residual"]
    lines.extend(
        [
            "",
            "### Glitch detector comparison",
            "",
            f"The pilot jump rule correctly flagged {jump['glitches_found']}/{glitch['glitch_trials']} "
            f"injected glitches. The median residual flagged {median['glitches_found']}/{glitch['glitch_trials']}.",
            f"On {glitch['clean_trials']} unmodified holdouts, the jump rule emitted "
            f"{jump['glitch_alarms_on_clean']} glitch alarms and the median residual emitted "
            f"{median['glitch_alarms_on_clean']}.",
            "",
            "[Confusion matrix](fig_confusion.png)",
            "",
            "[Threshold sensitivity](fig_sensitivity.png) reuses the same holdout trials at every "
            "grid point and refits motion limits on the even episodes.",
            "",
            "## Streaming replay",
            "",
        ]
    )
    stream = results["streaming"]
    lines.extend(
        [
            f"Streaming caught {stream['detected']}/{stream['faulty_trials']} faults by type at or "
            f"after the injected onset, and flagged {stream['false_alarms_on_clean']}/"
            f"{stream['clean_trials']} unmodified holdouts.",
            "Delay is the time from injection to the first emitted alert of the correct type.",
            "",
            "| Fault | Detected | Early matching alerts | Median delay (s) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for kind, row in stream["per_fault"].items():
        delay = row["median_delay_s"]
        lines.append(
            f"| {kind.replace('_', ' ')} | {row['detected']}/{row['n']} | "
            f"{row['early_matching_alerts']} | {delay if delay is not None else '—'} |"
        )
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "Injected faults are cleaner than real failures. The dataset covers one task on one "
            "robot, and the recordings have no human-labeled real failures.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_interval(value: float | None, ci: list[float] | None) -> str:
    """Format a metric and its interval as percentages."""
    if value is None or ci is None:
        return "—"
    return f"{value:.1%} [{ci[0]:.1%}, {ci[1]:.1%}]"


def episode_summary(episode: Episode, thr: Thresholds, settings: Settings) -> str:
    """Format a selected episode's phases and timestamped flags."""
    phases, flags, labels = check(episode["S"], episode["A"], thr, settings)
    lines = [f"Episode {episode['id']}", "Phases: " + " > ".join(labels)]
    lines.extend(f"  {start:6.2f} to {end:6.2f} s  {name}" for name, start, end in phases)
    lines.append("Flags:" if flags else "No flags.")
    lines.extend(f"  {time:6.2f} s  {kind}: {reason}" for kind, time, reason in flags)
    return "\n".join(lines)
