"""Create evaluation figures using a headless Matplotlib backend."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config import Settings
from .data import Episode
from .evaluate import Evaluation
from .faults import FAULTS
from .grammar import Thresholds, check
from .symbols import FPS, SYM, runs, symbols

COLORS = {0: "#d9d9d9", 1: "#9ecae1", 2: "#fdae6b"}


def timeline(
    panels: list[tuple[Episode, str]], thr: Thresholds, settings: Settings, path: Path
) -> None:
    """Plot gripper readings, symbols and flags for one or more episodes."""
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(8, 2.2 * len(panels)), sharex=True, squeeze=False
    )
    for ax, (ep, title) in zip(axes[:, 0], panels, strict=True):
        S, A = ep["S"], ep["A"]
        times = np.arange(len(S)) / FPS
        for label, start, end in runs(symbols(S, A, settings)):
            ax.axvspan(start / FPS, end / FPS, color=COLORS[label], alpha=0.6, lw=0)
        ax.plot(times, S[:, 5], color="black", lw=1.5)
        ax.plot(times, A[:, 5], "--", color="#555555", lw=1)
        _, flags, _ = check(S, A, thr, settings)
        for kind, time, _ in flags:
            ax.axvline(time, color="#a51616", lw=1)
            ax.annotate(
                kind,
                (time, 0.8),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                color="#a51616",
                fontsize=8,
            )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Gripper")
    handles = [Patch(color=COLORS[label], label=name) for label, name in SYM.items()]
    handles.extend(
        [
            Line2D([], [], color="black", label="Measured"),
            Line2D([], [], color="#555555", ls="--", label="Commanded"),
        ]
    )
    fig.legend(handles=handles, loc="upper center", fontsize=8, ncols=5, frameon=False)
    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_evaluation(evaluation: Evaluation, out: Path) -> None:
    """Write the example timeline and held-out recall figure."""
    real = evaluation.clean[0]
    dropped = next(ep for ep in evaluation.faulty if ep["kind"] == "drop")
    timeline(
        [(real, f"Episode {real['id']}"), (dropped, "Same episode with an injected drop")],
        evaluation.thresholds,
        evaluation.settings,
        out / "fig_timeline.png",
    )

    per_fault = evaluation.results["fault_test"]["per_fault"]
    x = np.arange(len(FAULTS))
    fig, ax = plt.subplots(figsize=(8, 2.7))
    rules = [per_fault[k]["rules_right_type"] / per_fault[k]["n"] for k in FAULTS]
    forest = [per_fault[k]["baseline_detected"] / per_fault[k]["n"] for k in FAULTS]
    ax.bar(x - 0.2, rules, 0.4, label="Rules (correct label)", color="#2b8cbe")
    ax.bar(x + 0.2, forest, 0.4, label="Isolation Forest (any flag)", color="#9b9b9b")
    ax.set_xticks(x, [kind.replace("_", " ") for kind in FAULTS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share caught")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_recall.png", dpi=180)
    plt.close(fig)
    plot_confusion(evaluation, out / "fig_confusion.png")
    plot_sensitivity(evaluation, out / "fig_sensitivity.png")


def plot_confusion(evaluation: Evaluation, path: Path) -> None:
    """Plot label shares with pointwise episode-bootstrap intervals."""
    confusion = evaluation.results["fault_test"]["classification"]["confusion"]
    shares = np.array(confusion["row_fraction"])
    fig, ax = plt.subplots(figsize=(11, 6.2))
    matrix = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(
        np.arange(shares.shape[1]),
        [name.replace("_", "\n") for name in confusion["predicted_labels"]],
    )
    ax.set_yticks(
        np.arange(shares.shape[0]), [name.replace("_", " ") for name in confusion["true_labels"]]
    )
    ax.set_xlabel("Flags emitted by the rules")
    ax.set_ylabel("Injected fault or unmodified episode")
    ax.set_title("Fraction of trials by label (95% episode-bootstrap intervals)")
    for (row, col), share in np.ndenumerate(shares):
        lower, upper = confusion["cell_cis"][row][col]
        if upper > 0:
            ax.text(
                col,
                row,
                f"{share:.0%}\n[{lower:.0%}, {upper:.0%}]",
                ha="center",
                va="center",
                color="white" if share > 0.55 else "#14273d",
                fontsize=8,
            )
    fig.colorbar(matrix, ax=ax, shrink=0.8, label="Trial share within true label")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_sensitivity(evaluation: Evaluation, path: Path) -> None:
    """Show correct-label recall and false-alarm rates across the cutoff sweep."""
    sweep = evaluation.results["threshold_sensitivity"]
    axes_data = [
        ("Correctly labeled faults", "correct_labels", "faulty_trials", "Blues"),
        ("Unmodified holdouts flagged", "false_alarms", "clean_trials", "Oranges"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (title, metric, denominator, palette) in zip(axes, axes_data, strict=True):
        fractions = np.array(sweep[metric]) / sweep[denominator]
        vmax = max(float(fractions.max()), 0.01)
        chart = ax.imshow(fractions, cmap=palette, vmin=0, vmax=vmax, origin="lower", aspect="auto")
        ax.set_xticks(range(len(sweep["open_cmd"])), [f"{v:g}" for v in sweep["open_cmd"]])
        ax.set_yticks(range(len(sweep["hold_gap"])), [f"{v:g}" for v in sweep["hold_gap"]])
        ax.set_xlabel("OPEN_CMD")
        ax.set_title(title)
        row_ref = sweep["hold_gap"].index(sweep["reference_hold_gap"])
        col_ref = sweep["open_cmd"].index(sweep["reference_open_cmd"])
        ax.add_patch(
            plt.Rectangle(
                (col_ref - 0.49, row_ref - 0.49), 0.98, 0.98, fill=False, edgecolor="#1e6864", lw=2
            )
        )
        for (row, col), value in np.ndenumerate(fractions):
            ax.text(
                col,
                row,
                f"{value:.0%}",
                ha="center",
                va="center",
                color="white" if value > 0.58 * vmax else "#14273d",
            )
        fig.colorbar(chart, ax=ax, label="Trial share")
    axes[0].set_ylabel("HOLD_GAP")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
