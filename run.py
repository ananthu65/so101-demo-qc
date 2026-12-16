"""Run the SO-101 demonstration audit and held-out fault experiment."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    """Read command-line options and run the requested evaluation."""
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from so101qc.config import load_settings
    from so101qc.data import load
    from so101qc.evaluate import evaluate
    from so101qc.grammar import calibrate
    from so101qc.plots import plot_evaluation, timeline
    from so101qc.report import episode_summary, write_markdown
    from so101qc.stream import replay

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pages"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--config", type=Path, help="YAML overrides for the default thresholds")
    parser.add_argument("--episode", type=int, help="print the flags and plot one episode")
    parser.add_argument("--stream", action="store_true", help="display the frame-by-frame replay")
    parser.add_argument("--synthetic", action="store_true", help="label a smoke-test sample")
    args = parser.parse_args()
    try:
        episodes, rows = load(args.data)
        settings = load_settings(args.config)
        if args.episode is not None:
            selected = next((ep for ep in episodes if ep["id"] == args.episode), None)
            if selected is None:
                raise ValueError(f"Episode {args.episode} is absent from the input pages.")
            thr = calibrate([ep for ep in episodes if ep["id"] % 2 == 0], settings)
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / f"episode_{args.episode}.png"
            timeline([(selected, f"Episode {args.episode}")], thr, settings, path)
            print(episode_summary(selected, thr, settings))
            print(f"Batch timeline: {path}")
            if args.stream:
                print("Streaming alerts (emitted time, estimated event time):")
                events = list(replay(selected, thr, settings))
                for event in events:
                    print(
                        f"  {event.emitted_s:6.2f} s, {event.onset_s:6.2f} s  {event.kind}: {event.reason}"
                    )
                if not events:
                    print("  No alerts.")
            return
        evaluation = evaluate(episodes, rows, settings=settings, synthetic=args.synthetic)
        args.out.mkdir(parents=True, exist_ok=True)
        summary = json.dumps(evaluation.results, indent=2, allow_nan=False) + "\n"
        (args.out / "results.json").write_text(summary, encoding="utf-8")
        write_markdown(evaluation.results, args.out / "results.md")
        plot_evaluation(evaluation, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    test = evaluation.results["fault_test"]
    detected = sum(fault["rules_right_type"] for fault in test["per_fault"].values())
    total = sum(fault["n"] for fault in test["per_fault"].values())
    print(f"Correctly labeled faults: {detected} / {total}")
    print(
        f"Unmodified holdouts flagged: {test['false_alarms_on_clean']} / {test['heldout_clean_episodes']}"
    )
    audit = evaluation.results["real_audit"]
    print(f"Canonical: {audit['canonical_parse']} / {audit['episodes']}")
    if args.stream:
        stream = evaluation.results["streaming"]
        print(f"Streaming detections: {stream['detected']} / {stream['faulty_trials']}")
        for kind, summary in stream["per_fault"].items():
            delay = summary["median_delay_s"]
            print(
                f"  {kind}: {summary['detected']} / {summary['n']}, median delay "
                + (f"{delay:.3f} s" if delay is not None else "unavailable")
            )


if __name__ == "__main__":
    main()
