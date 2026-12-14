"""Create poster comparison charts from greedy evaluation CSV files.

Example:
python plot_poster_comparison.py \
  --evaluation DQN=evaluation/dqn_cnn_evaluation.csv \
  --evaluation PPO=evaluation/ppo_evaluation.csv \
  --evaluation BC=evaluation/bc_evaluation.csv \
  --evaluation DQN-BC-PPO=evaluation/bc_ppo_seed0.csv
"""
import argparse
import csv
import statistics
from pathlib import Path


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No evaluation rows found in {path}")
    required = {"success", "completion_time_seconds"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation", action="append", required=True, metavar="LABEL=CSV",
        help="Greedy evaluation CSV; repeat once for each method.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("poster_graphs"))
    args = parser.parse_args()

    summaries = []
    for item in args.evaluation:
        if "=" not in item:
            parser.error(f"Invalid --evaluation {item!r}; expected LABEL=CSV")
        label, filename = item.split("=", 1)
        if not label.strip():
            parser.error("Evaluation labels cannot be empty")
        rows = read_rows(Path(filename))
        successes = [int(float(row["success"])) for row in rows]
        times = [
            float(row["completion_time_seconds"])
            for row in rows if row["completion_time_seconds"] not in ("", None)
        ]
        summaries.append({
            "label": label.strip(),
            "episodes": len(rows),
            "success_rate": 100.0 * sum(successes) / len(successes),
            "successful_episodes": len(times),
            "median_success_time": statistics.median(times) if times else None,
            "mean_success_time": statistics.fmean(times) if times else None,
        })

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = [row["label"] for row in summaries]

    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bars = axis.bar(labels, [row["success_rate"] for row in summaries])
    axis.set_ylabel("Greedy completion rate (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Level completion reliability")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, fmt="%.1f%%", padding=3)
    figure.savefig(args.output_dir / "poster_success_rate.png", dpi=200)
    plt.close(figure)

    valid = [row for row in summaries if row["median_success_time"] is not None]
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    if valid:
        bars = axis.bar(
            [row["label"] for row in valid],
            [row["median_success_time"] for row in valid],
        )
        axis.bar_label(bars, fmt="%.2fs", padding=3)
    axis.set_ylabel("Median completion time (seconds)")
    axis.set_title("Completion speed (successful episodes only)")
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(args.output_dir / "poster_completion_time.png", dpi=200)
    plt.close(figure)

    summary_path = args.output_dir / "poster_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Poster comparison graphs saved in: {args.output_dir}")
    print(f"Summary table saved to: {summary_path}")
    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()
