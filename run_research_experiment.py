"""Run a balanced, time-bounded comparison of the four maintained RL agents.

The runner trains DQN/PPO with MLP/CNN observations on a configurable level
subset. It uses resumable training chunks, stops a run once its trainer saves a
threshold-validated policy, and evaluates the best available policy greedily.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
CONFIGURATIONS = (
    ("dqn", "mlp", "DQN-MLP"),
    ("dqn", "cnn", "DQN-CNN"),
    ("ppo", "mlp", "PPO-MLP"),
    ("ppo", "cnn", "PPO-CNN"),
)


@dataclass
class Run:
    algorithm: str
    architecture: str
    label: str
    level: int
    seed: int
    run_dir: str | None = None
    latest_checkpoint: str | None = None
    best_checkpoint: str | None = None
    best_observed_checkpoint: str | None = None
    completed_episodes: int = 0
    status: str = "queued"
    training_seconds: float = 0.0
    evaluation_csv: str | None = None
    error: str | None = None


def parse_int_list(value: str, name: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated integers") from exc
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(f"{name} must contain unique values")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", default="1,2,3", help="Representative level subset; default: 1,2,3")
    parser.add_argument("--seeds", default="0,1", help="Independent training seeds; default: 0,1")
    parser.add_argument("--episodes", type=int, default=1000, help="Maximum training episodes per run")
    parser.add_argument("--chunk-episodes", type=int, default=100, help="Episodes per resumable round-robin chunk")
    parser.add_argument("--max-hours", type=float, default=3.5, help="Soft wall-clock budget for training; final evaluation follows")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Greedy episodes per trained policy")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--validation-interval", type=int, default=100)
    parser.add_argument("--validation-episodes", type=int, default=1)
    parser.add_argument("--minimum-success-rate", type=float, default=0.9)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-agents", type=int, default=1, help="Parallel environments for CNN-DQN; 1 is the conservative default")
    parser.add_argument("--ppo-rollout-steps", type=int, default=2048)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("research_results/full_run"))
    parser.add_argument("--dry-run", action="store_true", help="Print the experiment matrix without training")
    args = parser.parse_args()
    args.levels = parse_int_list(args.levels, "levels")
    args.seeds = parse_int_list(args.seeds, "seeds")
    if any(level < 1 or level > 8 for level in args.levels):
        parser.error("levels must be between 1 and 8")
    if args.episodes <= 0 or args.chunk_episodes <= 0 or args.eval_episodes <= 0:
        parser.error("episodes, chunk-episodes and eval-episodes must be positive")
    if args.max_hours <= 0 or args.max_episode_steps <= 0 or args.validation_interval <= 0:
        parser.error("max-hours, max-episode-steps and validation-interval must be positive")
    if args.validation_episodes <= 0 or args.num_agents <= 0:
        parser.error("validation-episodes and num-agents must be positive")
    if not 0 < args.minimum_success_rate <= 1:
        parser.error("minimum-success-rate must be in (0, 1]")
    return args


def checkpoint_base(run: Run) -> Path:
    if run.algorithm == "dqn":
        base = Path("checkpoints/pixel_dqn") if run.architecture == "cnn" else Path("checkpoints/dqn")
        path = base / f"level_{run.level}"
        return path if run.architecture == "cnn" else path / "local_grid"
    return Path(f"checkpoints/{run.architecture}_ppo") / f"level_{run.level}"


def training_log_path(run: Run) -> Path:
    if run.algorithm == "dqn":
        base = Path("logs/pixel_dqn") if run.architecture == "cnn" else Path("logs/dqn")
        path = base / f"level_{run.level}"
        return path if run.architecture == "cnn" else path / "local_grid"
    return Path(f"logs/{run.architecture}_ppo") / f"level_{run.level}"


def training_command(run: Run, target_episodes: int, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable, "train.py", "--algorithm", run.algorithm,
        "--architecture", run.architecture, "--level", str(run.level),
        "--episodes", str(target_episodes), "--max-episode-steps", str(args.max_episode_steps),
        "--seed", str(run.seed), "--validation-interval", str(args.validation_interval),
        "--validation-episodes", str(args.validation_episodes),
        "--minimum-validation-success-rate", str(args.minimum_success_rate),
        "--plot-interval", "1000",
    ]
    if run.algorithm == "ppo":
        command += [
            "--device", args.device, "--rollout-steps", str(args.ppo_rollout_steps),
            "--ppo-epochs", str(args.ppo_epochs),
            "--validation-seed", str(run.seed + 1_000_000),
        ]
    elif run.architecture == "cnn":
        command += ["--device", args.device, "--num-agents", str(args.num_agents)]
    if run.latest_checkpoint:
        command += ["--resume", run.latest_checkpoint]
    return command


def evaluation_command(run: Run, checkpoint: Path, output: Path, args: argparse.Namespace) -> list[str]:
    common = [
        "--checkpoint", str(checkpoint), "--level", str(run.level),
        "--episodes", str(args.eval_episodes), "--seed", "900000",
        "--output", str(output),
    ]
    if run.algorithm == "ppo":
        return [sys.executable, "evaluate_ppo.py", *common, "--device", args.device]
    if run.architecture == "cnn":
        return [sys.executable, "evaluate_pixel_dqn.py", *common, "--device", args.device]
    return [sys.executable, "evaluate.py", *common]


def run_command(command: list[str], cwd: Path) -> int:
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    return subprocess.run(command, cwd=cwd, check=False).returncode


def update_run_paths(run: Run, previous_dirs: set[Path]) -> None:
    base = checkpoint_base(run)
    if run.run_dir is None:
        created = [path for path in base.glob("run_*") if path.is_dir() and path not in previous_dirs]
        if created:
            run.run_dir = str(max(created, key=lambda path: path.stat().st_mtime))
        else:
            candidates = [path for path in base.glob("run_*") if (path / "latest.pt").exists()]
            if candidates:
                run.run_dir = str(max(candidates, key=lambda path: path.stat().st_mtime))
    if not run.run_dir:
        return
    directory = Path(run.run_dir)
    latest = directory / "latest.pt"
    best = directory / "best.pt"
    observed = directory / "best_observed.pt"
    run.latest_checkpoint = str(latest) if latest.exists() else run.latest_checkpoint
    run.best_checkpoint = str(best) if best.exists() else None
    run.best_observed_checkpoint = str(observed) if observed.exists() else None
    episodes_csv = training_log_path(run) / directory.name / "episodes.csv"
    if episodes_csv.exists():
        with episodes_csv.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if rows:
            run.completed_episodes = max(int(row["episode"]) for row in rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def evaluate_run(run: Run, args: argparse.Namespace) -> None:
    checkpoint_text = run.best_checkpoint or run.best_observed_checkpoint or run.latest_checkpoint
    if not checkpoint_text:
        run.status = "no_checkpoint"
        return
    output = args.output_dir / "evaluation" / (
        f"{run.label.lower().replace('-', '_')}_level{run.level}_seed{run.seed}.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    code = run_command(evaluation_command(run, Path(checkpoint_text), output, args), ROOT)
    if code == 0 and output.exists():
        run.evaluation_csv = str(output)
        run.status = "evaluated" if run.best_checkpoint else "evaluated_unvalidated"
    else:
        run.status = "evaluation_failed"
        run.error = f"Evaluation process exited with code {code}"


def aggregate_results(runs: list[Run], args: argparse.Namespace) -> None:
    summary_rows = []
    grouped_rows: dict[tuple[str, int], list[dict[str, str]]] = {}
    for run in runs:
        if not run.evaluation_csv:
            continue
        with Path(run.evaluation_csv).open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        successes = [row for row in rows if row.get("success") in ("1", "True", "true")]
        times = [
            float(row["completion_time_seconds"])
            for row in successes if row.get("completion_time_seconds")
        ]
        summary_rows.append({
            "method": run.label, "level": run.level, "training_seed": run.seed,
            "training_episodes": run.completed_episodes,
            "training_seconds": round(run.training_seconds, 2),
            "evaluation_episodes": len(rows), "successes": len(successes),
            "success_rate": len(successes) / len(rows) if rows else 0.0,
            "median_success_time_seconds": median(times) if times else "",
            "checkpoint_status": "validated" if run.best_checkpoint else "not_validated",
            "checkpoint": run.best_checkpoint or run.best_observed_checkpoint or run.latest_checkpoint,
            "evaluation_csv": run.evaluation_csv,
        })
        # Only threshold-validated policies enter the poster comparison.
        if run.best_checkpoint:
            grouped_rows.setdefault((run.label, run.level), []).extend(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "research_summary.csv"
    if summary_rows:
        with summary_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

    aggregate_dir = args.output_dir / "aggregated_evaluation"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    for (label, level), rows in grouped_rows.items():
        aggregate_path = aggregate_dir / f"{label.lower().replace('-', '_')}_level{level}.csv"
        with aggregate_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Reuse the repository's existing poster plotter, separately per level so
    # a difficult map cannot be hidden by averaging it with an easier one.
    for level in sorted({level for _, level in grouped_rows}):
        command = [sys.executable, "plot_poster_comparison.py", "--output-dir",
                   str(args.output_dir / "poster_graphs" / f"level_{level}")]
        for label in [item[2] for item in CONFIGURATIONS]:
            aggregate_path = aggregate_dir / f"{label.lower().replace('-', '_')}_level{level}.csv"
            if aggregate_path.exists():
                command += ["--evaluation", f"{label}={aggregate_path}"]
        if len(command) > 5:
            run_command(command, ROOT)

    write_json(args.output_dir / "run_manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": vars(args),
        "runs": [asdict(run) for run in runs],
    })
    print(f"\nResearch summary: {summary_path}")
    print(f"Aggregated evaluations: {aggregate_dir}")
    print(f"Poster graphs: {args.output_dir / 'poster_graphs'}")
    print(f"Run manifest: {args.output_dir / 'run_manifest.json'}")

def main() -> int:
    args = parse_args()
    runs = [
        Run(algorithm, architecture, label, level, seed)
        for level in args.levels for seed in args.seeds
        for algorithm, architecture, label in CONFIGURATIONS
    ]
    print(
        f"Experiment matrix: {len(runs)} runs = {len(args.levels)} levels x "
        f"{len(args.seeds)} seeds x 4 agents"
    )
    print(
        f"Levels: {args.levels}; seeds: {args.seeds}; max episodes/run: "
        f"{args.episodes}; training time budget: {args.max_hours:.2f} h"
    )
    if args.dry_run:
        for run in runs:
            print(f"  {run.label:8s} level={run.level} seed={run.seed}")
        return 0

    deadline = time.monotonic() + args.max_hours * 3600
    active = runs[:]
    # Round-robin chunks stop one slow/early configuration monopolizing the budget.
    while active and time.monotonic() < deadline:
        next_round = []
        for index, run in enumerate(active):
            if time.monotonic() >= deadline:
                next_round.extend(active[index:])
                break
            if run.best_checkpoint or run.completed_episodes >= args.episodes:
                run.status = "validated" if run.best_checkpoint else "episode_cap_reached"
                continue
            target = min(args.episodes, run.completed_episodes + args.chunk_episodes)
            base = checkpoint_base(run)
            previous_dirs = set(base.glob("run_*")) if base.exists() else set()
            started = time.monotonic()
            code = run_command(training_command(run, target, args), ROOT)
            run.training_seconds += time.monotonic() - started
            update_run_paths(run, previous_dirs)
            if code != 0:
                run.status = "training_failed"
                run.error = f"Training process exited with code {code}"
                continue
            if run.best_checkpoint:
                run.status = "validated"
            elif run.completed_episodes >= args.episodes:
                run.status = "episode_cap_reached"
            else:
                run.status = "training"
                next_round.append(run)
        active = next_round

    for run in active:
        if run.status not in ("training_failed", "validated", "episode_cap_reached"):
            run.status = "time_budget_reached"

    print("\nTraining phase finished. Evaluating every available checkpoint with a shared greedy seed range.")
    for run in runs:
        if run.latest_checkpoint or run.best_checkpoint or run.best_observed_checkpoint:
            evaluate_run(run, args)
        elif run.status == "queued":
            run.status = "not_started_time_budget"
    aggregate_results(runs, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
