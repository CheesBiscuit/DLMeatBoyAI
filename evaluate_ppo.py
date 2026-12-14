"""Greedy, fixed-seed evaluation for scratch or BC-initialized PPO policies."""
import argparse
import csv
import statistics
from pathlib import Path
import torch
from ppo_agent import PPOAgent
from ppo_config import PPOConfig
from pixel_dqn import PixelFrameStack, FRAME_SIZE
from smb_env import SMBEnv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="PPO best.pt or best_observed.pt policy")
    parser.add_argument("--level", type=int, default=None, help="Defaults to the checkpoint's training level")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("evaluation/ppo_evaluation.csv"))
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("checkpoint_type") != "policy":
        raise ValueError("Evaluation requires a PPO inference-only policy checkpoint")
    architecture = checkpoint["architecture"]
    saved_config = checkpoint.get("config", {})
    level = args.level if args.level is not None else int(saved_config.get("level", 1))
    max_steps = args.max_episode_steps or int(saved_config.get("max_episode_steps", 1000))
    config = PPOConfig(**saved_config) if saved_config else PPOConfig(level=level, max_episode_steps=max_steps)
    if config.level != level:
        raise ValueError("Evaluation level does not match the checkpoint's training level")
    env = SMBEnv(level=level, max_episode_steps=max_steps, config=config,\n                observation_mode='pixels' if architecture == 'cnn' else 'local_grid')
    agent = PPOAgent(architecture, checkpoint["action_count"],
        observation_size=env.observation_space.shape[0] if architecture == "mlp" else None,
        config=config, device=device)
    agent.load_policy_checkpoint(checkpoint)
    rows = []
    try:
        for index in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + index)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if architecture == "cnn" else None
            state = stack.frames.copy() if stack is not None else observation
            terminated = truncated = False
            total_reward, info = 0.0, {}
            while not (terminated or truncated):
                action, _, _ = agent.act(state, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                state = stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if stack is not None else observation
            success = bool(info.get("success"))
            rows.append({
                "episode": index + 1, "seed": args.seed + index, "success": int(success),
                "completion_time_seconds": info["episode_length"] / env.metadata["render_fps"] if success else "",
                "episode_length": info.get("episode_length", 0), "reward": total_reward,
                "deaths": info.get("deaths", 0), "checkpoints_reached": info.get("checkpoints_reached", 0),
            })
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        successful_times = [float(row["completion_time_seconds"]) for row in rows if row["success"]]
        summary = {
            "checkpoint": str(args.checkpoint), "architecture": architecture, "level": level,
            "seed_start": args.seed, "episodes": args.episodes,
            "successes": sum(row["success"] for row in rows),
            "success_rate": sum(row["success"] for row in rows) / args.episodes,
            "mean_success_time_seconds": statistics.fmean(successful_times) if successful_times else None,
            "median_success_time_seconds": statistics.median(successful_times) if successful_times else None,
            "best_success_time_seconds": min(successful_times) if successful_times else None,
            "mean_reward": statistics.fmean(row["reward"] for row in rows),
            "mean_deaths": statistics.fmean(row["deaths"] for row in rows),
            "csv": str(args.output),
        }
        print(summary)
    finally:
        env.close()


if __name__ == "__main__":
    main()
