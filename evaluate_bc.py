"""Greedy evaluation of a behavioral-cloning policy."""
import argparse
import csv
from pathlib import Path
import torch
from actor_critic import ActorCriticNetwork
from pixel_dqn import PixelFrameStack, FRAME_SIZE
from smb_env import SMBEnv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("evaluation/bc_evaluation.csv"))
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("checkpoint_type") != "behavioral_cloning_policy":
        raise ValueError("Not a behavioral-cloning policy checkpoint")
    architecture = checkpoint["architecture"]
    model = ActorCriticNetwork(architecture, checkpoint["action_count"], observation_size=checkpoint.get("observation_size")).to(device)
    model.load_state_dict(checkpoint["network"])
    model.eval()
    env = SMBEnv(level=args.level, max_episode_steps=args.max_episode_steps,
                    observation_mode='pixels' if architecture == 'cnn' else 'local_grid')
    successes, lengths, rewards, rows = 0, [], [], []
    try:
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if architecture == "cnn" else None
            state = stack.frames.copy() if stack is not None else observation
            terminated = truncated = False
            total_reward, info = 0.0, {}
            while not (terminated or truncated):
                with torch.no_grad():
                    logits, _ = model(torch.as_tensor(state, device=device).unsqueeze(0))
                    action = int(logits.argmax(dim=1).item())
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                state = stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if stack is not None else observation
            success = bool(info.get("success"))
            completion_time = info["episode_length"] / env.metadata["render_fps"] if success else None
            successes += int(success)
            if completion_time is not None:
                lengths.append(completion_time)
            rewards.append(total_reward)
            rows.append({"episode": episode + 1, "seed": args.seed + episode,
                "success": int(success), "completion_time_seconds": completion_time or "",
                "episode_length": info.get("episode_length", 0), "reward": total_reward,
                "deaths": info.get("deaths", 0), "checkpoints_reached": info.get("checkpoints_reached", 0)})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print({"successes": successes, "episodes": args.episodes, "success_rate": successes / args.episodes,
               "mean_success_time_seconds": sum(lengths) / len(lengths) if lengths else None,
               "mean_reward": sum(rewards) / len(rewards), "csv": str(args.output)})
    finally:
        env.close()


if __name__ == "__main__":
    main()
