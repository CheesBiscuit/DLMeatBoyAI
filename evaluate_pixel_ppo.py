import argparse
import statistics
from dataclasses import fields, replace
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'numpy', 'pygame', 'torch')

import torch

from pixel_dqn import FRAME_SIZE, PixelFrameStack
from pixel_ppo import PixelPPOAgent, PixelPPOConfig
from smb_env import SMBEnv


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate a trained pixel-based PPO policy.'
    )
    parser.add_argument('--level', type=int, default=PixelPPOConfig().level)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--max-episode-steps', type=int, default=None)
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'cuda'),
        default='auto',
    )
    return parser.parse_args()


def default_checkpoint_path(level):
    level_dir = Path('checkpoints/pixel_ppo') / f'level_{level}'
    best_paths = list(level_dir.glob('run_*/best.pt'))
    root_best = level_dir / 'best.pt'
    if root_best.exists():
        best_paths.append(root_best)
    if best_paths:
        return max(best_paths, key=lambda path: path.stat().st_mtime)

    latest_paths = list(level_dir.glob('run_*/latest.pt'))
    root_latest = level_dir / 'latest.pt'
    if root_latest.exists():
        latest_paths.append(root_latest)
    if latest_paths:
        return max(latest_paths, key=lambda path: path.stat().st_mtime)
    return root_latest


def main():
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    checkpoint_path = args.checkpoint or default_checkpoint_path(args.level)
    saved_checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if saved_checkpoint.get('model_type') != 'pixel_ppo':
        raise ValueError("Checkpoint is not a pixel-based PPO model")
    config_fields = {field.name for field in fields(PixelPPOConfig)}
    saved_config = {
        key: value
        for key, value in saved_checkpoint.get('config', {}).items()
        if key in config_fields
    }
    config = replace(PixelPPOConfig(**saved_config), level=args.level)
    max_episode_steps = args.max_episode_steps or config.max_episode_steps
    env = SMBEnv(
        level=args.level,
        render_mode='human',
        max_episode_steps=max_episode_steps,
        config=config,
    )
    agent = PixelPPOAgent(
        action_count=env.action_space.n,
        config=config,
        device=None if args.device == 'auto' else args.device,
    )
    if saved_checkpoint.get('checkpoint_type') == 'policy':
        agent.load_policy_checkpoint(saved_checkpoint)
        validation = saved_checkpoint['validation']
        print(
            f"Using validated greedy policy from episode "
            f"{saved_checkpoint['episode']}: "
            f"{validation['successes']}/{validation['episodes']} successes "
            f"({validation['success_rate']:.1%}, required "
            f"{validation.get('minimum_success_rate', 0.0):.1%})."
        )
    else:
        agent.load_checkpoint(checkpoint_path)
        print(
            "Warning: this is a training checkpoint, not a greedily "
            "validated policy."
        )
    print(f"Checkpoint: {checkpoint_path}")

    rewards = []
    lengths = []
    successes = []
    completion_times = []
    try:
        for episode in range(1, args.episodes + 1):
            env.reset(seed=config.seed + episode)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
            state = stack.frames.copy()
            episode_reward = 0.0
            terminated = False
            truncated = False
            info = {}
            while not (terminated or truncated):
                action, _, _ = agent.act(state, deterministic=True)
                _, reward, terminated, truncated, info = env.step(action)
                state = stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
                episode_reward += reward
                env.render()
            rewards.append(episode_reward)
            lengths.append(info['episode_length'])
            successes.append(info['success'])
            completion_time = (
                info['episode_length'] / env.metadata['render_fps']
                if info['success']
                else None
            )
            if completion_time is not None:
                completion_times.append(completion_time)
            completion_time_text = (
                f'{completion_time:.2f}s'
                if completion_time is not None
                else 'n/a'
            )
            print(
                f"Episode {episode}/{args.episodes} | "
                f"success {info['success']} | steps {info['episode_length']} | "
                f"time {completion_time_text} | reward {episode_reward:.2f}"
            )
    finally:
        env.close()

    print(f"Success rate: {sum(successes) / len(successes):.1%}")
    print(f"Average episode length: {statistics.fmean(lengths):.1f} steps")
    print(f"Average reward: {statistics.fmean(rewards):.2f}")
    if completion_times:
        print(
            "Average completion time: "
            f"{statistics.fmean(completion_times):.2f}s "
            "(successful episodes)"
        )
    else:
        print("Average completion time: n/a (no successful episodes)")


if __name__ == '__main__':
    main()
