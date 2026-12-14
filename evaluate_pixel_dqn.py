import argparse
import csv
import statistics
from dataclasses import fields, replace
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'numpy', 'pygame', 'torch')

import torch

from dqn_config import DQNConfig
from pixel_dqn import FRAME_SIZE, PixelDQNAgent, PixelFrameStack
from smb_env import SMBEnv


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate a trained pixel-based DQN.'
    )
    parser.add_argument('--level', type=int, default=DQNConfig().level)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=None, help='First evaluation seed; defaults to checkpoint seed + 1.')
    parser.add_argument('--max-episode-steps', type=int, default=None)
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=Path('evaluation/dqn_cnn_evaluation.csv'))
    parser.add_argument(
        '--epsilon',
        type=float,
        default=0.0,
        help='Probability of choosing a random action (0 keeps evaluation greedy).',
    )
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'cuda'),
        default='auto',
        help='Compute device (auto uses CUDA when available).',
    )
    return parser.parse_args()


def default_checkpoint_path(level):
    level_dir = Path('checkpoints/pixel_dqn') / f'level_{level}'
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
        raise ValueError("episodes must be positive")
    if not 0.0 <= args.epsilon <= 1.0:
        raise ValueError("--epsilon must be between 0 and 1")
    checkpoint_path = args.checkpoint or default_checkpoint_path(args.level)
    saved_checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if saved_checkpoint.get('model_type') != 'pixel_dqn':
        raise ValueError("Checkpoint is not a pixel-based DQN model")
    config_fields = {field.name for field in fields(DQNConfig)}
    saved_config = {
        key: value
        for key, value in saved_checkpoint.get('config', {}).items()
        if key in config_fields
    }
    config = replace(DQNConfig(**saved_config), level=args.level)
    max_episode_steps = args.max_episode_steps or config.max_episode_steps
    evaluation_seed = config.seed + 1 if args.seed is None else args.seed
    env = SMBEnv(
        level=args.level,
        render_mode='human',
        max_episode_steps=max_episode_steps,
        config=config,
    )
    agent = PixelDQNAgent(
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
    agent.epsilon = args.epsilon

    rewards = []
    lengths = []
    successes = []
    completion_times = []
    rows = []
    try:
        for episode in range(1, args.episodes + 1):
            env.reset(seed=evaluation_seed + episode - 1)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
            state = stack.frames.copy()
            episode_reward = 0.0
            terminated = False
            truncated = False
            info = {}
            while not (terminated or truncated):
                action = agent.select_action(state, explore=True)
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
            rows.append({'episode': episode, 'seed': evaluation_seed + episode - 1,
                'success': int(bool(info['success'])), 'completion_time_seconds': completion_time or '',
                'episode_length': info['episode_length'], 'reward': episode_reward,
                'deaths': info.get('deaths', 0), 'checkpoints_reached': info.get('checkpoints_reached', 0)})
            completion_time_text = (
                f'{completion_time:.2f}s'
                if completion_time is not None
                else 'n/a'
            )
            print(
                f"Episode {episode}/{args.episodes} | success {info['success']} | "
                f"steps {info['episode_length']} | "
                f"time {completion_time_text} | reward {episode_reward:.2f}"
            )
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evaluation CSV: {args.output}")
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
