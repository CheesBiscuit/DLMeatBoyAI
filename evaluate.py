import argparse
import csv
import statistics
import time
from dataclasses import fields, replace
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'numpy', 'pygame', 'torch')

import torch

from dqn_agent import DQNAgent
from dqn_config import DQNConfig
from smb_env import SMBEnv


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a trained DQN.')
    parser.add_argument('--level', type=int, default=DQNConfig().level)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=None, help='First evaluation seed; defaults to checkpoint seed + 1.')
    parser.add_argument('--max-episode-steps', type=int, default=None)
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=Path('evaluation/dqn_mlp_evaluation.csv'))
    parser.add_argument(
        '--observation-mode', choices=('local_grid',), default='local_grid',
        help='Select the checkpoint family when --checkpoint is not supplied.',
    )
    return parser.parse_args()


def default_checkpoint_path(level, observation_mode='local_grid'):
    level_dir = Path(DQNConfig().checkpoint_dir) / f'level_{level}'
    if observation_mode == 'local_grid':
        level_dir = level_dir / observation_mode
    validated = list(level_dir.glob('run_*/best.pt'))
    root_validated = level_dir / 'best.pt'
    if root_validated.exists():
        validated.append(root_validated)
    if validated:
        return max(validated, key=lambda path: path.stat().st_mtime)

    latest = list(level_dir.glob('run_*/latest.pt'))
    root_latest = level_dir / 'latest.pt'
    if root_latest.exists():
        latest.append(root_latest)
    if latest:
        return max(latest, key=lambda path: path.stat().st_mtime)
    return root_latest


def main():
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        raise ValueError("max-episode-steps must be positive")
    checkpoint_path = args.checkpoint or default_checkpoint_path(
        args.level, args.observation_mode
    )
    saved_checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config_fields = {field.name for field in fields(DQNConfig)}
    saved_config = {
        key: value
        for key, value in saved_checkpoint.get('config', {}).items()
        if key in config_fields
    }
    config = replace(DQNConfig(**saved_config), level=args.level)
    evaluation_seed = config.seed + 1 if args.seed is None else args.seed
    max_episode_steps = (
        config.max_episode_steps
        if args.max_episode_steps is None
        else args.max_episode_steps
    )

    env = SMBEnv(
        level=args.level,
        render_mode='human',
        max_episode_steps=max_episode_steps,
        config=config,
        observation_mode=config.observation_mode,
    )
    agent = DQNAgent(
        observation_size=env.observation_space.shape[0],
        action_count=env.action_space.n,
        config=config,
    )
    if saved_checkpoint.get('checkpoint_type') == 'dqn_policy':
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
            "Warning: this is a training checkpoint, not a greedily validated "
            "policy."
        )
    agent.epsilon = 0.0
    print(f"Checkpoint: {checkpoint_path}")

    rewards = []
    lengths = []
    successes = []
    completion_times = []
    rows = []
    try:
        for episode in range(1, args.episodes + 1):
            state, _ = env.reset(seed=evaluation_seed + episode - 1)
            episode_reward = 0.0
            terminated = False
            truncated = False
            info = {}
            start_time = time.perf_counter()

            while not (terminated or truncated):
                action = agent.select_action(state, explore=False)
                state, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                env.render()

            rewards.append(episode_reward)
            lengths.append(info['episode_length'])
            successes.append(info['success'])
            completion_time = info['episode_length'] / env.metadata['render_fps'] if info['success'] else None
            if completion_time is not None:
                completion_times.append(completion_time)
            rows.append({'episode': episode, 'seed': evaluation_seed + episode - 1,
                'success': int(bool(info['success'])), 'completion_time_seconds': completion_time or '',
                'episode_length': info['episode_length'], 'reward': episode_reward,
                'deaths': info.get('deaths', 0), 'checkpoints_reached': info.get('checkpoints_reached', 0)})
            elapsed = time.perf_counter() - start_time
            print(
                f"Episode {episode}/{args.episodes} | "
                f"success {info['success']} | steps {info['episode_length']} | "
                f"reward {episode_reward:.2f} | wall time {elapsed:.2f}s"
            )
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    success_rate = sum(successes) / len(successes)
    average_completion_time = (
        statistics.fmean(completion_times) if completion_times else None
    )
    print(f"Evaluation CSV: {args.output}")
    print(f"Success rate: {success_rate:.1%}")
    print(f"Average episode length: {statistics.fmean(lengths):.1f} steps")
    print(f"Average reward: {statistics.fmean(rewards):.2f}")
    if average_completion_time is None:
        print("Average completion time: n/a (no successful episodes)")
    else:
        print(f"Average completion time: {average_completion_time:.2f}s (successful episodes)")


if __name__ == '__main__':
    main()
