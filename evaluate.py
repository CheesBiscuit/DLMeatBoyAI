import argparse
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
    parser.add_argument('--max-episode-steps', type=int, default=DQNConfig().max_episode_steps)
    parser.add_argument('--checkpoint', type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    checkpoint_path = args.checkpoint or (
        Path(DQNConfig().checkpoint_dir) / f'level_{args.level}' / 'latest.pt'
    )
    saved_checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config_fields = {field.name for field in fields(DQNConfig)}
    saved_config = {
        key: value
        for key, value in saved_checkpoint.get('config', {}).items()
        if key in config_fields
    }
    config = replace(DQNConfig(**saved_config), level=args.level)

    env = SMBEnv(
        level=args.level,
        render_mode='human',
        max_episode_steps=args.max_episode_steps,
        reward_scale=config.reward_scale,
        distance_reward_scale=config.distance_reward_scale,
        checkpoint_reward=config.checkpoint_reward,
    )
    agent = DQNAgent(
        observation_size=env.observation_space.shape[0],
        action_count=env.action_space.n,
        config=config,
    )
    agent.load_checkpoint(checkpoint_path)
    agent.epsilon = 0.0

    rewards = []
    lengths = []
    successes = []
    completion_times = []
    try:
        for episode in range(1, args.episodes + 1):
            state, _ = env.reset(seed=config.seed + episode)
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
            if info['success']:
                completion_times.append(info['episode_length'] / env.metadata['render_fps'])
            elapsed = time.perf_counter() - start_time
            print(
                f"Episode {episode}/{args.episodes} | "
                f"success {info['success']} | steps {info['episode_length']} | "
                f"reward {episode_reward:.2f} | wall time {elapsed:.2f}s"
            )
    finally:
        env.close()

    success_rate = sum(successes) / len(successes)
    average_completion_time = (
        statistics.fmean(completion_times) if completion_times else None
    )
    print(f"Success rate: {success_rate:.1%}")
    print(f"Average episode length: {statistics.fmean(lengths):.1f} steps")
    print(f"Average reward: {statistics.fmean(rewards):.2f}")
    if average_completion_time is None:
        print("Average completion time: n/a (no successful episodes)")
    else:
        print(f"Average completion time: {average_completion_time:.2f}s (successful episodes)")


if __name__ == '__main__':
    main()
