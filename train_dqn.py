import argparse
import csv
import statistics
from dataclasses import replace
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'matplotlib', 'numpy', 'pygame', 'torch')

import numpy as np

from dqn_agent import DQNAgent
from dqn_config import DQNConfig
from smb_env import SMBEnv


CSV_FIELDS = (
    'episode',
    'episode_reward',
    'episode_length',
    'success',
    'epsilon',
    'average_loss',
    'minimum_distance_to_goal',
)


def read_statistics(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as file:
        return [
            {
                'episode': int(row['episode']),
                'episode_reward': float(row['episode_reward']),
                'episode_length': int(row['episode_length']),
                'success': int(row['success']),
                'epsilon': float(row['epsilon']),
                'average_loss': float(row['average_loss']),
                'minimum_distance_to_goal': float(row['minimum_distance_to_goal']),
            }
            for row in csv.DictReader(file)
        ]


def write_episode(path, episode_stats, append=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'a' if append else 'w'
    with path.open(mode, newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not append or file.tell() == 0:
            writer.writeheader()
        writer.writerow(episode_stats)
        file.flush()


def write_statistics(path, statistics_rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(statistics_rows)


def save_training_plot(statistics_rows, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not statistics_rows:
        return

    episodes = np.array([row['episode'] for row in statistics_rows])
    rewards = np.array([row['episode_reward'] for row in statistics_rows], dtype=float)
    successes = np.array([row['success'] for row in statistics_rows], dtype=float)
    epsilons = np.array([row['epsilon'] for row in statistics_rows], dtype=float)
    losses = np.array([row['average_loss'] for row in statistics_rows], dtype=float)
    window = min(100, len(rewards))
    moving_rewards = np.convolve(rewards, np.ones(window) / window, mode='valid')
    moving_episodes = episodes[window - 1:]
    moving_success = np.convolve(successes, np.ones(window) / window, mode='valid') * 100

    figure, axes = plt.subplots(5, 1, figsize=(11, 16), constrained_layout=True)
    axes[0].plot(episodes, rewards, alpha=0.35)
    axes[0].set_title('Reward per episode')
    axes[1].plot(moving_episodes, moving_rewards)
    axes[1].set_title(f'Moving average reward ({window}-episode window)')
    axes[2].plot(moving_episodes, moving_success)
    axes[2].set_title(f'Success rate ({window}-episode window, %)')
    axes[3].plot(episodes, epsilons)
    axes[3].set_title('Epsilon')
    axes[4].plot(episodes, losses)
    axes[4].set_title('Average training loss')
    for axis in axes:
        axis.set_xlabel('Episode')
        axis.grid(True, alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def parse_args():
    defaults = DQNConfig()
    parser = argparse.ArgumentParser(description='Train a DQN on a selected level.')
    parser.add_argument('--level', type=int, default=defaults.level)
    parser.add_argument('--episodes', type=int, default=defaults.episodes)
    parser.add_argument('--max-episode-steps', type=int, default=defaults.max_episode_steps)
    parser.add_argument('--resume', nargs='?', const='auto', default=None, metavar='CHECKPOINT')
    parser.add_argument('--render', action='store_true', help='Render each training step.')
    parser.add_argument('--seed', type=int, default=defaults.seed)
    return parser.parse_args()


def main():
    args = parse_args()
    config = replace(
        DQNConfig(),
        level=args.level,
        episodes=args.episodes,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
    )
    run_dir = Path(config.log_dir) / f'level_{config.level}'
    checkpoint_dir = Path(config.checkpoint_dir) / f'level_{config.level}'
    checkpoint_path = checkpoint_dir / 'latest.pt'
    csv_path = run_dir / 'episodes.csv'
    plot_path = run_dir / 'training_metrics.png'

    env = SMBEnv(
        level=config.level,
        render_mode='human' if args.render else None,
        max_episode_steps=config.max_episode_steps,
        reward_scale=config.reward_scale,
        distance_reward_scale=config.distance_reward_scale,
        checkpoint_reward=config.checkpoint_reward,
    )
    agent = DQNAgent(
        observation_size=env.observation_space.shape[0],
        action_count=env.action_space.n,
        config=config,
    )

    start_episode = 0
    statistics_rows = []
    if args.resume is not None:
        resume_path = checkpoint_path if args.resume == 'auto' else Path(args.resume)
        checkpoint = agent.load_checkpoint(resume_path)
        start_episode = int(checkpoint['episode'])
        statistics_rows = (
            read_statistics(csv_path)
            if csv_path.exists()
            else checkpoint.get('training_stats', [])
        )
        statistics_rows = [
            row for row in statistics_rows if int(row['episode']) <= start_episode
        ]
        write_statistics(csv_path, statistics_rows)
    else:
        write_statistics(csv_path, statistics_rows)

    print(f"Training level {config.level} on {agent.device}; output: {checkpoint_path}")
    completed_episode = start_episode
    try:
        for episode in range(start_episode + 1, config.episodes + 1):
            state, _ = env.reset(seed=config.seed + episode)
            losses = []
            episode_reward = 0.0
            terminated = False
            truncated = False
            info = {}

            while not (terminated or truncated):
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                agent.remember(state, action, reward, next_state, terminated)
                agent.advance_exploration()
                state = next_state
                episode_reward += reward

                if len(agent.replay_buffer) >= config.learning_starts:
                    loss = agent.train_step()
                    if loss is not None:
                        losses.append(loss)
                if args.render:
                    env.render()

            episode_stats = {
                'episode': episode,
                'episode_reward': episode_reward,
                'episode_length': info['episode_length'],
                'success': int(info['success']),
                'epsilon': agent.epsilon,
                'average_loss': statistics.fmean(losses) if losses else 0.0,
                'minimum_distance_to_goal': info['minimum_distance_to_goal'],
            }
            statistics_rows.append(episode_stats)
            write_episode(csv_path, episode_stats)
            completed_episode = episode
            print(
                f"Episode {episode}/{config.episodes} | "
                f"reward {episode_reward:.2f} | steps {info['episode_length']} | "
                f"success {info['success']} | epsilon {agent.epsilon:.3f}"
            )

            if episode % config.checkpoint_interval == 0:
                agent.save_checkpoint(checkpoint_path, episode, statistics_rows)

        agent.save_checkpoint(checkpoint_path, completed_episode, statistics_rows)
    except KeyboardInterrupt:
        agent.save_checkpoint(checkpoint_path, completed_episode, statistics_rows)
        print(f"\nInterrupted; checkpoint saved to {checkpoint_path}")
    finally:
        env.close()

    save_training_plot(statistics_rows, plot_path)
    print(f"Statistics: {csv_path}")
    print(f"Graphs: {plot_path}")


if __name__ == '__main__':
    main()
