import argparse
import csv
import statistics
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'matplotlib', 'numpy', 'pygame', 'torch')

import numpy as np
import torch

from dqn_agent import DQNAgent
from dqn_config import DQNConfig
from smb_env import SMBEnv


CSV_FIELDS = (
    'episode',
    'episode_reward',
    'episode_length',
    'completion_time_seconds',
    'success',
    'checkpoints_reached',
    'deaths',
    'final_goal_reached',
    'environment_steps',
    'distance_travelled_towards_checkpoints',
    'distance_remaining_to_target',
    'checkpoint_rewards_accumulated',
    'distance_rewards_accumulated',
    'death_penalties_accumulated',
    'final_completion_reward_accumulated',
    'completion_speed_reward_accumulated',
    'epsilon',
    'average_loss',
    'minimum_distance_to_goal',
    'ppo_policy_loss',
    'ppo_value_loss',
    'ppo_entropy',
    'ppo_approximate_kl',
    'ppo_approximate_kl_max',
    'ppo_clip_fraction',
    'ppo_epochs_completed',
    'ppo_kl_early_stopped',
    'ppo_optimizer_updates',
)

INTEGER_FIELDS = {
    'episode',
    'episode_length',
    'success',
    'checkpoints_reached',
    'deaths',
    'final_goal_reached',
    'environment_steps',
    'ppo_epochs_completed',
    'ppo_kl_early_stopped',
    'ppo_optimizer_updates',
}
STATISTIC_DEFAULTS = {
    'episode': 0,
    'episode_reward': 0.0,
    'episode_length': 0,
    'success': 0,
    'completion_time_seconds': None,
    'checkpoints_reached': 0,
    'deaths': 0,
    'final_goal_reached': 0,
    'environment_steps': 0,
    'distance_travelled_towards_checkpoints': 0.0,
    'distance_remaining_to_target': 0.0,
    'checkpoint_rewards_accumulated': 0.0,
    'distance_rewards_accumulated': 0.0,
    'death_penalties_accumulated': 0.0,
    'final_completion_reward_accumulated': 0.0,
    'completion_speed_reward_accumulated': 0.0,
    'epsilon': 0.0,
    'average_loss': 0.0,
    'minimum_distance_to_goal': 0.0,
    'ppo_policy_loss': 0.0,
    'ppo_value_loss': 0.0,
    'ppo_entropy': 0.0,
    'ppo_approximate_kl': 0.0,
    'ppo_approximate_kl_max': 0.0,
    'ppo_clip_fraction': 0.0,
    'ppo_epochs_completed': 0,
    'ppo_kl_early_stopped': 0,
    'ppo_optimizer_updates': 0,
}


def normalize_statistics_row(row):
    normalized = {}
    for field in CSV_FIELDS:
        value = row.get(field, STATISTIC_DEFAULTS[field])
        if field == 'completion_time_seconds':
            normalized[field] = (
                None if value is None or value == '' else float(value)
            )
            continue
        if value is None or value == '':
            value = STATISTIC_DEFAULTS[field]
        normalized[field] = (
            int(float(value)) if field in INTEGER_FIELDS else float(value)
        )
    return normalized


def read_statistics(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as file:
        return [normalize_statistics_row(row) for row in csv.DictReader(file)]


def write_episode(path, episode_stats, append=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'a' if append else 'w'
    with path.open(mode, newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not append or file.tell() == 0:
            writer.writeheader()
        writer.writerow(normalize_statistics_row(episode_stats))
        file.flush()


def write_statistics(path, statistics_rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(
            normalize_statistics_row(row) for row in statistics_rows
        )


def evaluate_greedy_policy(agent, env, episodes, seed):
    successful_completion_times = []
    successes = 0
    for episode_index in range(episodes):
        state, _ = env.reset(seed=seed + episode_index)
        terminated = False
        truncated = False
        info = {}
        while not (terminated or truncated):
            action = agent.select_action(state, explore=False)
            state, _, terminated, truncated, info = env.step(action)
        if info['success']:
            successes += 1
            successful_completion_times.append(
                info['episode_length'] / env.metadata['render_fps']
            )
    return {
        'episodes': episodes,
        'successes': successes,
        'success_rate': successes / episodes,
        'average_completion_time_seconds': (
            statistics.fmean(successful_completion_times)
            if successful_completion_times
            else None
        ),
    }


def should_save_validated_policy(validation, best_validation, minimum_success_rate):
    if (
        validation['successes'] == 0
        or validation['success_rate'] < minimum_success_rate
    ):
        return False
    if best_validation is None:
        return True
    if validation['success_rate'] > best_validation['success_rate']:
        return True
    if validation['success_rate'] < best_validation['success_rate']:
        return False
    average_time = validation['average_completion_time_seconds']
    best_average_time = best_validation.get('average_completion_time_seconds')
    return (
        average_time is not None
        and (best_average_time is None or average_time < best_average_time)
    )


def save_training_plot(statistics_rows, path):
    """Plot learning signals with successful and failed returns separated."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not statistics_rows:
        return

    rows = [normalize_statistics_row(row) for row in statistics_rows]
    episodes = np.array([row['episode'] for row in rows])
    rewards = np.array([row['episode_reward'] for row in rows], dtype=float)
    successes = np.array([row['success'] for row in rows], dtype=float)
    checkpoints = np.array([row['checkpoints_reached'] for row in rows], dtype=float)
    deaths = np.array([row['deaths'] for row in rows], dtype=float)
    epsilons = np.array([row['epsilon'] for row in rows], dtype=float)
    losses = np.array([row['average_loss'] for row in rows], dtype=float)

    window = min(100, len(rows))
    kernel = np.ones(window)
    moving_episodes = episodes[window - 1:]
    success_counts = np.convolve(successes, kernel, mode='valid')
    failure_counts = window - success_counts
    success_reward_sum = np.convolve(rewards * successes, kernel, mode='valid')
    failure_reward_sum = np.convolve(rewards * (1.0 - successes), kernel, mode='valid')
    success_reward_mean = np.divide(
        success_reward_sum, success_counts,
        out=np.full_like(success_reward_sum, np.nan), where=success_counts > 0,
    )
    failure_reward_mean = np.divide(
        failure_reward_sum, failure_counts,
        out=np.full_like(failure_reward_sum, np.nan), where=failure_counts > 0,
    )
    moving_success = success_counts / window * 100
    moving_checkpoints = np.convolve(checkpoints, kernel / window, mode='valid')
    moving_deaths = np.convolve(deaths, kernel / window, mode='valid')
    completion_rows = [
        row for row in rows
        if row.get('success') and row.get('completion_time_seconds') is not None
    ]

    figure, axes = plt.subplots(8, 1, figsize=(11, 22), constrained_layout=True)
    axes[0].plot(moving_episodes, moving_success)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel('%')
    axes[0].set_title(f'Greedy-independent training success rate ({window}-episode window)')
    axes[1].plot(moving_episodes, success_reward_mean)
    axes[1].set_title(f'Mean reward on successful episodes ({window}-episode window)')
    axes[2].plot(moving_episodes, failure_reward_mean)
    axes[2].set_title(f'Mean reward on failed episodes ({window}-episode window)')
    axes[3].plot(moving_episodes, moving_checkpoints)
    axes[3].set_title(f'Average checkpoints reached ({window}-episode window)')
    axes[4].plot(moving_episodes, moving_deaths)
    axes[4].set_title(f'Average deaths ({window}-episode window)')
    axes[5].plot(episodes, epsilons)
    axes[5].set_title('Epsilon')
    axes[6].plot(episodes, losses)
    axes[6].set_title('Average training loss')
    axes[7].scatter(
        [row['episode'] for row in completion_rows],
        [row['completion_time_seconds'] for row in completion_rows],
    )
    axes[7].set_title('Completion time per successful episode (seconds)')
    for axis in axes:
        axis.set_xlabel('Episode')
        axis.grid(True, alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def parse_args():
    defaults = DQNConfig()
    parser = argparse.ArgumentParser(description='Train an MLP or CNN DQN on a selected level.')
    parser.add_argument(
        '--architecture', choices=('mlp', 'cnn'), default='mlp',
        help='Model architecture: local-grid MLP or stacked-frame CNN.',
    )
    parser.add_argument('--level', type=int, default=defaults.level)
    parser.add_argument('--episodes', type=int, default=defaults.episodes)
    parser.add_argument('--max-episode-steps', type=int, default=defaults.max_episode_steps)
    parser.add_argument('--resume', nargs='?', const='auto', default=None, metavar='CHECKPOINT')
    parser.add_argument('--render', action='store_true', help='Render each training step.')
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--plot-interval', type=int, default=25, help='Refresh training plots every N episodes.')
    parser.add_argument(
        '--observation-mode', choices=('local_grid',),
        default='local_grid',
        help='12 original state features plus an 11x11x3 local semantic grid.',
    )
    parser.add_argument(
        '--validation-interval',
        type=int,
        default=100,
        help='Run greedy validation every N training episodes.',
    )
    parser.add_argument(
        '--validation-episodes',
        type=int,
        default=10,
        help='Greedy episodes per validation run.',
    )
    parser.add_argument(
        '--minimum-validation-success-rate',
        type=float,
        default=0.9,
        help='Minimum greedy success rate required to save best.pt.',
    )
    return parser.parse_args()


def training_output_paths(config, resume):
    """Return one isolated run directory, or the directory belonging to a resume.

    Fresh runs always get a run ID. Automatic resume selects the newest
    checkpoint for this model/level instead of relying on a root-level
    latest.pt that may belong to an older run.
    """
    base_log_dir = Path(config.log_dir) / f'level_{config.level}'
    base_checkpoint_dir = Path(config.checkpoint_dir) / f'level_{config.level}'
    if Path(config.checkpoint_dir).name == 'dqn':
        base_log_dir = base_log_dir / 'local_grid'
        base_checkpoint_dir = base_checkpoint_dir / 'local_grid'
    base_log_dir.mkdir(parents=True, exist_ok=True)
    base_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if resume == 'auto':
        candidates = list(base_checkpoint_dir.glob('run_*/latest.pt'))
        root_checkpoint = base_checkpoint_dir / 'latest.pt'
        if root_checkpoint.exists():
            candidates.append(root_checkpoint)
        if not candidates:
            raise FileNotFoundError(
                f'No resumable latest.pt checkpoint found under {base_checkpoint_dir}'
            )
        checkpoint_path = max(candidates, key=lambda path: path.stat().st_mtime)
        if checkpoint_path.parent == base_checkpoint_dir:
            return base_log_dir, checkpoint_path
        return base_log_dir / checkpoint_path.parent.name, checkpoint_path

    if resume is not None:
        checkpoint_path = Path(resume)
        if checkpoint_path.name == 'best.pt':
            raise ValueError('best.pt is for evaluation only; resume from latest.pt.')
        if checkpoint_path.parent.parent == base_checkpoint_dir:
            return base_log_dir / checkpoint_path.parent.name, checkpoint_path
        return base_log_dir, checkpoint_path

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f'run_{timestamp}'
    suffix = 1
    while (base_log_dir / run_name).exists() or (base_checkpoint_dir / run_name).exists():
        run_name = f'run_{timestamp}_{suffix}'
        suffix += 1
    return base_log_dir / run_name, base_checkpoint_dir / run_name / 'latest.pt'


def main():
    argv = sys.argv[1:]
    architecture = 'mlp'
    forwarded_args = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == '--architecture':
            if index + 1 >= len(argv):
                raise ValueError('--architecture requires mlp or cnn')
            architecture = argv[index + 1]
            index += 2
            continue
        if argument.startswith('--architecture='):
            architecture = argument.split('=', 1)[1]
            index += 1
            continue
        forwarded_args.append(argument)
        index += 1
    if architecture not in ('mlp', 'cnn'):
        raise ValueError("--architecture must be 'mlp' or 'cnn'")
    if architecture == 'cnn':
        import train_pixel_dqn

        original_argv = sys.argv
        try:
            sys.argv = [original_argv[0], *forwarded_args]
            train_pixel_dqn.main()
        finally:
            sys.argv = original_argv
        return

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *forwarded_args]
        args = parse_args()
    finally:
        sys.argv = original_argv
    if args.validation_interval <= 0:
        raise ValueError("validation-interval must be positive")
    if args.plot_interval <= 0:
        raise ValueError("plot-interval must be positive")
    if args.validation_episodes <= 0:
        raise ValueError("validation-episodes must be positive")
    if not 0.0 <= args.minimum_validation_success_rate <= 1.0:
        raise ValueError("minimum-validation-success-rate must be between 0 and 1")
    config = replace(
        DQNConfig(),
        level=args.level,
        episodes=args.episodes,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
        observation_mode=args.observation_mode,
    )
    run_dir, checkpoint_path = training_output_paths(config, args.resume)
    resume_path = (
        checkpoint_path if args.resume == 'auto' else Path(args.resume)
    ) if args.resume is not None else None
    if resume_path is not None and resume_path.name == 'best.pt':
        checkpoint_path = resume_path.with_name('latest.pt')
    best_checkpoint_path = checkpoint_path.with_name('best.pt')
    csv_path = run_dir / 'episodes.csv'
    plot_path = run_dir / 'training_metrics.png'

    env = SMBEnv(
        level=config.level,
        render_mode='human' if args.render else None,
        max_episode_steps=config.max_episode_steps,
        config=config,
        observation_mode=config.observation_mode,
    )
    validation_env = SMBEnv(
        level=config.level,
        max_episode_steps=config.max_episode_steps,
        config=config,
        observation_mode=config.observation_mode,
    )
    agent = DQNAgent(
        observation_size=env.observation_space.shape[0],
        action_count=env.action_space.n,
        config=config,
    )

    start_episode = 0
    statistics_rows = []
    best_validation = None
    if best_checkpoint_path.exists():
        existing_best = torch.load(best_checkpoint_path, map_location='cpu')
        existing_config = existing_best.get('config', {})
        if (
            existing_config.get('level', config.level) == config.level
            and existing_config.get('reward_scale', config.reward_scale)
            == config.reward_scale
        ):
            best_validation = existing_best.get('validation')
    if args.resume is not None:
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

    print(
        f"Training level {config.level} on {agent.device}; "
        f"latest checkpoint: {checkpoint_path}"
    )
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
                'completion_time_seconds': (
                    info['episode_length'] / env.metadata['render_fps']
                    if info['success']
                    else None
                ),
                'success': int(info['success']),
                'checkpoints_reached': info['checkpoints_reached'],
                'deaths': info['deaths'],
                'final_goal_reached': int(info['final_goal_reached']),
                'environment_steps': info['environment_steps'],
                'distance_travelled_towards_checkpoints':
                    info['distance_travelled_towards_checkpoints'],
                'distance_remaining_to_target':
                    info['distance_remaining_to_target'],
                'checkpoint_rewards_accumulated':
                    info['checkpoint_rewards_accumulated'],
                'distance_rewards_accumulated':
                    info['distance_rewards_accumulated'],
                'death_penalties_accumulated':
                    info['death_penalties_accumulated'],
                'final_completion_reward_accumulated':
                    info['final_completion_reward_accumulated'],
                'completion_speed_reward_accumulated':
                    info['completion_speed_reward_accumulated'],
                'epsilon': agent.epsilon,
                'average_loss': statistics.fmean(losses) if losses else 0.0,
                'minimum_distance_to_goal': info['minimum_distance_to_goal'],
            }
            statistics_rows.append(episode_stats)
            write_episode(csv_path, episode_stats)
            completed_episode = episode
            if episode % args.plot_interval == 0:
                save_training_plot(statistics_rows, plot_path)
            completion_time = episode_stats['completion_time_seconds']
            completion_time_text = (
                f'{completion_time:.2f}s' if completion_time is not None else 'n/a'
            )
            print(
                f"Episode {episode}/{config.episodes} | "
                f"reward {episode_reward:.2f} | steps {info['episode_length']} | "
                f"checkpoints {info['checkpoints_reached']} | deaths {info['deaths']} | "
                f"success {info['success']} | completion time {completion_time_text} | "
                f"epsilon {agent.epsilon:.3f}"
            )

            if episode % config.checkpoint_interval == 0:
                agent.save_checkpoint(checkpoint_path, episode, statistics_rows)
            if (
                episode % args.validation_interval == 0
                or episode == config.episodes
            ):
                validation = evaluate_greedy_policy(
                    agent,
                    validation_env,
                    args.validation_episodes,
                    config.seed + 1_000_000,
                )
                average_time = validation['average_completion_time_seconds']
                average_time_text = (
                    f'{average_time:.2f}s' if average_time is not None else 'n/a'
                )
                print(
                    f"Greedy validation @ episode {episode}: "
                    f"{validation['successes']}/{validation['episodes']} "
                    f"({validation['success_rate']:.1%}), "
                    f"average completion {average_time_text}"
                )
                if should_save_validated_policy(
                    validation,
                    best_validation,
                    args.minimum_validation_success_rate,
                ):
                    validation_metadata = dict(
                        validation,
                        minimum_success_rate=args.minimum_validation_success_rate,
                    )
                    agent.save_policy_checkpoint(
                        best_checkpoint_path, episode, validation_metadata
                    )
                    best_validation = validation
                    print(
                        f"Validated policy saved to {best_checkpoint_path}"
                    )

        agent.save_checkpoint(checkpoint_path, completed_episode, statistics_rows)
    except KeyboardInterrupt:
        agent.save_checkpoint(checkpoint_path, completed_episode, statistics_rows)
        print(f"\nInterrupted; checkpoint saved to {checkpoint_path}")
    finally:
        env.close()
        validation_env.close()

    save_training_plot(statistics_rows, plot_path)
    completion_times = [
        row['completion_time_seconds']
        for row in statistics_rows
        if row.get('success') and row.get('completion_time_seconds') is not None
    ]
    if completion_times:
        print(
            f"Average completion time: {statistics.fmean(completion_times):.2f}s "
            "(successful episodes)"
        )
    else:
        print("Average completion time: n/a (no successful episodes)")
    if best_validation is None:
        print(
            "No policy met the greedy validation threshold; latest.pt is not "
            "validated for simulation."
        )
    else:
        print(
            f"Best validated policy: {best_checkpoint_path} "
            f"({best_validation['successes']}/{best_validation['episodes']} "
            f"greedy successes)"
        )
    print(f"Statistics: {csv_path}")
    print(f"Graphs: {plot_path}")


if __name__ == '__main__':
    main()
