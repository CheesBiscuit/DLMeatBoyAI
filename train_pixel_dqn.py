import argparse
import statistics
from dataclasses import replace
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'matplotlib', 'numpy', 'pygame', 'torch')

import torch

from dqn_config import DQNConfig
from pixel_dqn import (
    FRAME_SIZE,
    OBSERVATION_MODE,
    PixelDQNAgent,
    PixelFrameStack,
)
from smb_env import SMBEnv
from train_dqn import (
    read_statistics,
    save_training_plot,
    training_output_paths,
    write_episode,
    write_statistics,
)


def evaluate_greedy_policy(agent, env, episodes, seed):
    successful_completion_times = []
    successes = 0
    for episode_index in range(episodes):
        env.reset(seed=seed + episode_index)
        stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
        state = stack.frames.copy()
        terminated = False
        truncated = False
        info = {}
        while not (terminated or truncated):
            action = agent.select_action(state, explore=False)
            _, _, terminated, truncated, info = env.step(action)
            state = stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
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


def load_existing_best_validation(path, config):
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location='cpu')
    saved_config = checkpoint.get('config', {})
    if (
        checkpoint.get('model_type') != 'pixel_dqn'
        or checkpoint.get('checkpoint_type') != 'policy'
        or checkpoint.get('observation_mode') != OBSERVATION_MODE
        or saved_config.get('level', config.level) != config.level
        or saved_config.get(
            'max_episode_steps', config.max_episode_steps
        )
        != config.max_episode_steps
        or saved_config.get('reward_scale', config.reward_scale)
        != config.reward_scale
        or saved_config.get(
            'completion_speed_bonus', config.completion_speed_bonus
        )
        != config.completion_speed_bonus
    ):
        return None
    validation = checkpoint.get('validation')
    if not validation or 'success_rate' not in validation:
        return None
    return validation


def parse_args():
    defaults = DQNConfig()
    parser = argparse.ArgumentParser(
        description='Train a CNN DQN from stacked game frames.'
    )
    parser.add_argument('--level', type=int, default=defaults.level)
    parser.add_argument('--episodes', type=int, default=defaults.episodes)
    parser.add_argument(
        '--max-episode-steps', type=int, default=defaults.max_episode_steps
    )
    parser.add_argument('--resume', nargs='?', const='auto', default=None)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--replay-capacity', type=int, default=10_000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-starts', type=int, default=1_000)
    parser.add_argument(
        '--completion-speed-bonus',
        type=float,
        default=DQNConfig().completion_speed_bonus,
        help='Reward added for each unused episode step on completion.',
    )
    parser.add_argument(
        '--validation-interval',
        type=int,
        default=100,
        help='Run greedy validation every N completed training episodes.',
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
    parser.add_argument('--epsilon-progress-floor', type=float, default=0.3)
    parser.add_argument('--epsilon-progress-window', type=int, default=20)
    parser.add_argument('--epsilon-progress-episodes', type=int, default=3)
    parser.add_argument(
        '--epsilon-progress-distance-fraction', type=float, default=0.1
    )
    parser.add_argument(
        '--num-agents',
        type=int,
        default=1,
        help='Parallel game instances sharing one model and replay buffer.',
    )
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'cuda'),
        default='auto',
        help='Compute device (auto uses CUDA when available).',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_agents <= 0:
        raise ValueError("--num-agents must be positive")
    if args.validation_interval <= 0:
        raise ValueError("validation-interval must be positive")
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
        replay_capacity=args.replay_capacity,
        batch_size=args.batch_size,
        learning_starts=args.learning_starts,
        completion_speed_bonus=args.completion_speed_bonus,
        epsilon_progress_floor=args.epsilon_progress_floor,
        epsilon_progress_window=args.epsilon_progress_window,
        epsilon_progress_episodes=args.epsilon_progress_episodes,
        epsilon_progress_distance_fraction=(
            args.epsilon_progress_distance_fraction
        ),
        checkpoint_dir='checkpoints/pixel_dqn',
        log_dir='logs/pixel_dqn',
    )
    run_dir, checkpoint_path = training_output_paths(config, args.resume)
    resume_path = (
        checkpoint_path if args.resume == 'auto' else Path(args.resume)
    ) if args.resume is not None else None
    if resume_path is not None and resume_path.name == 'best.pt':
        raise ValueError(
            "best.pt is for evaluation only; resume training from latest.pt."
        )
    best_checkpoint_path = checkpoint_path.with_name('best.pt')
    csv_path = run_dir / 'episodes.csv'
    plot_path = run_dir / 'training_metrics.png'

    envs = []
    agent = None
    validation_env = None
    statistics_rows = []
    start_episode = 0
    completed_episode = start_episode
    render_window_closed = False
    best_validation = None
    try:
        for index in range(args.num_agents):
            envs.append(
                SMBEnv(
                    level=config.level,
                    render_mode='human' if args.render and index == 0 else None,
                    max_episode_steps=config.max_episode_steps,
                    config=config,
                )
            )
        validation_env = SMBEnv(
            level=config.level,
            max_episode_steps=config.max_episode_steps,
            config=config,
        )
        agent = PixelDQNAgent(
            action_count=envs[0].action_space.n,
            config=config,
            device=None if args.device == 'auto' else args.device,
        )
        best_validation = load_existing_best_validation(
            best_checkpoint_path, config
        )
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
            f"Training pixel DQN on level {config.level} with {args.num_agents} "
            f"parallel agents using {agent.device}; latest: {checkpoint_path}"
        )
        completed_episode = start_episode
        stream_episode_counts = [0] * args.num_agents
        episode_rewards = [0.0] * args.num_agents
        losses = [[] for _ in range(args.num_agents)]
        states = []
        stacks = []
        initial_target_distances = []
        for index, env in enumerate(envs):
            _, reset_info = env.reset(seed=config.seed + index)
            agent.replay_buffer.start_episode(index)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
            stacks.append(stack)
            states.append(stack.frames.copy())
            initial_target_distances.append(
                reset_info['distance_remaining_to_target']
            )

        while completed_episode < config.episodes and not render_window_closed:
            for index, env in enumerate(envs):
                if completed_episode >= config.episodes:
                    break

                state = states[index]
                action = agent.select_action(state)
                _, reward, terminated, truncated, info = env.step(action)
                next_state = stacks[index].append(
                    env.get_frame((FRAME_SIZE, FRAME_SIZE))
                )
                agent.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated,
                    stream_id=index,
                )
                agent.advance_exploration()
                states[index] = next_state
                episode_rewards[index] += reward

                if len(agent.replay_buffer) >= config.learning_starts:
                    loss = agent.train_step()
                    if loss is not None:
                        losses[index].append(loss)
                if args.render and index == 0:
                    env.render()
                    if env.closed:
                        render_window_closed = True
                        break

                if not (terminated or truncated):
                    continue

                distance_improvement = (
                    initial_target_distances[index]
                    - info['distance_remaining_to_target']
                ) / max(1.0, initial_target_distances[index])
                episode_made_progress = bool(
                    info['success']
                    or info['checkpoints_reached'] > 0
                    or distance_improvement
                    >= config.epsilon_progress_distance_fraction
                )
                epsilon_progress_unlocked_now = (
                    agent.record_episode_progress(episode_made_progress)
                )
                completed_episode += 1
                episode_stats = {
                    'episode': completed_episode,
                    'episode_reward': episode_rewards[index],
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
                    'average_loss': (
                        statistics.fmean(losses[index]) if losses[index] else 0.0
                    ),
                    'minimum_distance_to_goal': info['minimum_distance_to_goal'],
                }
                statistics_rows.append(episode_stats)
                write_episode(csv_path, episode_stats)
                completion_time = episode_stats['completion_time_seconds']
                completion_time_text = (
                    f'{completion_time:.2f}s'
                    if completion_time is not None
                    else 'n/a'
                )
                print(
                    f"Episode {completed_episode}/{config.episodes} | "
                    f"agent {index + 1}/{args.num_agents} | "
                    f"reward {episode_rewards[index]:.2f} | "
                    f"steps {info['episode_length']} | "
                    f"time {completion_time_text} | "
                    f"success {info['success']} | "
                    f"progress {episode_made_progress} | "
                    f"epsilon {agent.epsilon:.3f}"
                )
                if epsilon_progress_unlocked_now:
                    print(
                        "Progress detected in "
                        f"{sum(agent.epsilon_progress_history)}/"
                        f"{len(agent.epsilon_progress_history)} recent episodes; "
                        "epsilon can now decay below "
                        f"{config.epsilon_progress_floor:.2f}."
                    )
                episode_rewards[index] = 0.0
                losses[index] = []
                if completed_episode % config.checkpoint_interval == 0:
                    agent.save_checkpoint(
                        checkpoint_path, completed_episode, statistics_rows
                    )
                if (
                    completed_episode % args.validation_interval == 0
                    or completed_episode == config.episodes
                ):
                    validation = evaluate_greedy_policy(
                        agent,
                        validation_env,
                        args.validation_episodes,
                        config.seed + 1_000_000,
                    )
                    average_time = validation[
                        'average_completion_time_seconds'
                    ]
                    average_time_text = (
                        f'{average_time:.2f}s'
                        if average_time is not None
                        else 'n/a'
                    )
                    print(
                        f"Greedy validation @ episode {completed_episode}: "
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
                            minimum_success_rate=(
                                args.minimum_validation_success_rate
                            ),
                        )
                        agent.save_policy_checkpoint(
                            best_checkpoint_path,
                            completed_episode,
                            validation_metadata,
                        )
                        best_validation = validation
                        print(
                            f"Validated policy saved to "
                            f"{best_checkpoint_path}"
                        )

                if completed_episode < config.episodes:
                    stream_episode_counts[index] += 1
                    seed = (
                        config.seed
                        + index
                        + stream_episode_counts[index] * args.num_agents
                    )
                    _, reset_info = env.reset(seed=seed)
                    agent.replay_buffer.start_episode(index)
                    initial_target_distances[index] = (
                        reset_info['distance_remaining_to_target']
                    )
                    stacks[index] = PixelFrameStack(
                        env.get_frame((FRAME_SIZE, FRAME_SIZE))
                    )
                    states[index] = stacks[index].frames.copy()

        agent.save_checkpoint(checkpoint_path, completed_episode, statistics_rows)
        if render_window_closed:
            print(
                f"\nRender window closed; checkpoint saved to {checkpoint_path} "
                f"at episode {completed_episode}"
            )
    except KeyboardInterrupt:
        if agent is not None:
            agent.save_checkpoint(checkpoint_path, completed_episode, statistics_rows)
        print(f"\nInterrupted; checkpoint saved to {checkpoint_path}")
    finally:
        for env in envs:
            env.close()
        if validation_env is not None:
            validation_env.close()

    save_training_plot(statistics_rows, plot_path)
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
