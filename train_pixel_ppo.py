import argparse
import statistics
from dataclasses import replace
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'matplotlib', 'numpy', 'pygame', 'torch')

import torch

from pixel_dqn import FRAME_SIZE, OBSERVATION_MODE, PixelFrameStack
from pixel_ppo import PixelPPOAgent, PixelPPOConfig, PixelRolloutBuffer
from pixel_ppo_evaluation import evaluate_policy, write_validation_result
from smb_env import SMBEnv
from train_dqn import (
    read_statistics,
    save_training_plot,
    training_output_paths,
    write_episode,
    write_statistics,
)


def has_reached_environment_step_limit(environment_steps, maximum_steps):
    return maximum_steps is not None and environment_steps >= maximum_steps


def find_latest_resume_checkpoint(checkpoint_dir, level=None):
    checkpoint_root = Path(checkpoint_dir)
    pattern = (
        f'level_{level}/**/latest.pt'
        if level is not None
        else 'level_*/**/latest.pt'
    )
    candidates = [
        path for path in checkpoint_root.glob(pattern)
        if path.is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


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
            action, _, _ = agent.act(state, deterministic=True)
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
    if validation['success_rate'] != best_validation['success_rate']:
        return validation['success_rate'] > best_validation['success_rate']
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
        checkpoint.get('model_type') != 'pixel_ppo'
        or checkpoint.get('checkpoint_type') != 'policy'
        or checkpoint.get('observation_mode') != OBSERVATION_MODE
        or saved_config.get('level', config.level) != config.level
        or saved_config.get('max_episode_steps', config.max_episode_steps)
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
    parser = argparse.ArgumentParser(
        description='Train a pixel-based PPO policy from stacked game frames.'
    )
    # None defaults let resume preserve checkpoint settings unless the user
    # explicitly supplies an override on the command line.
    parser.add_argument('--level', type=int, default=None)
    parser.add_argument('--episodes', type=int, default=None)
    parser.add_argument('--max-episode-steps', type=int, default=None)
    parser.add_argument('--resume', nargs='?', const='auto', default=None)
    parser.add_argument(
        '--initialize-from-dqn',
        type=Path,
        default=None,
        help='Initialize the PPO CNN and policy head from a validated pixel-DQN best.pt.',
    )
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--num-agents', type=int, default=1)
    parser.add_argument('--gamma', type=float, default=None)
    parser.add_argument('--rollout-steps', type=int, default=None)
    parser.add_argument('--ppo-epochs', type=int, default=None)
    parser.add_argument('--minibatch-size', type=int, default=None)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--clip-epsilon', type=float, default=None)
    parser.add_argument('--gae-lambda', type=float, default=None)
    parser.add_argument('--value-loss-coefficient', type=float, default=None)
    parser.add_argument('--entropy-coefficient', type=float, default=None)
    parser.add_argument(
        '--target-kl',
        type=float,
        default=None,
        help='Stop PPO epochs when approximate KL exceeds this value; pass 0 to disable.',
    )
    parser.add_argument('--completion-speed-bonus', type=float, default=None)
    parser.add_argument('--validation-interval', type=int, default=100)
    parser.add_argument('--validation-episodes', type=int, default=10)
    parser.add_argument(
        '--max-environment-steps',
        type=int,
        default=None,
        help='Stop after this total number of environment steps, including resumed steps.',
    )
    parser.add_argument(
        '--minimum-validation-success-rate', type=float, default=0.9
    )
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'cuda'),
        default='auto',
    )
    return parser.parse_args()

def main():
    args = parse_args()
    if args.num_agents <= 0:
        raise ValueError("--num-agents must be positive")
    if args.validation_interval <= 0 or args.validation_episodes <= 0:
        raise ValueError("validation interval and episode count must be positive")
    if args.max_environment_steps is not None and args.max_environment_steps <= 0:
        raise ValueError("max-environment-steps must be positive")
    if args.resume is not None and args.initialize_from_dqn is not None:
        raise ValueError("--initialize-from-dqn cannot be combined with --resume")
    if not 0.0 <= args.minimum_validation_success_rate <= 1.0:
        raise ValueError("minimum-validation-success-rate must be between 0 and 1")
    resume_path = None
    resume_checkpoint = None
    if args.resume == 'auto':
        defaults = PixelPPOConfig()
        resume_path = find_latest_resume_checkpoint(
            defaults.checkpoint_dir,
            level=args.level,
        )
        if resume_path is None:
            level_text = f' for level {args.level}' if args.level is not None else ''
            raise FileNotFoundError(
                f'No pixel PPO latest.pt checkpoint was found{level_text} '
                f'under {defaults.checkpoint_dir}.'
            )
    elif args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(
                f'PPO resume checkpoint does not exist: {resume_path}'
            )
    if resume_path is not None:
        resume_checkpoint = torch.load(resume_path, map_location='cpu')

    saved_config = (
        resume_checkpoint.get('config', {})
        if resume_checkpoint is not None
        else {}
    )
    valid_fields = set(PixelPPOConfig.__dataclass_fields__)
    saved_config = {
        key: value for key, value in saved_config.items()
        if key in valid_fields
    }
    config = PixelPPOConfig(**saved_config) if saved_config else PixelPPOConfig()
    overrides = {
        'level': args.level,
        'episodes': args.episodes,
        'max_episode_steps': args.max_episode_steps,
        'seed': args.seed,
        'gamma': args.gamma,
        'rollout_steps': args.rollout_steps,
        'ppo_epochs': args.ppo_epochs,
        'minibatch_size': args.minibatch_size,
        'learning_rate': args.learning_rate,
        'clip_epsilon': args.clip_epsilon,
        'gae_lambda': args.gae_lambda,
        'value_loss_coefficient': args.value_loss_coefficient,
        'entropy_coefficient': args.entropy_coefficient,
        'target_kl': (None if args.target_kl == 0 else args.target_kl),
        'completion_speed_bonus': args.completion_speed_bonus,
    }
    config = replace(
        config,
        **{key: value for key, value in overrides.items() if value is not None},
        checkpoint_dir='checkpoints/pixel_ppo',
        log_dir='logs/pixel_ppo',
    )
    if args.target_kl == 0:
        config = replace(config, target_kl=None)
    run_dir, checkpoint_path = training_output_paths(
        config,
        str(resume_path) if resume_path is not None else None,
    )
    if resume_path is not None and resume_path.name == 'best.pt':
        raise ValueError("best.pt is for evaluation; resume training from latest.pt.")
    best_checkpoint_path = checkpoint_path.with_name('best.pt')
    best_sampled_checkpoint_path = checkpoint_path.with_name('best_sampled.pt')
    csv_path = run_dir / 'episodes.csv'
    validation_csv_path = run_dir / 'validation.csv'
    plot_path = run_dir / 'training_metrics.png'

    envs = []
    validation_env = None
    agent = None
    statistics_rows = []
    completed_episode = 0
    best_validation = None
    best_sampled_validation = None
    render_window_closed = False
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
        agent = PixelPPOAgent(
            action_count=envs[0].action_space.n,
            config=config,
            device=None if args.device == 'auto' else args.device,
        )
        best_validation = load_existing_best_validation(
            best_checkpoint_path, config
        )
        best_sampled_validation = load_existing_best_validation(
            best_sampled_checkpoint_path, config
        )
        if resume_path is not None:
            checkpoint = agent.load_checkpoint(resume_path)
            completed_episode = int(checkpoint['episode'])
            statistics_rows = (
                read_statistics(csv_path)
                if csv_path.exists()
                else checkpoint.get('training_stats', [])
            )
            statistics_rows = [
                row for row in statistics_rows
                if int(row['episode']) <= completed_episode
            ]
            write_statistics(csv_path, statistics_rows)
        else:
            write_statistics(csv_path, statistics_rows)
            if args.initialize_from_dqn is not None:
                teacher = torch.load(
                    args.initialize_from_dqn,
                    map_location='cpu',
                )
                transfer = agent.initialize_from_dqn_checkpoint(teacher)
                mode_note = (
                    " with an observation-mask version change; PPO will fine-tune it"
                    if transfer['observation_mode'] != OBSERVATION_MODE
                    else ''
                )
                print(
                    f"Initialized PPO from pixel-DQN level "
                    f"{transfer['level']} episode {transfer['episode']}"
                    f"{mode_note}."
                )

        print(
            f"Training pixel PPO on level {config.level} with "
            f"{args.num_agents} parallel agents using {agent.device}; "
            f"latest: {checkpoint_path}"
            + (
                f"; environment-step limit: {args.max_environment_steps}"
                if args.max_environment_steps is not None
                else ''
            )
        )
        stream_episode_counts = [0] * args.num_agents
        states = []
        stacks = []
        initial_target_distances = []
        episode_rewards = [0.0] * args.num_agents
        for index, env in enumerate(envs):
            _, reset_info = env.reset(seed=config.seed + index)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
            stacks.append(stack)
            states.append(stack.frames.copy())
            initial_target_distances.append(
                reset_info['distance_remaining_to_target']
            )

        while (
            completed_episode < config.episodes
            and not render_window_closed
            and not has_reached_environment_step_limit(
                agent.environment_steps, args.max_environment_steps
            )
        ):
            rollout = PixelRolloutBuffer(args.num_agents)
            last_transition_indices = [None] * args.num_agents
            pending_episode_stats = []

            for _ in range(config.rollout_steps):
                for index, env in enumerate(envs):
                    if (
                        completed_episode >= config.episodes
                        or has_reached_environment_step_limit(
                            agent.environment_steps,
                            args.max_environment_steps,
                        )
                    ):
                        break
                    state = states[index]
                    action, log_probability, value = agent.act(state)
                    previous_index = last_transition_indices[index]
                    if previous_index is not None:
                        previous = rollout.streams[index][previous_index]
                        if not previous['done']:
                            rollout.set_next_value(index, previous_index, value)

                    _, reward, terminated, truncated, info = env.step(action)
                    next_state = stacks[index].append(
                        env.get_frame((FRAME_SIZE, FRAME_SIZE))
                    )
                    truncated_value = (
                        agent.value(next_state)
                        if truncated and not terminated
                        else None
                    )
                    transition_index = rollout.add(
                        index,
                        state,
                        action,
                        log_probability,
                        value,
                        reward,
                        terminated,
                        truncated,
                        next_value=truncated_value,
                    )
                    last_transition_indices[index] = transition_index
                    agent.environment_steps += 1
                    states[index] = next_state
                    episode_rewards[index] += reward

                    if args.render and index == 0:
                        env.render()
                        if env.closed:
                            render_window_closed = True

                    if not (terminated or truncated):
                        if render_window_closed:
                            break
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
                    completed_episode += 1
                    pending_episode_stats.append(
                        {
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
                            'epsilon': 0.0,
                            'average_loss': 0.0,
                            'average_policy_loss': 0.0,
                            'average_value_loss': 0.0,
                            'average_entropy': 0.0,
                            'approximate_kl': 0.0,
                            'clip_fraction': 0.0,
                            'epochs_completed': 0,
                            'kl_early_stopped': 0,
                            'minimum_distance_to_goal':
                                info['minimum_distance_to_goal'],
                            'progress': int(episode_made_progress),
                        }
                    )
                    episode_rewards[index] = 0.0
                    if completed_episode < config.episodes:
                        stream_episode_counts[index] += 1
                        seed = (
                            config.seed + index
                            + stream_episode_counts[index] * args.num_agents
                        )
                        _, reset_info = env.reset(seed=seed)
                        stacks[index] = PixelFrameStack(
                            env.get_frame((FRAME_SIZE, FRAME_SIZE))
                        )
                        states[index] = stacks[index].frames.copy()
                        initial_target_distances[index] = (
                            reset_info['distance_remaining_to_target']
                        )
                    if render_window_closed:
                        break
                if (
                    render_window_closed
                    or completed_episode >= config.episodes
                    or has_reached_environment_step_limit(
                        agent.environment_steps, args.max_environment_steps
                    )
                ):
                    break

            for index in range(args.num_agents):
                if last_transition_indices[index] is not None:
                    last_transition = rollout.streams[index][
                        last_transition_indices[index]
                    ]
                    if not last_transition['done']:
                        rollout.finish_stream(index, agent.value(states[index]))

            update_metrics = agent.update(rollout) if len(rollout) else None
            for episode_stats in pending_episode_stats:
                episode_stats['average_loss'] = (
                    update_metrics['loss'] if update_metrics else 0.0
                )
                if update_metrics:
                    episode_stats.update({
                        'average_policy_loss': update_metrics['policy_loss'],
                        'average_value_loss': update_metrics['value_loss'],
                        'average_entropy': update_metrics['entropy'],
                        'approximate_kl': update_metrics['approximate_kl'],
                        'clip_fraction': update_metrics['clip_fraction'],
                        'epochs_completed': update_metrics['epochs_completed'],
                        'kl_early_stopped': int(update_metrics['kl_early_stopped']),
                    })
                statistics_rows.append(episode_stats)
                write_episode(csv_path, episode_stats)
                completion_time = episode_stats['completion_time_seconds']
                completion_time_text = (
                    f'{completion_time:.2f}s'
                    if completion_time is not None
                    else 'n/a'
                )
                print(
                    f"Episode {episode_stats['episode']}/{config.episodes} | "
                    f"reward {episode_stats['episode_reward']:.2f} | "
                    f"steps {episode_stats['episode_length']} | "
                    f"time {completion_time_text} | "
                    f"success {bool(episode_stats['success'])} | "
                    f"progress {bool(episode_stats['progress'])} | "
                    f"update loss "
                    f"{episode_stats['average_loss']:.4f}"
                )

            if any(
                row['episode'] % config.checkpoint_interval == 0
                for row in pending_episode_stats
            ):
                agent.save_checkpoint(
                    checkpoint_path, completed_episode, statistics_rows
                )

            should_validate = (
                any(
                    row['episode'] % args.validation_interval == 0
                    for row in pending_episode_stats
                )
                or completed_episode == config.episodes
                or has_reached_environment_step_limit(
                    agent.environment_steps, args.max_environment_steps
                )
            )
            if should_validate:
                for mode, deterministic in (
                    ('greedy', True),
                    ('sampled', False),
                ):
                    validation = evaluate_policy(
                        agent,
                        validation_env,
                        args.validation_episodes,
                        config.seed + 1_000_000,
                        deterministic,
                    )
                    validation_result = dict(
                        validation,
                        episode=completed_episode,
                        environment_steps=agent.environment_steps,
                        policy_mode=mode,
                    )
                    write_validation_result(
                        validation_csv_path,
                        validation_result,
                    )
                    average_time = validation['average_completion_time_seconds']
                    average_time_text = (
                        f'{average_time:.2f}s'
                        if average_time is not None
                        else 'n/a'
                    )
                    print(
                        f"{mode.capitalize()} validation @ episode "
                        f"{completed_episode}: "
                        f"{validation['successes']}/{validation['episodes']} "
                        f"({validation['success_rate']:.1%}), "
                        f"average completion {average_time_text}"
                    )
                    previous_best = (
                        best_validation
                        if deterministic
                        else best_sampled_validation
                    )
                    if should_save_validated_policy(
                        validation,
                        previous_best,
                        args.minimum_validation_success_rate,
                    ):
                        validation_metadata = dict(
                            validation_result,
                            minimum_success_rate=(
                                args.minimum_validation_success_rate
                            ),
                        )
                        policy_path = (
                            best_checkpoint_path
                            if deterministic
                            else best_sampled_checkpoint_path
                        )
                        agent.save_policy_checkpoint(
                            policy_path,
                            completed_episode,
                            validation_metadata,
                        )
                        if deterministic:
                            best_validation = validation
                        else:
                            best_sampled_validation = validation
                        print(f"Validated policy saved to {policy_path}")

        agent.save_checkpoint(checkpoint_path, completed_episode, statistics_rows)
        if has_reached_environment_step_limit(
            agent.environment_steps, args.max_environment_steps
        ):
            print(
                f"\nEnvironment-step limit reached at "
                f"{agent.environment_steps}; checkpoint saved to "
                f"{checkpoint_path} at episode {completed_episode}"
            )
        elif render_window_closed:
            print(
                f"\nRender window closed; checkpoint saved to "
                f"{checkpoint_path} at episode {completed_episode}"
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

    save_training_plot(
        statistics_rows,
        plot_path,
        exploration_label='Epsilon (not used by PPO)',
    )
    if best_validation is None:
        print("No greedy policy met the validation threshold.")
    else:
        print(
            f"Best greedy policy: {best_checkpoint_path} "
            f"({best_validation['successes']}/{best_validation['episodes']} "
            f"successes)"
        )
    if best_sampled_validation is None:
        print("No sampled policy met the validation threshold.")
    else:
        print(
            f"Best sampled policy: {best_sampled_checkpoint_path} "
            f"({best_sampled_validation['successes']}/"
            f"{best_sampled_validation['episodes']} successes)"
        )
    print(f"Statistics: {csv_path}")
    print(f"Validation history: {validation_csv_path}")
    print(f"Graphs: {plot_path}")


if __name__ == '__main__':
    main()
