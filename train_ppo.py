"""Train an MLP or CNN PPO policy in SMBEnv."""
import argparse
import statistics
from dataclasses import replace
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'matplotlib', 'numpy', 'pygame', 'torch')

import torch

from ppo_agent import PPOAgent, RolloutBuffer
from ppo_config import PPOConfig
from pixel_dqn import FRAME_SIZE, PixelFrameStack
from smb_env import SMBEnv
from train_dqn import (
    read_statistics,
    save_training_plot,
    should_save_validated_policy,
    training_output_paths,
    write_episode,
    write_statistics,
)


def parse_args(argv=None):
    defaults = PPOConfig()
    parser = argparse.ArgumentParser(description='Train an MLP or CNN PPO policy.')
    parser.add_argument('--architecture', choices=('mlp', 'cnn'), default='mlp')
    parser.add_argument('--level', type=int, default=defaults.level)
    parser.add_argument('--episodes', type=int, default=defaults.episodes)
    parser.add_argument('--max-episode-steps', type=int, default=defaults.max_episode_steps)
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--resume', nargs='?', const='auto', default=None)
    parser.add_argument('--initialize-from-bc', type=Path, default=None,
                        help='Initialize the PPO actor-critic network from a behavioral-cloning checkpoint.')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--rollout-steps', type=int, default=defaults.rollout_steps)
    parser.add_argument('--ppo-epochs', type=int, default=defaults.ppo_epochs)
    parser.add_argument('--minibatch-size', type=int, default=defaults.minibatch_size)
    parser.add_argument('--learning-rate', type=float, default=defaults.learning_rate)
    parser.add_argument('--validation-interval', type=int, default=100)
    parser.add_argument('--plot-interval', type=int, default=25, help='Refresh training plots every N episodes.')
    # SMBEnv has no randomness, so greedy validation episodes are identical; 1 is enough.
    parser.add_argument('--validation-episodes', type=int, default=1)
    parser.add_argument('--validation-seed', type=int, default=None,
                        help='Fixed validation seed. Defaults to training seed + 1000000.')
    parser.add_argument('--minimum-validation-success-rate', type=float, default=0.9)
    return parser.parse_args(argv)


def evaluate_policy(agent, env, architecture, episodes, seed):
    successes = 0
    completion_times = []
    for index in range(episodes):
        observation, _ = env.reset(seed=seed + index)
        stack = (
            PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
            if architecture == 'cnn' else None
        )
        state = stack.frames.copy() if stack is not None else observation
        terminated = truncated = False
        info = {}
        while not (terminated or truncated):
            action, _, _ = agent.act(state, deterministic=True)
            next_observation, _, terminated, truncated, info = env.step(action)
            state = (
                stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
                if stack is not None else next_observation
            )
        if info.get('success'):
            successes += 1
            completion_times.append(info['episode_length'] / env.metadata['render_fps'])
    return {
        'episodes': episodes,
        'seed': seed,
        'successes': successes,
        'success_rate': successes / episodes,
        'average_completion_time_seconds': (
            statistics.fmean(completion_times) if completion_times else None
        ),
    }


def _load_best_validation(path, architecture, config, validation_seed):
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location='cpu')
    saved = checkpoint.get('config', {})
    if (
        checkpoint.get('checkpoint_type') != 'policy'
        or checkpoint.get('architecture') != architecture
        or saved.get('level', config.level) != config.level
        or saved.get('reward_scale', config.reward_scale) != config.reward_scale
        or saved.get('completion_speed_bonus', config.completion_speed_bonus)
        != config.completion_speed_bonus
    ):
        return None
    validation = checkpoint.get('validation')
    if not isinstance(validation, dict) or validation.get('seed') != validation_seed:
        return None
    return validation


def should_save_best_observed_policy(validation, best_validation):
    if best_validation is None:
        return True
    if validation['success_rate'] != best_validation['success_rate']:
        return validation['success_rate'] > best_validation['success_rate']
    average_time = validation.get('average_completion_time_seconds')
    best_time = best_validation.get('average_completion_time_seconds')
    return average_time is not None and (best_time is None or average_time < best_time)


def _mean_update_metric(updates, key):
    values = [update[key] for update in updates if key in update]
    return statistics.fmean(values) if values else 0.0


def main(argv=None):
    args = parse_args(argv)
    if args.validation_interval <= 0 or args.validation_episodes <= 0 or args.plot_interval <= 0:
        raise ValueError('validation, plotting intervals and episode count must be positive')
    if not 0 <= args.minimum_validation_success_rate <= 1:
        raise ValueError('minimum validation success rate must be in [0, 1]')
    config = replace(
        PPOConfig(),
        level=args.level,
        episodes=args.episodes,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
        rollout_steps=args.rollout_steps,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        learning_rate=args.learning_rate,
        checkpoint_dir=f'checkpoints/{args.architecture}_ppo',
        log_dir=f'logs/{args.architecture}_ppo',
    )
    run_dir, checkpoint_path = training_output_paths(config, args.resume)
    resume_path = checkpoint_path if args.resume == 'auto' else (
        Path(args.resume) if args.resume is not None else None
    )
    if resume_path is not None and resume_path.name == 'best.pt':
        raise ValueError('best.pt is inference-only; resume from latest.pt')
    best_path = checkpoint_path.with_name('best.pt')
    best_observed_path = checkpoint_path.with_name('best_observed.pt')
    validation_seed = config.seed + 1_000_000 if args.validation_seed is None else args.validation_seed
    csv_path = run_dir / 'episodes.csv'
    plot_path = run_dir / 'training_metrics.png'

    env = validation_env = agent = None
    rows = []
    completed_episode = 0
    best_validation = None
    best_observed_validation = None
    try:
        env = SMBEnv(
            level=config.level,
            render_mode='human' if args.render else None,
            max_episode_steps=config.max_episode_steps,
            config=config,
            observation_mode='pixels' if args.architecture == 'cnn' else 'local_grid',
        )
        validation_env = SMBEnv(
            level=config.level,
            max_episode_steps=config.max_episode_steps,
            config=config,
            observation_mode='pixels' if args.architecture == 'cnn' else 'local_grid',
        )
        agent = PPOAgent(
            args.architecture,
            env.action_space.n,
            observation_size=env.observation_space.shape[0] if args.architecture == 'mlp' else None,
            config=config,
            device=None if args.device == 'auto' else args.device,
        )
        if args.initialize_from_bc is not None:
            if resume_path is not None:
                raise ValueError('--initialize-from-bc cannot be combined with --resume')
            bc_checkpoint = torch.load(args.initialize_from_bc, map_location=agent.device, weights_only=False)
            if bc_checkpoint.get('checkpoint_type') != 'behavioral_cloning_policy':
                raise ValueError('Initialization file is not a behavioral-cloning policy')
            if bc_checkpoint.get('architecture') != args.architecture:
                raise ValueError('Behavioral-cloning architecture does not match PPO')
            if int(bc_checkpoint.get('action_count', -1)) != env.action_space.n:
                raise ValueError('Behavioral-cloning action count does not match the environment')
            agent.network.load_state_dict(bc_checkpoint['network'])
            print(f'Initialized PPO actor-critic from behavioral cloning: {args.initialize_from_bc}')
        best_validation = _load_best_validation(best_path, args.architecture, config, validation_seed)
        best_observed_validation = _load_best_validation(best_observed_path, args.architecture, config, validation_seed)
        if resume_path is not None:
            checkpoint = agent.load_checkpoint(resume_path)
            completed_episode = int(checkpoint['episode'])
            rows = read_statistics(csv_path) if csv_path.exists() else checkpoint.get('training_stats', [])
            rows = [row for row in rows if int(row['episode']) <= completed_episode]
        write_statistics(csv_path, rows)
        print(
            f'Training {args.architecture.upper()} PPO on level {config.level} '
            f'using {agent.device}; latest checkpoint: {checkpoint_path}'
        )

        observation, _ = env.reset(seed=config.seed + completed_episode + 1)
        stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if args.architecture == 'cnn' else None
        state = stack.frames.copy() if stack is not None else observation
        episode_reward = 0.0
        episode_losses = []
        episode_update_metrics = []
        episode_length = 0
        rollout = RolloutBuffer()
        previous_index = None  # last non-final transition, awaiting V(next state)
        while completed_episode < config.episodes:
            action, log_probability, value = agent.act(state)
            if previous_index is not None:
                # V(s_t) from this act() call is the bootstrap for transition t-1
                rollout.set_next_value(0, previous_index, value)
            next_observation, reward, terminated, truncated, info = env.step(action)
            next_state = (
                stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
                if stack is not None else next_observation
            )
            # Only a truncated step needs an explicit bootstrap here; terminated steps
            # bootstrap to 0 inside add(), and ordinary steps are filled in on the next act().
            bootstrap = agent.value(next_state) if truncated else None
            index = rollout.add(
                0, state, action, log_probability, value, reward,
                terminated, truncated, next_value=bootstrap,
            )
            previous_index = None if (terminated or truncated) else index
            agent.environment_steps += 1
            episode_reward += reward
            episode_length += 1
            state = next_state

            if args.render:
                env.render()
                if env.closed:
                    break

            # Update only when the rollout is full. Episodes may span rollouts and several
            # episodes may share one: RolloutBuffer's terminated/done flags stop GAE at
            # episode boundaries. (Updating at every episode end gave ~30-sample batches.)
            if len(rollout) >= config.rollout_steps:
                rollout.finish_stream(0, agent.value(state))
                metrics = agent.update(rollout)
                if metrics['optimizer_updates'] > 0:
                    episode_losses.append(metrics['loss'])
                episode_update_metrics.append(metrics)
                rollout = RolloutBuffer()
                previous_index = None

            if terminated or truncated:
                completed_episode += 1
                episode_stats = {
                    'episode': completed_episode,
                    'episode_reward': episode_reward,
                    'episode_length': info['episode_length'],
                    'completion_time_seconds': (
                        info['episode_length'] / env.metadata['render_fps']
                        if info.get('success') else None
                    ),
                    'success': int(info.get('success', False)),
                    'checkpoints_reached': info.get('checkpoints_reached', 0),
                    'deaths': info.get('deaths', 0),
                    'final_goal_reached': int(info.get('final_goal_reached', False)),
                    'environment_steps': agent.environment_steps,
                    'distance_travelled_towards_checkpoints': info.get('distance_travelled_towards_checkpoints', 0.0),
                    'distance_remaining_to_target': info.get('distance_remaining_to_target', 0.0),
                    'checkpoint_rewards_accumulated': info.get('checkpoint_rewards_accumulated', 0.0),
                    'distance_rewards_accumulated': info.get('distance_rewards_accumulated', 0.0),
                    'death_penalties_accumulated': info.get('death_penalties_accumulated', 0.0),
                    'final_completion_reward_accumulated': info.get('final_completion_reward_accumulated', 0.0),
                    'completion_speed_reward_accumulated': info.get('completion_speed_reward_accumulated', 0.0),
                    'epsilon': 0.0,
                    'average_loss': statistics.fmean(episode_losses) if episode_losses else 0.0,
                    'minimum_distance_to_goal': info.get('minimum_distance_to_goal', 0.0),
                    'ppo_policy_loss': _mean_update_metric(episode_update_metrics, 'policy_loss'),
                    'ppo_value_loss': _mean_update_metric(episode_update_metrics, 'value_loss'),
                    'ppo_entropy': _mean_update_metric(episode_update_metrics, 'entropy'),
                    'ppo_approximate_kl': _mean_update_metric(episode_update_metrics, 'approximate_kl'),
                    'ppo_approximate_kl_max': max((item.get('approximate_kl_max', 0.0) for item in episode_update_metrics), default=0.0),
                    'ppo_clip_fraction': _mean_update_metric(episode_update_metrics, 'clip_fraction'),
                    'ppo_epochs_completed': sum(item.get('epochs_completed', 0) for item in episode_update_metrics),
                    'ppo_kl_early_stopped': int(any(item.get('kl_early_stopped', False) for item in episode_update_metrics)),
                    'ppo_optimizer_updates': sum(item.get('optimizer_updates', 0) for item in episode_update_metrics),
                }
                rows.append(episode_stats)
                write_episode(csv_path, episode_stats)
                if completed_episode % args.plot_interval == 0:
                    save_training_plot(rows, plot_path)
                completion = episode_stats['completion_time_seconds']
                summary = (
                    f"Episode {completed_episode}/{config.episodes} | "
                    f"reward {episode_reward:.2f} | steps {episode_length} | "
                    f"success {episode_stats['success']} | completion {completion:.2f}s"
                    if completion is not None else
                    f"Episode {completed_episode}/{config.episodes} | "
                    f"reward {episode_reward:.2f} | steps {episode_length} | "
                    f"success {episode_stats['success']}"
                )
                print(summary)
                episode_reward = 0.0
                episode_losses = []
                episode_update_metrics = []
                episode_length = 0

                if completed_episode % config.checkpoint_interval == 0:
                    agent.save_checkpoint(checkpoint_path, completed_episode, rows)
                if (
                    completed_episode % args.validation_interval == 0
                    or completed_episode == config.episodes
                ):
                    validation = evaluate_policy(
                        agent, validation_env, args.architecture,
                        args.validation_episodes, validation_seed,
                    )
                    print(
                        f"Greedy validation @ episode {completed_episode}: "
                        f"{validation['successes']}/{validation['episodes']} "
                        f"({validation['success_rate']:.1%})"
                    )
                    if should_save_best_observed_policy(validation, best_observed_validation):
                        agent.save_policy_checkpoint(best_observed_path, completed_episode, validation)
                        best_observed_validation = validation
                    if should_save_validated_policy(
                        validation, best_validation,
                        args.minimum_validation_success_rate,
                    ):
                        agent.save_policy_checkpoint(best_path, completed_episode, validation)
                        best_validation = validation

                if completed_episode < config.episodes:
                    observation, _ = env.reset(seed=config.seed + completed_episode + 1)
                    stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if args.architecture == 'cnn' else None
                    state = stack.frames.copy() if stack is not None else observation

        agent.save_checkpoint(checkpoint_path, completed_episode, rows)
    except KeyboardInterrupt:
        if agent is not None:
            agent.save_checkpoint(checkpoint_path, completed_episode, rows)
        print(f'Interrupted; checkpoint saved to {checkpoint_path}')
    finally:
        if env is not None:
            env.close()
        if validation_env is not None:
            validation_env.close()
    save_training_plot(rows, plot_path)
    print(f'Statistics: {csv_path}')
    print(f'Graphs: {plot_path}')
    print(f'Latest checkpoint: {checkpoint_path}')


if __name__ == '__main__':
    main()