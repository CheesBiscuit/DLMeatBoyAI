import argparse
import csv
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'numpy', 'pygame', 'torch')

import torch

from pixel_ppo import PixelPPOAgent, PixelPPOConfig
from pixel_ppo_evaluation import evaluate_policy
from smb_env import SMBEnv


EVALUATION_FIELDS = (
    'evaluated_at',
    'checkpoint',
    'checkpoint_episode',
    'training_level',
    'test_level',
    'policy_mode',
    'episodes',
    'successes',
    'success_rate',
    'average_reward',
    'average_episode_length',
    'average_completion_time_seconds',
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate a pixel-based PPO checkpoint across one or more levels.'
    )
    parser.add_argument('--level', type=int, default=None)
    parser.add_argument(
        '--levels',
        type=int,
        nargs='+',
        default=None,
        help='Levels to test with the same checkpoint (1-8).',
    )
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--max-episode-steps', type=int, default=None)
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument(
        '--policy-mode',
        choices=('both', 'sampled', 'greedy'),
        default='both',
        help='Evaluate PPO action sampling, argmax actions, or both.',
    )
    parser.add_argument(
        '--results-csv',
        type=Path,
        default=Path('logs/pixel_ppo/evaluation_results.csv'),
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render evaluation episodes (headless by default).',
    )
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'cuda'),
        default='auto',
    )
    return parser.parse_args()


def default_checkpoint_path(level):
    level_dir = Path('checkpoints/pixel_ppo') / f'level_{level}'
    best_paths = []
    for filename in ('best_sampled.pt', 'best.pt'):
        best_paths.extend(level_dir.glob(f'run_*/{filename}'))
        root_best = level_dir / filename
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


def append_evaluation_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=EVALUATION_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({field: result.get(field) for field in EVALUATION_FIELDS})
        file.flush()


def main():
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        raise ValueError("--max-episode-steps must be positive")
    if args.levels is not None:
        levels = args.levels
    else:
        levels = [
            args.level if args.level is not None else PixelPPOConfig().level
        ]
    if any(level < 1 or level > 8 for level in levels):
        raise ValueError("levels must be between 1 and 8")
    if len(set(levels)) != len(levels):
        raise ValueError("--levels must not contain duplicates")

    if args.level is not None:
        checkpoint_level = args.level
    elif args.levels is not None:
        checkpoint_level = levels[0]
    else:
        checkpoint_level = PixelPPOConfig().level
    checkpoint_path = args.checkpoint or default_checkpoint_path(checkpoint_level)
    saved_checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if saved_checkpoint.get('model_type') != 'pixel_ppo':
        raise ValueError("Checkpoint is not a pixel-based PPO model")
    config_fields = {field.name for field in fields(PixelPPOConfig)}
    saved_config = {
        key: value
        for key, value in saved_checkpoint.get('config', {}).items()
        if key in config_fields
    }
    training_config = PixelPPOConfig(**saved_config)
    training_level = training_config.level
    modes = (
        ('sampled', False),
        ('greedy', True),
    ) if args.policy_mode == 'both' else (
        (args.policy_mode, args.policy_mode == 'greedy'),
    )
    checkpoint_episode = int(saved_checkpoint.get('episode', 0))
    print(
        f"Checkpoint trained on level {training_level}, episode "
        f"{checkpoint_episode}: {checkpoint_path}"
    )
    if saved_checkpoint.get('checkpoint_type') == 'policy':
        validation = saved_checkpoint.get('validation', {})
        print(
            "Checkpoint policy mode: "
            f"{validation.get('policy_mode', 'unspecified')}"
        )
    else:
        print("Evaluating latest training policy directly.")
    if any(level != training_level for level in levels):
        print(
            "Levels different from the training level are held-out "
            "generalization tests; the checkpoint is not updated."
        )

    for level in levels:
        config = replace(
            training_config,
            level=level,
            max_episode_steps=(
                args.max_episode_steps
                if args.max_episode_steps is not None
                else training_config.max_episode_steps
            ),
        )
        env = SMBEnv(
            level=level,
            render_mode='human' if args.render else None,
            max_episode_steps=config.max_episode_steps,
            config=config,
        )
        try:
            agent = PixelPPOAgent(
                action_count=env.action_space.n,
                config=config,
                device=None if args.device == 'auto' else args.device,
            )
            if saved_checkpoint.get('checkpoint_type') == 'policy':
                agent.load_policy_checkpoint(saved_checkpoint)
            else:
                agent.load_inference_checkpoint(saved_checkpoint)

            for mode, deterministic in modes:
                result = evaluate_policy(
                    agent,
                    env,
                    args.episodes,
                    config.seed + 1_000_000,
                    deterministic,
                    render=args.render,
                )
                completion_time = result['average_completion_time_seconds']
                completion_text = (
                    f'{completion_time:.2f}s'
                    if completion_time is not None
                    else 'n/a'
                )
                print(
                    f"Level {level} {mode}: "
                    f"{result['successes']}/{result['episodes']} successes "
                    f"({result['success_rate']:.1%}), "
                    f"average reward {result['average_reward']:.2f}, "
                    f"average completion {completion_text}"
                )
                append_evaluation_result(
                    args.results_csv,
                    {
                        'evaluated_at': datetime.now().astimezone().isoformat(
                            timespec='seconds'
                        ),
                        'checkpoint': str(checkpoint_path),
                        'checkpoint_episode': checkpoint_episode,
                        'training_level': training_level,
                        'test_level': level,
                        'policy_mode': mode,
                        **result,
                    },
                )
        finally:
            env.close()

    print(f"Evaluation results saved to {args.results_csv}")


if __name__ == '__main__':
    main()
