"""Unified CLI for the four algorithm/architecture combinations."""
import argparse
import sys


def parse_selection(argv=None):
    parser = argparse.ArgumentParser(
        description='Train DQN or PPO with an MLP or CNN policy.'
    )
    parser.add_argument('--algorithm', choices=('dqn', 'ppo'), default='dqn')
    parser.add_argument('--architecture', choices=('mlp', 'cnn'), default='mlp')
    return parser.parse_known_args(argv)


def main(argv=None):
    selected, remaining = parse_selection(argv)
    if selected.algorithm == 'ppo':
        from train_ppo import main as train_ppo
        train_ppo(['--architecture', selected.architecture, *remaining])
        return

    from train_dqn import main as train_dqn
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], '--architecture', selected.architecture, *remaining]
        train_dqn()
    finally:
        sys.argv = original_argv


if __name__ == '__main__':
    main()
