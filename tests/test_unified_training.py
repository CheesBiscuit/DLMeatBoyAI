import sys
import unittest
from unittest.mock import patch

from train import parse_selection


class UnifiedTrainingCliTests(unittest.TestCase):
    def test_defaults_to_existing_mlp_dqn(self):
        selected, remaining = parse_selection([])
        self.assertEqual(selected.algorithm, 'dqn')
        self.assertEqual(selected.architecture, 'mlp')
        self.assertEqual(remaining, [])

    def test_selects_all_four_combinations(self):
        for algorithm in ('dqn', 'ppo'):
            for architecture in ('mlp', 'cnn'):
                selected, remaining = parse_selection([
                    '--algorithm', algorithm, '--architecture', architecture,
                    '--episodes', '2',
                ])
                self.assertEqual(selected.algorithm, algorithm)
                self.assertEqual(selected.architecture, architecture)
                self.assertEqual(remaining, ['--episodes', '2'])

    def test_dispatches_ppo_to_ppo_trainer(self):
        with patch('train_ppo.main') as trainer:
            from train import main
            main(['--algorithm', 'ppo', '--architecture', 'cnn', '--episodes', '3'])
            trainer.assert_called_once_with(['--architecture', 'cnn', '--episodes', '3'])

    def test_dispatches_dqn_through_legacy_trainer(self):
        from train import main
        original = sys.argv
        observed_argv = []

        def capture_argv():
            observed_argv.extend(sys.argv[1:])

        with patch('train_dqn.main', side_effect=capture_argv) as trainer:
            try:
                main(['--algorithm', 'dqn', '--architecture', 'cnn', '--episodes', '3'])
                self.assertEqual(
                    observed_argv,
                    ['--architecture', 'cnn', '--episodes', '3'],
                )
                trainer.assert_called_once_with()
                self.assertIs(sys.argv, original)
            finally:
                sys.argv = original


if __name__ == '__main__':
    unittest.main()
