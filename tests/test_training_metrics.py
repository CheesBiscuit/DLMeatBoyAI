import csv
import tempfile
import unittest
from pathlib import Path

from train_dqn import (
    CSV_FIELDS,
    read_statistics,
    save_training_plot,
    write_episode,
)


class TrainingMetricsTests(unittest.TestCase):
    def test_completion_times_round_trip_and_old_logs_remain_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episodes.csv'
            write_episode(
                path,
                {
                    'episode': 1,
                    'episode_reward': 12.5,
                    'episode_length': 90,
                    'completion_time_seconds': 1.5,
                    'success': 1,
                    'epsilon': 0.5,
                    'average_loss': 0.2,
                    'minimum_distance_to_goal': 0.0,
                    'ppo_policy_loss': -0.15,
                    'ppo_value_loss': 0.8,
                    'ppo_entropy': 1.2,
                    'ppo_approximate_kl': 0.01,
                    'ppo_approximate_kl_max': 0.03,
                    'ppo_clip_fraction': 0.12,
                    'ppo_epochs_completed': 3,
                    'ppo_kl_early_stopped': 1,
                    'ppo_optimizer_updates': 9,
                },
                append=False,
            )
            write_episode(
                path,
                {
                    'episode': 2,
                    'episode_reward': -1.0,
                    'episode_length': 30,
                    'completion_time_seconds': None,
                    'success': 0,
                    'epsilon': 0.4,
                    'average_loss': 0.1,
                    'minimum_distance_to_goal': 20.0,
                },
            )
            rows = read_statistics(path)
            self.assertEqual(rows[0]['completion_time_seconds'], 1.5)
            self.assertEqual(rows[0]['ppo_policy_loss'], -0.15)
            self.assertEqual(rows[0]['ppo_kl_early_stopped'], 1)
            self.assertEqual(rows[0]['ppo_optimizer_updates'], 9)
            self.assertIsNone(rows[1]['completion_time_seconds'])
            self.assertEqual(rows[1]['ppo_optimizer_updates'], 0)
            plot_path = Path(directory) / 'training_metrics.png'
            save_training_plot(rows, plot_path)
            self.assertTrue(plot_path.is_file())

            with path.open(newline='', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, list(CSV_FIELDS))

            legacy_path = Path(directory) / 'legacy.csv'
            legacy_path.write_text(
                'episode,episode_reward,episode_length,success,epsilon,'
                'average_loss,minimum_distance_to_goal\n'
                '1,12.5,90,1,0.5,0.2,0.0\n',
                encoding='utf-8',
            )
            legacy_rows = read_statistics(legacy_path)
            self.assertIsNone(legacy_rows[0]['completion_time_seconds'])


if __name__ == '__main__':
    unittest.main()
