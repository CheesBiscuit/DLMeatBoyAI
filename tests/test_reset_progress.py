import tempfile
import unittest
from pathlib import Path

from reset_progress import collect_progress_files, reset_progress_files


class ResetProgressTests(unittest.TestCase):
    def test_collects_only_selected_progress_and_preserves_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weight = root / 'weights' / 'input_hidden_1.txt'
            checkpoint = root / 'checkpoints' / 'dqn' / 'level_1' / 'latest.pt'
            log = root / 'logs' / 'dqn' / 'level_1' / 'episodes.csv'
            pixel_checkpoint = (
                root / 'checkpoints' / 'pixel_dqn' / 'level_1' / 'latest.pt'
            )
            for path in (weight, checkpoint, log, pixel_checkpoint):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('progress', encoding='utf-8')

            files = collect_progress_files(root)
            self.assertEqual(set(files), {weight, checkpoint})

            removed = reset_progress_files(files)
            self.assertEqual(set(removed), {weight, checkpoint})
            self.assertFalse(weight.exists())
            self.assertFalse(checkpoint.exists())
            self.assertTrue(log.exists())
            self.assertTrue(pixel_checkpoint.exists())

    def test_missing_progress_directories_produce_empty_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(collect_progress_files(directory), [])

    def test_refuses_linked_reset_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.mkdir(exist_ok=True)
            outside = root.parent / f'{root.name}_outside'
            outside.mkdir()
            target = root / 'weights'
            try:
                target.symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks are unavailable")
            try:
                with self.assertRaisesRegex(ValueError, 'linked reset target'):
                    collect_progress_files(root)
            finally:
                target.unlink()
                outside.rmdir()


if __name__ == '__main__':
    unittest.main()
