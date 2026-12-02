import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

import numpy as np
import torch

from checkpoint_utils import replace_with_retry
from dqn_config import DQNConfig
from pixel_dqn import (
    FRAME_SHAPE,
    FRAME_SIZE,
    FRAME_STACK_SIZE,
    OBSERVATION_SHAPE,
    OBSERVATION_MODE,
    PixelDQNAgent,
    PixelFrameStack,
    PixelQNetwork,
    PixelReplayBuffer,
    RGB_CHANNELS,
)
from smb_env import SMBEnv
from tiles import Ckpt
from train_pixel_dqn import (
    evaluate_greedy_policy,
    should_save_validated_policy,
)


def rgb_frame(value):
    return np.full(FRAME_SHAPE, value, dtype=np.uint8)


def frame_stack(values):
    return np.stack([rgb_frame(value) for value in values])


class PixelDQNTests(unittest.TestCase):
    def test_checkpoint_replace_retries_transient_permission_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'checkpoint.tmp'
            destination = Path(directory) / 'latest.pt'
            source.write_text('new checkpoint', encoding='utf-8')
            destination.write_text('old checkpoint', encoding='utf-8')
            original_replace = os.replace
            attempts = 0

            def replace_with_transient_lock(src, dst):
                nonlocal attempts
                attempts += 1
                if attempts < 3:
                    raise PermissionError("checkpoint is temporarily locked")
                original_replace(src, dst)

            with patch(
                'checkpoint_utils.os.replace',
                side_effect=replace_with_transient_lock,
            ), patch('checkpoint_utils.time.sleep') as sleep:
                replace_with_retry(source, destination)

            self.assertEqual(attempts, 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(
                destination.read_text(encoding='utf-8'), 'new checkpoint'
            )
            self.assertFalse(source.exists())

    def test_checkpoint_replace_surfaces_persistent_permission_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'checkpoint.tmp'
            destination = Path(directory) / 'latest.pt'
            source.write_text('new checkpoint', encoding='utf-8')
            destination.write_text('old checkpoint', encoding='utf-8')
            with patch(
                'checkpoint_utils.os.replace',
                side_effect=PermissionError("checkpoint remains locked"),
            ), patch('checkpoint_utils.time.sleep'):
                with self.assertRaisesRegex(
                    PermissionError, 'after 6 attempts'
                ):
                    replace_with_retry(source, destination)
            self.assertTrue(source.exists())
            self.assertEqual(
                destination.read_text(encoding='utf-8'), 'old checkpoint'
            )

    def test_environment_frame_capture_and_frame_stack(self):
        env = SMBEnv(level=2, max_episode_steps=5)
        try:
            env.reset()
            self.assertFalse(env.closed)
            env.level.checkpoints.add(
                Ckpt((300, 200), 10, 10, 'yellow')
            )
            frame = env.get_frame()
            self.assertEqual(
                frame.shape, (FRAME_SIZE, FRAME_SIZE, RGB_CHANNELS)
            )
            self.assertEqual(frame.dtype, np.uint8)
            palette = {
                tuple(color)
                for color in np.unique(frame.reshape(-1, RGB_CHANNELS), axis=0)
            }
            self.assertLessEqual(
                palette,
                {
                    (0, 0, 0),
                    (255, 255, 255),
                    (0, 0, 255),
                    (0, 255, 0),
                    (255, 255, 0),
                    (255, 0, 0),
                },
            )
            self.assertIn((0, 0, 0), palette)
            self.assertIn((255, 255, 255), palette)
            self.assertIn((0, 0, 255), palette)
            self.assertIn((0, 255, 0), palette)
            self.assertIn((255, 255, 0), palette)
            self.assertIn((255, 0, 0), palette)
            checkpoint_pixels = np.all(
                frame == (255, 255, 0), axis=2
            )
            self.assertGreaterEqual(int(checkpoint_pixels.sum()), 9)
            stack = PixelFrameStack(frame)
            next_frame = np.zeros_like(frame)
            next_stack = stack.append(next_frame)
            self.assertEqual(next_stack.shape, OBSERVATION_SHAPE)
            np.testing.assert_array_equal(
                next_stack[-1], np.zeros(FRAME_SHAPE, dtype=np.uint8)
            )
        finally:
            env.close()
        self.assertTrue(env.closed)

    def test_replay_reconstructs_stacks_without_crossing_episode_boundaries(self):
        replay = PixelReplayBuffer(capacity=4, seed=2)
        shape = OBSERVATION_SHAPE
        first_state = np.full(shape, 1, dtype=np.uint8)
        second_state = frame_stack((1, 1, 1, 2))
        third_state = frame_stack((1, 1, 2, 3))
        replay.start_episode()
        replay.add(first_state, 0, 1.0, second_state, False)
        replay.add(second_state, 1, 2.0, third_state, False)

        new_episode_state = np.full(shape, 9, dtype=np.uint8)
        replay.start_episode()
        replay.add(
            new_episode_state,
            2,
            3.0,
            np.full(shape, 10, dtype=np.uint8),
            False,
        )

        states, actions, _, next_states, _ = replay.sample(3)
        sampled = {
            int(action): (state, next_state)
            for action, state, next_state in zip(actions, states, next_states)
        }
        np.testing.assert_array_equal(sampled[0][0], first_state)
        np.testing.assert_array_equal(sampled[0][1], second_state)
        np.testing.assert_array_equal(sampled[1][0], second_state)
        np.testing.assert_array_equal(sampled[1][1], third_state)
        np.testing.assert_array_equal(sampled[2][0], new_episode_state)
        np.testing.assert_array_equal(
            sampled[2][1],
            frame_stack((9, 9, 9, 10)),
        )

    def test_replay_reconstructs_stacks_after_ring_buffer_wraps(self):
        replay = PixelReplayBuffer(capacity=4, seed=3)
        for value in range(1, 6):
            state = np.full(
                OBSERVATION_SHAPE, value, dtype=np.uint8
            )
            next_state = np.full_like(state, value + 1)
            replay.add(state, value, 0.0, next_state, False)

        states, actions, _, _, _ = replay.sample(4)
        sampled = {int(action): state for action, state in zip(actions, states)}
        expected = frame_stack((2, 2, 2, 3))
        np.testing.assert_array_equal(sampled[3], expected)

    def test_interleaved_agents_keep_independent_frame_histories(self):
        replay = PixelReplayBuffer(capacity=8, seed=4)

        def stack(values):
            return frame_stack(values)

        replay.start_episode(0)
        replay.start_episode(1)
        replay.add(
            stack((1, 1, 1, 1)),
            0,
            0.0,
            stack((1, 1, 1, 2)),
            False,
            stream_id=0,
        )
        replay.add(
            stack((10, 10, 10, 10)),
            1,
            0.0,
            stack((10, 10, 10, 11)),
            False,
            stream_id=1,
        )
        replay.add(
            stack((1, 1, 1, 2)),
            2,
            0.0,
            stack((1, 1, 2, 3)),
            False,
            stream_id=0,
        )
        replay.add(
            stack((10, 10, 10, 11)),
            3,
            0.0,
            stack((10, 10, 11, 12)),
            False,
            stream_id=1,
        )

        states, actions, _, next_states, _ = replay.sample(4)
        sampled = {
            int(action): (state, next_state)
            for action, state, next_state in zip(actions, states, next_states)
        }
        np.testing.assert_array_equal(sampled[2][0], stack((1, 1, 1, 2)))
        np.testing.assert_array_equal(sampled[2][1], stack((1, 1, 2, 3)))
        np.testing.assert_array_equal(sampled[3][0], stack((10, 10, 10, 11)))
        np.testing.assert_array_equal(sampled[3][1], stack((10, 10, 11, 12)))

    def test_interleaved_frame_histories_survive_replay_checkpoint(self):
        replay = PixelReplayBuffer(capacity=8, seed=4)
        observation_a = frame_stack((1, 1, 1, 1))
        observation_b = frame_stack((10, 10, 10, 10))
        replay.start_episode(0)
        replay.start_episode(1)
        replay.add(
            observation_a, 0, 0.0, observation_a, False, stream_id=0
        )
        replay.add(
            observation_b, 1, 0.0, observation_b, False, stream_id=1
        )
        restored = PixelReplayBuffer(capacity=8, seed=4)
        restored.load_state_dict(replay.state_dict())

        next_a = observation_a.copy()
        next_a[-1].fill(2)
        next_b = observation_b.copy()
        next_b[-1].fill(11)
        restored.add(
            observation_a, 2, 0.0, next_a, False, stream_id=0
        )
        restored.add(
            observation_b, 3, 0.0, next_b, False, stream_id=1
        )
        states, actions, _, _, _ = restored.sample(4)
        sampled = {
            int(action): state for action, state in zip(actions, states)
        }
        np.testing.assert_array_equal(
            sampled[2][-2:],
            np.stack((observation_a[-1], observation_a[-1])),
        )
        np.testing.assert_array_equal(
            sampled[3][-2:],
            np.stack((observation_b[-1], observation_b[-1])),
        )

    def test_pixel_network_and_agent_train_on_frame_batches(self):
        network = PixelQNetwork(action_count=6)
        output = network(torch.zeros(2, *OBSERVATION_SHAPE))
        self.assertEqual(tuple(output.shape), (2, 6))
        self.assertEqual(
            network.features[0].in_channels, FRAME_STACK_SIZE * RGB_CHANNELS
        )

        config = DQNConfig(
            replay_capacity=4,
            batch_size=2,
            learning_starts=0,
            target_update_interval=1,
        )
        agent = PixelDQNAgent(action_count=6, config=config, device='cpu')
        observation = np.zeros(OBSERVATION_SHAPE, dtype=np.uint8)
        agent.replay_buffer.start_episode()
        for action in range(2):
            agent.remember(observation, action, 1.0, observation, False)
        self.assertTrue(np.isfinite(agent.train_step()))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'pixel.pt'
            agent.save_checkpoint(checkpoint_path, episode=1)
            restored_agent = PixelDQNAgent(
                action_count=6, config=config, device='cpu'
            )
            checkpoint = restored_agent.load_checkpoint(checkpoint_path)
            self.assertEqual(checkpoint['model_type'], 'pixel_dqn')
            self.assertEqual(checkpoint['color_mode'], 'rgb')
            self.assertEqual(checkpoint['observation_mode'], OBSERVATION_MODE)
            self.assertEqual(len(restored_agent.replay_buffer), 2)

    def test_policy_checkpoint_round_trip_and_resume_rejection(self):
        config = DQNConfig(
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
        )
        agent = PixelDQNAgent(6, config, device='cpu')
        validation = {
            'episodes': 10,
            'successes': 9,
            'success_rate': 0.9,
            'average_completion_time_seconds': 4.0,
            'minimum_success_rate': 0.9,
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'best.pt'
            agent.save_policy_checkpoint(checkpoint_path, 100, validation)
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            restored = PixelDQNAgent(6, config, device='cpu')
            restored.load_policy_checkpoint(checkpoint)

            self.assertEqual(restored.epsilon, 0.0)
            self.assertEqual(checkpoint['checkpoint_type'], 'policy')
            self.assertEqual(checkpoint['validation'], validation)
            for actual, expected in zip(
                restored.online_network.parameters(),
                agent.online_network.parameters(),
            ):
                self.assertTrue(torch.equal(actual, expected))
            with self.assertRaisesRegex(ValueError, 'inference-only'):
                restored.load_checkpoint(checkpoint_path)

    def test_greedy_validation_reports_successes_and_uses_no_exploration(self):
        class ValidationEnv:
            metadata = {'render_fps': 60}

            def __init__(self):
                self.seeds = []

            def reset(self, seed):
                self.seeds.append(seed)
                self.current_seed = seed

            def get_frame(self, size):
                return np.zeros((size[0], size[1], RGB_CHANNELS), dtype=np.uint8)

            def step(self, action):
                return (
                    None,
                    0.0,
                    True,
                    False,
                    {
                        'success': self.current_seed == 102,
                        'episode_length': 60,
                    },
                )

        class ValidationAgent:
            def __init__(self):
                self.exploration_flags = []

            def select_action(self, state, explore=True):
                self.exploration_flags.append(explore)
                return 0

        env = ValidationEnv()
        agent = ValidationAgent()
        result = evaluate_greedy_policy(agent, env, episodes=2, seed=101)

        self.assertEqual(env.seeds, [101, 102])
        self.assertEqual(agent.exploration_flags, [False, False])
        self.assertEqual(result['successes'], 1)
        self.assertEqual(result['success_rate'], 0.5)
        self.assertEqual(result['average_completion_time_seconds'], 1.0)

    def test_only_qualifying_improved_validation_replaces_best_policy(self):
        baseline = {
            'successes': 8,
            'success_rate': 0.8,
            'average_completion_time_seconds': 4.0,
        }
        self.assertFalse(should_save_validated_policy(baseline, None, 0.9))

        qualifying = {
            'successes': 9,
            'success_rate': 0.9,
            'average_completion_time_seconds': 4.5,
        }
        self.assertTrue(
            should_save_validated_policy(qualifying, None, 0.9)
        )
        self.assertFalse(
            should_save_validated_policy(qualifying, qualifying, 0.9)
        )
        faster_tie = dict(
            qualifying, average_completion_time_seconds=4.0
        )
        self.assertTrue(
            should_save_validated_policy(faster_tie, qualifying, 0.9)
        )
        no_success = dict(qualifying, successes=0, success_rate=0.0)
        self.assertFalse(
            should_save_validated_policy(no_success, None, 0.0)
        )

    def test_grayscale_pixel_checkpoint_is_rejected_with_retraining_guidance(self):
        config = DQNConfig(
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
        )
        agent = PixelDQNAgent(6, config, device='cpu')
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'grayscale.pt'
            torch.save(
                {'model_type': 'pixel_dqn', 'config': {}},
                checkpoint_path,
            )
            with self.assertRaisesRegex(ValueError, 'grayscale.*train a new'):
                agent.load_checkpoint(checkpoint_path)

    def test_raw_rgb_checkpoint_is_rejected_after_semantic_mask_change(self):
        config = DQNConfig(
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
        )
        agent = PixelDQNAgent(6, config, device='cpu')
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'raw-rgb.pt'
            torch.save(
                {
                    'model_type': 'pixel_dqn',
                    'color_mode': 'rgb',
                    'config': {},
                },
                checkpoint_path,
            )
            with self.assertRaisesRegex(ValueError, 'raw or incompatible RGB'):
                agent.load_checkpoint(checkpoint_path)

    def test_explicit_cuda_selection_reports_cpu_only_pytorch(self):
        config = DQNConfig(replay_capacity=2, batch_size=1, learning_starts=0)
        with patch('pixel_dqn.torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA was requested'):
                PixelDQNAgent(
                    action_count=6, config=config, device='cuda'
                )

    def test_checkpoint_rejects_different_reward_scale(self):
        old_config = DQNConfig(
            reward_scale=1.0,
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
        )
        new_config = DQNConfig(
            reward_scale=0.001,
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
        )
        old_agent = PixelDQNAgent(6, old_config, device='cpu')
        new_agent = PixelDQNAgent(6, new_config, device='cpu')
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'old-rewards.pt'
            old_agent.save_checkpoint(checkpoint_path, episode=1)
            with self.assertRaisesRegex(ValueError, 'reward scale'):
                new_agent.load_checkpoint(checkpoint_path)

    def test_checkpoint_rejects_different_completion_speed_bonus(self):
        old_config = DQNConfig(
            completion_speed_bonus=1.0,
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
        )
        new_config = DQNConfig(
            completion_speed_bonus=2.0,
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
        )
        old_agent = PixelDQNAgent(6, old_config, device='cpu')
        new_agent = PixelDQNAgent(6, new_config, device='cpu')
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'old-speed-reward.pt'
            old_agent.save_checkpoint(checkpoint_path, episode=1)
            with self.assertRaisesRegex(ValueError, 'completion speed bonus'):
                new_agent.load_checkpoint(checkpoint_path)

    def test_epsilon_stays_above_floor_until_recent_progress(self):
        config = DQNConfig(
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
            epsilon_decay_steps=10,
            epsilon_progress_floor=0.3,
            epsilon_progress_window=4,
            epsilon_progress_episodes=2,
        )
        agent = PixelDQNAgent(6, config, device='cpu')
        for _ in range(10):
            agent.advance_exploration()
        self.assertAlmostEqual(agent.epsilon, 0.3)
        self.assertFalse(agent.record_episode_progress(True))
        self.assertFalse(agent.record_episode_progress(False))
        self.assertFalse(agent.epsilon_progress_unlocked)
        self.assertTrue(agent.record_episode_progress(True))
        self.assertTrue(agent.epsilon_progress_unlocked)
        self.assertAlmostEqual(agent.epsilon, 0.3)

        for _ in range(5):
            agent.advance_exploration()
        self.assertAlmostEqual(agent.epsilon, 0.175)
        for _ in range(5):
            agent.advance_exploration()
        self.assertAlmostEqual(agent.epsilon, config.minimum_epsilon)

    def test_epsilon_progress_gate_state_survives_checkpoint(self):
        config = DQNConfig(
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
            epsilon_decay_steps=10,
            epsilon_progress_window=2,
            epsilon_progress_episodes=1,
        )
        agent = PixelDQNAgent(6, config, device='cpu')
        agent.advance_exploration()
        self.assertTrue(agent.record_episode_progress(True))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'progress.pt'
            agent.save_checkpoint(checkpoint_path, episode=1)
            restored_agent = PixelDQNAgent(6, config, device='cpu')
            restored_agent.load_checkpoint(checkpoint_path)
        self.assertTrue(restored_agent.epsilon_progress_unlocked)
        self.assertEqual(restored_agent.epsilon_progress_history, [True])
        self.assertEqual(
            restored_agent.epsilon_progress_unlock_step,
            agent.epsilon_progress_unlock_step,
        )
        self.assertAlmostEqual(restored_agent.epsilon, agent.epsilon)


if __name__ == '__main__':
    unittest.main()
