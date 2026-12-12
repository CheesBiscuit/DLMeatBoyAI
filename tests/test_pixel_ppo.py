import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

import numpy as np
import torch

from pixel_dqn import OBSERVATION_SHAPE, PixelQNetwork
from pixel_cnn import PixelCNNEncoder
from pixel_ppo import (
    PixelActorCritic,
    PixelPPOAgent,
    PixelPPOConfig,
    PixelRolloutBuffer,
)
from pixel_ppo_evaluation import evaluate_policy
from train_pixel_ppo import (
    find_latest_resume_checkpoint,
    has_reached_environment_step_limit,
)
from smb_env import SMBEnv


class FakeEvaluationEnv:
    metadata = {'render_fps': 60}

    def __init__(self):
        self.seeds = []

    def reset(self, seed):
        self.seeds.append(seed)

    def get_frame(self, size):
        return np.zeros((size[0], size[1], 3), dtype=np.uint8)

    def step(self, action):
        return None, 2.0, True, False, {
            'episode_length': 3,
            'success': True,
        }


class FakeEvaluationAgent:
    def __init__(self):
        self.deterministic_modes = []

    def act(self, state, deterministic):
        self.deterministic_modes.append(deterministic)
        return 0, 0.0, 0.0


class PixelPPOTests(unittest.TestCase):
    def test_frame_resize_preserves_aspect_ratio_with_padding(self):
        env = SMBEnv(level=2)
        try:
            frame = env.get_frame((84, 84))
            self.assertEqual(frame.shape, (84, 84, 3))
            self.assertEqual(frame.dtype, np.uint8)
            # The source surface is 700x468. Contain-fit into 84x84
            # yields 84x56 with 14-pixel top and bottom letterboxing.
            self.assertTrue(np.all(frame[:14] == 0))
            self.assertTrue(np.all(frame[70:] == 0))
        finally:
            env.close()

    def test_auto_resume_finds_newest_run_and_can_filter_level(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_run = root / 'level_2' / 'run_old' / 'latest.pt'
            new_run = root / 'level_2' / 'run_new' / 'latest.pt'
            other_level = root / 'level_1' / 'latest.pt'
            for path in (old_run, new_run, other_level):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'checkpoint')
            os.utime(old_run, ns=(1_000_000_000, 1_000_000_000))
            os.utime(new_run, ns=(3_000_000_000, 3_000_000_000))
            os.utime(other_level, ns=(2_000_000_000, 2_000_000_000))

            self.assertEqual(
                find_latest_resume_checkpoint(root, level=2),
                new_run,
            )
            self.assertEqual(
                find_latest_resume_checkpoint(root),
                new_run,
            )

    def test_auto_resume_returns_none_when_no_checkpoint_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(find_latest_resume_checkpoint(directory))

    def test_environment_step_limit_is_optional_and_inclusive(self):
        self.assertFalse(has_reached_environment_step_limit(100, None))
        self.assertFalse(has_reached_environment_step_limit(99, 100))
        self.assertTrue(has_reached_environment_step_limit(100, 100))
        self.assertTrue(has_reached_environment_step_limit(101, 100))

    def test_rollout_bootstraps_truncation_and_separates_streams(self):
        config = PixelPPOConfig(gamma=1.0, gae_lambda=1.0)
        rollout = PixelRolloutBuffer(stream_count=2)
        observation = np.zeros(OBSERVATION_SHAPE, dtype=np.uint8)
        rollout.add(
            0, observation, 0, 0.0, 0.0, 1.0,
            terminated=False, truncated=True, next_value=5.0,
        )
        rollout.add(
            1, observation, 0, 0.0, 0.0, 2.0,
            terminated=True, truncated=False,
        )

        *_, returns = rollout.get_training_batch(config, torch.device('cpu'))

        torch.testing.assert_close(returns, torch.tensor([6.0, 2.0]))

    def test_gae_does_not_cross_terminated_episodes_in_one_stream(self):
        config = PixelPPOConfig(gamma=1.0, gae_lambda=1.0)
        rollout = PixelRolloutBuffer(stream_count=1)
        observation = np.zeros(OBSERVATION_SHAPE, dtype=np.uint8)
        first_transition = rollout.add(
            0, observation, 0, 0.0, 1.0, 1.0,
            terminated=False, truncated=False,
        )
        rollout.set_next_value(0, first_transition, 2.0)
        rollout.add(
            0, observation, 0, 0.0, 2.0, 1.0,
            terminated=True, truncated=False,
        )

        *_, returns = rollout.get_training_batch(config, torch.device('cpu'))

        torch.testing.assert_close(returns, torch.tensor([2.0, 1.0]))

    def test_update_and_checkpoint_round_trip(self):
        config = PixelPPOConfig(
            episodes=1,
            max_episode_steps=2,
            rollout_steps=2,
            ppo_epochs=1,
            minibatch_size=2,
        )
        agent = PixelPPOAgent(action_count=2, config=config, device='cpu')
        rollout = PixelRolloutBuffer(stream_count=1)
        observation = np.zeros(OBSERVATION_SHAPE, dtype=np.uint8)
        for _ in range(2):
            action, log_probability, value = agent.act(observation)
            rollout.add(
                0, observation, action, log_probability, value, 1.0,
                terminated=True, truncated=False,
            )
        metrics = agent.update(rollout)
        self.assertTrue(np.isfinite(metrics['loss']))
        self.assertTrue(np.isfinite(metrics['approximate_kl']))
        self.assertGreaterEqual(metrics['clip_fraction'], 0.0)
        self.assertLessEqual(metrics['clip_fraction'], 1.0)
        self.assertGreaterEqual(metrics['epochs_completed'], 1)
        self.assertGreater(agent.training_steps, 0)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'latest.pt'
            agent.save_checkpoint(checkpoint_path, episode=1)
            restored = PixelPPOAgent(
                action_count=2, config=config, device='cpu'
            )
            checkpoint = restored.load_checkpoint(checkpoint_path)
            self.assertEqual(checkpoint['episode'], 1)
            self.assertEqual(restored.training_steps, agent.training_steps)
            for expected, actual in zip(
                agent.network.parameters(), restored.network.parameters()
            ):
                torch.testing.assert_close(actual, expected)

    def test_update_stops_when_policy_exceeds_target_kl(self):
        config = PixelPPOConfig(
            episodes=1,
            max_episode_steps=2,
            rollout_steps=8,
            ppo_epochs=4,
            minibatch_size=1,
            target_kl=1e-12,
        )
        agent = PixelPPOAgent(action_count=2, config=config, device='cpu')
        rollout = PixelRolloutBuffer(stream_count=1)
        observation = np.zeros(OBSERVATION_SHAPE, dtype=np.uint8)
        for reward in range(8):
            action, log_probability, value = agent.act(observation)
            rollout.add(
                0, observation, action, log_probability, value, float(reward),
                terminated=True, truncated=False,
            )

        metrics = agent.update(rollout)

        self.assertTrue(metrics['kl_early_stopped'])
        self.assertLess(agent.training_steps, config.ppo_epochs * 8)
        self.assertGreaterEqual(metrics['approximate_kl'], 0.0)

    def test_checkpoint_restores_saved_ppo_configuration(self):
        config = PixelPPOConfig(
            rollout_steps=256,
            ppo_epochs=6,
            minibatch_size=32,
            learning_rate=0.0003,
            entropy_coefficient=0.02,
            target_kl=0.015,
        )
        agent = PixelPPOAgent(action_count=2, config=config, device='cpu')
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'latest.pt'
            agent.save_checkpoint(checkpoint_path, episode=1)
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            restored = PixelPPOAgent(
                action_count=2,
                config=PixelPPOConfig(**checkpoint['config']),
                device='cpu',
            )
            restored.load_checkpoint(checkpoint_path)
            self.assertEqual(restored.config.rollout_steps, 256)
            self.assertEqual(restored.config.ppo_epochs, 6)
            self.assertEqual(restored.config.entropy_coefficient, 0.02)
            self.assertEqual(restored.config.target_kl, 0.015)
            self.assertAlmostEqual(
                restored.optimizer.param_groups[0]['lr'], 0.0003
            )

    def test_checkpoint_rejects_a_different_level(self):
        config = PixelPPOConfig(level=1)
        agent = PixelPPOAgent(action_count=2, config=config, device='cpu')
        other_level_agent = PixelPPOAgent(
            action_count=2,
            config=PixelPPOConfig(level=2),
            device='cpu',
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'latest.pt'
            agent.save_checkpoint(checkpoint_path, episode=1)
            with self.assertRaisesRegex(ValueError, 'does not match configured level'):
                other_level_agent.load_checkpoint(checkpoint_path)

    def test_inference_checkpoint_loads_across_levels_but_resume_does_not(self):
        source = PixelPPOAgent(
            action_count=2,
            config=PixelPPOConfig(level=1),
            device='cpu',
        )
        target = PixelPPOAgent(
            action_count=2,
            config=PixelPPOConfig(level=2),
            device='cpu',
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'latest.pt'
            source.save_checkpoint(checkpoint_path, episode=1)
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            target.load_inference_checkpoint(checkpoint)
            with self.assertRaisesRegex(ValueError, 'does not match configured level'):
                target.load_checkpoint(checkpoint_path)
            policy_path = Path(directory) / 'best_sampled.pt'
            source.save_policy_checkpoint(
                policy_path,
                episode=1,
                validation_metrics={'policy_mode': 'sampled'},
            )
            target.load_policy_checkpoint(
                torch.load(policy_path, map_location='cpu')
            )
            for expected, actual in zip(
                source.network.parameters(), target.network.parameters()
            ):
                torch.testing.assert_close(actual, expected)

    def test_pixel_dqn_cnn_initializes_ppo_policy(self):
        teacher = PixelQNetwork(action_count=6)
        checkpoint = {
            'model_type': 'pixel_dqn',
            'checkpoint_type': 'policy',
            'color_mode': 'rgb',
            'observation_mode': 'semantic_rgb_mask_v1',
            'online_network': teacher.state_dict(),
            'episode': 600,
            'config': {'level': 1},
            'action_count': 6,
        }
        agent = PixelPPOAgent(
            action_count=6,
            config=PixelPPOConfig(level=1),
            device='cpu',
        )

        transfer = agent.initialize_from_dqn_checkpoint(checkpoint)

        self.assertEqual(transfer['episode'], 600)
        self.assertEqual(transfer['level'], 1)
        torch.testing.assert_close(
            agent.network.features[0].weight,
            teacher.features[0].weight,
        )
        torch.testing.assert_close(
            agent.network.shared[0].weight,
            teacher.head[0].weight,
        )
        torch.testing.assert_close(
            agent.network.policy_head.weight,
            teacher.head[2].weight,
        )
        torch.testing.assert_close(
            agent.network.value_head.weight,
            torch.zeros_like(agent.network.value_head.weight),
        )

    def test_dqn_and_ppo_use_the_same_checkpoint_compatible_encoder(self):
        dqn = PixelQNetwork(action_count=6)
        ppo = PixelActorCritic(action_count=6)

        self.assertIsInstance(dqn.features, PixelCNNEncoder)
        self.assertIsInstance(ppo.features, PixelCNNEncoder)
        self.assertEqual(
            list(dqn.features.state_dict()),
            list(ppo.features.state_dict()),
        )
        self.assertEqual(
            tuple(dqn(torch.zeros(1, *OBSERVATION_SHAPE)).shape),
            (1, 6),
        )
        logits, values = ppo(torch.zeros(1, *OBSERVATION_SHAPE))
        self.assertEqual(tuple(logits.shape), (1, 6))
        self.assertEqual(tuple(values.shape), (1,))

    def test_sampled_validation_is_reproducible_without_advancing_training_rng(self):
        agent = FakeEvaluationAgent()
        env = FakeEvaluationEnv()
        rng_state = torch.get_rng_state()

        result = evaluate_policy(
            agent,
            env,
            episodes=2,
            seed=123,
            deterministic=False,
        )

        torch.testing.assert_close(torch.get_rng_state(), rng_state)
        self.assertEqual(env.seeds, [123, 124])
        self.assertEqual(agent.deterministic_modes, [False, False])
        self.assertEqual(result['successes'], 2)
        self.assertEqual(result['success_rate'], 1.0)
        self.assertEqual(result['average_reward'], 2.0)
        self.assertEqual(result['average_completion_time_seconds'], 0.05)


if __name__ == '__main__':
    unittest.main()
