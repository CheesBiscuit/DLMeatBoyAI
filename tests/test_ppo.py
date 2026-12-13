import unittest

import numpy as np
import torch

from ppo_agent import PPOAgent, RolloutBuffer
from ppo_config import PPOConfig


class RolloutBufferTests(unittest.TestCase):
    def setUp(self):
        self.config = PPOConfig(gamma=0.9, gae_lambda=0.8)

    def test_terminal_transition_does_not_bootstrap(self):
        buffer = RolloutBuffer()
        buffer.add(0, np.array([1.0]), 0, -0.1, 2.0, 1.0, True, False, next_value=99.0)
        batch = buffer.get_training_batch(self.config, "cpu")
        self.assertAlmostEqual(float(batch[4][0]), 1.0, places=5)

    def test_truncation_bootstraps_but_stops_gae_across_episode(self):
        buffer = RolloutBuffer()
        buffer.add(0, np.array([1.0]), 0, 0.0, 2.0, 1.0, False, True, next_value=3.0)
        batch = buffer.get_training_batch(self.config, "cpu")
        self.assertAlmostEqual(float(batch[4][0]), 3.7, places=5)

    def test_truncation_requires_bootstrap(self):
        buffer = RolloutBuffer()
        with self.assertRaises(ValueError):
            buffer.add(0, np.array([1.0]), 0, 0.0, 0.0, 1.0, False, True)

    def test_open_stream_requires_final_bootstrap(self):
        buffer = RolloutBuffer()
        buffer.add(0, np.array([1.0]), 0, 0.0, 0.0, 1.0, False, False)
        with self.assertRaises(ValueError):
            buffer.get_training_batch(self.config, "cpu")
        buffer.finish_stream(0, 2.0)
        self.assertEqual(len(buffer.get_training_batch(self.config, "cpu")[1]), 1)

    def test_streams_do_not_mix_gae(self):
        buffer = RolloutBuffer(stream_count=2)
        buffer.add(0, np.array([0.0]), 0, 0.0, 0.0, 1.0, True, False)
        buffer.add(1, np.array([1.0]), 0, 0.0, 0.0, 5.0, True, False)
        batch = buffer.get_training_batch(self.config, "cpu")
        self.assertEqual(sorted(batch[4].tolist()), [1.0, 5.0])


class PPOAgentTests(unittest.TestCase):
    def test_mlp_agent_samples_and_updates(self):
        config = PPOConfig(ppo_epochs=2, minibatch_size=4, target_kl=None)
        agent = PPOAgent("mlp", 3, observation_size=5, config=config, device="cpu")
        buffer = RolloutBuffer()
        for index in range(8):
            obs = np.full(5, index / 8, dtype=np.float32)
            action, log_prob, value = agent.act(obs)
            terminal = index == 7
            buffer.add(0, obs, action, log_prob, value, 0.5, terminal, False,
                       next_value=0.0 if terminal else value)
        action, log_prob, value = agent.act(np.zeros(5, dtype=np.float32))
        self.assertIn(action, range(3))
        self.assertTrue(np.isfinite([log_prob, value]).all())
        metrics = agent.update(buffer)
        self.assertEqual(metrics["optimizer_updates"], 4)
        self.assertTrue(np.isfinite(metrics["loss"]))

    def test_kl_safeguard_can_skip_first_minibatch_without_crashing(self):
        config = PPOConfig(
            ppo_epochs=2, minibatch_size=2, target_kl=1e-8
        )
        agent = PPOAgent("mlp", 2, observation_size=3, config=config, device="cpu")
        buffer = RolloutBuffer()
        for index in range(2):
            observation = np.full(3, index, dtype=np.float32)
            action, log_probability, value = agent.act(observation)
            buffer.add(
                0, observation, action, log_probability - 10.0, value,
                0.1, index == 1, False, next_value=0.0 if index == 1 else value,
            )
        metrics = agent.update(buffer)
        self.assertTrue(metrics["kl_early_stopped"])
        self.assertEqual(metrics["optimizer_updates"], 0)
        self.assertTrue(np.isfinite(metrics["approximate_kl"]))
        self.assertEqual(agent.training_steps, 0)

    def test_cnn_agent_samples_and_updates(self):
        config = PPOConfig(ppo_epochs=1, minibatch_size=2, target_kl=None)
        agent = PPOAgent("cnn", 3, config=config, device="cpu")
        buffer = RolloutBuffer()
        for index in range(2):
            obs = np.zeros((4, 3, 84, 84), dtype=np.uint8)
            action, log_prob, value = agent.act(obs)
            terminal = index == 1
            buffer.add(0, obs, action, log_prob, value, 0.1, terminal, False,
                       next_value=0.0 if terminal else value)
        metrics = agent.update(buffer)
        self.assertEqual(metrics["optimizer_updates"], 1)

    def test_policy_checkpoint_round_trip(self):
        import tempfile
        from pathlib import Path
        config = PPOConfig()
        source = PPOAgent("mlp", 3, observation_size=5, config=config, device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            source.save_policy_checkpoint(path, 4, {"success_rate": 0.5})
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            target = PPOAgent("mlp", 3, observation_size=5, config=config, device="cpu")
            target.load_policy_checkpoint(checkpoint)
            for key, value in source.network.state_dict().items():
                self.assertTrue(torch.equal(value, target.network.state_dict()[key]))

    def test_rejects_checkpoint_architecture_mismatch(self):
        agent = PPOAgent("mlp", 2, observation_size=4, device="cpu")
        checkpoint = {"architecture": "cnn", "action_count": 2, "network": {}}
        with self.assertRaises(ValueError):
            agent.load_state_dict(checkpoint)


if __name__ == "__main__":
    unittest.main()
