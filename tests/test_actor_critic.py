import unittest

import torch
from torch.distributions import Categorical

from actor_critic import ActorCriticNetwork
from feature_extractors import OBSERVATION_SHAPE


class ActorCriticNetworkTests(unittest.TestCase):
    def test_mlp_actor_critic_returns_logits_and_scalar_values(self):
        network = ActorCriticNetwork(
            architecture="mlp",
            observation_size=375,
            action_count=6,
            hidden_size=64,
        )
        logits, values = network(torch.randn(5, 375))
        self.assertEqual(tuple(logits.shape), (5, 6))
        self.assertEqual(tuple(values.shape), (5,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(values).all())

    def test_cnn_actor_critic_accepts_pixel_frame_batches(self):
        network = ActorCriticNetwork(architecture="cnn", action_count=6)
        observations = torch.randint(
            0, 256, (2, *OBSERVATION_SHAPE), dtype=torch.uint8
        )
        logits, values = network(observations)
        self.assertEqual(tuple(logits.shape), (2, 6))
        self.assertEqual(tuple(values.shape), (2,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(values).all())
        self.assertEqual(network.shared[0].out_features, 512)

    def test_policy_logits_define_valid_categorical_distribution(self):
        network = ActorCriticNetwork(
            architecture="mlp", observation_size=12, action_count=4
        )
        logits, _ = network(torch.randn(3, 12))
        distribution = Categorical(logits=logits)
        actions = distribution.sample()
        log_probabilities = distribution.log_prob(actions)
        self.assertEqual(tuple(actions.shape), (3,))
        self.assertEqual(tuple(log_probabilities.shape), (3,))
        self.assertTrue(torch.isfinite(log_probabilities).all())

    def test_both_heads_backpropagate_through_shared_features(self):
        network = ActorCriticNetwork(
            architecture="mlp", observation_size=12, action_count=4
        )
        logits, values = network(torch.randn(3, 12))
        loss = logits.square().mean() + values.square().mean()
        loss.backward()
        self.assertIsNotNone(network.features[0].weight.grad)
        self.assertIsNotNone(network.policy_head.weight.grad)
        self.assertIsNotNone(network.value_head.weight.grad)

    def test_rejects_unknown_architecture(self):
        with self.assertRaisesRegex(ValueError, "architecture must be"):
            ActorCriticNetwork("transformer", action_count=4)

    def test_mlp_requires_observation_size(self):
        with self.assertRaisesRegex(ValueError, "observation_size must be"):
            ActorCriticNetwork("mlp", action_count=4)

    def test_rejects_non_positive_action_count(self):
        with self.assertRaisesRegex(ValueError, "action_count must be positive"):
            ActorCriticNetwork("mlp", observation_size=12, action_count=0)


if __name__ == "__main__":
    unittest.main()
