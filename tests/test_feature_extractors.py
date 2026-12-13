import unittest

import torch
from torch import nn

from dqn_agent import QNetwork
from feature_extractors import (
    FRAME_SIZE,
    FRAME_STACK_SIZE,
    RGB_CHANNELS,
    MLPFeatureExtractor,
    PixelCNNFeatureExtractor,
)
from pixel_dqn import OBSERVATION_SHAPE, PixelQNetwork


class FeatureExtractorTests(unittest.TestCase):
    def test_mlp_encoder_returns_hidden_features(self):
        encoder = MLPFeatureExtractor(observation_size=375, hidden_size=32)
        output = encoder(torch.zeros(4, 375))
        self.assertEqual(tuple(output.shape), (4, 32))
        self.assertEqual(encoder.output_size, 32)
        self.assertEqual(encoder.feature_size, 32)

        projected = MLPFeatureExtractor(375, hidden_size=16, output_size=6)
        self.assertEqual(projected.feature_size, 16)
        self.assertEqual(projected.output_size, 6)
        self.assertEqual(tuple(projected(torch.zeros(2, 375)).shape), (2, 6))

    def test_mlp_dqn_retains_legacy_state_dict_keys_and_shapes(self):
        network = QNetwork(observation_size=375, action_count=6, hidden_size=16)
        legacy = nn.Sequential(
            nn.Linear(375, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 6),
        )
        self.assertEqual(list(network.layers.state_dict()), list(legacy.state_dict()))
        legacy.load_state_dict(network.layers.state_dict())
        observations = torch.randn(3, 375)
        torch.testing.assert_close(network(observations), legacy(observations))

    def test_pixel_cnn_encoder_returns_features_and_validates_shape(self):
        encoder = PixelCNNFeatureExtractor()
        frames = torch.zeros(2, *OBSERVATION_SHAPE, dtype=torch.uint8)
        output = encoder(frames)
        self.assertEqual(tuple(output.shape), (2, 64 * 7 * 7))
        self.assertEqual(encoder.output_size, 64 * 7 * 7)
        invalid = torch.zeros(
            2, FRAME_STACK_SIZE, RGB_CHANNELS, FRAME_SIZE, FRAME_SIZE - 1
        )
        with self.assertRaisesRegex(ValueError, "Observations must have shape"):
            encoder(invalid)

    def test_pixel_dqn_retains_legacy_state_dict_keys_and_outputs(self):
        network = PixelQNetwork(action_count=6)
        legacy_features = nn.Sequential(
            nn.Conv2d(FRAME_STACK_SIZE * RGB_CHANNELS, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        legacy_head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, 6),
        )
        legacy = nn.Module()
        legacy.features = legacy_features
        legacy.head = legacy_head
        self.assertEqual(list(network.state_dict()), list(legacy.state_dict()))
        legacy.load_state_dict(network.state_dict())

        frames = torch.randint(0, 256, (2, *OBSERVATION_SHAPE), dtype=torch.uint8)
        expected = legacy.head(
            legacy.features(
                frames.float().div(255.0).reshape(
                    frames.shape[0],
                    FRAME_STACK_SIZE * RGB_CHANNELS,
                    FRAME_SIZE,
                    FRAME_SIZE,
                )
            )
        )
        torch.testing.assert_close(network(frames), expected)


if __name__ == "__main__":
    unittest.main()
