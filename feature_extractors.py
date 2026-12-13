"""Reusable feature extractors shared by value-based and policy-based agents.

The sequential modules intentionally keep their historical child ordering. This
allows the DQN wrappers to retain their existing state-dict key layout.
"""

from torch import nn


FRAME_SIZE = 84
FRAME_STACK_SIZE = 4
RGB_CHANNELS = 3
FRAME_SHAPE = (RGB_CHANNELS, FRAME_SIZE, FRAME_SIZE)
OBSERVATION_SHAPE = (FRAME_STACK_SIZE, *FRAME_SHAPE)


class MLPFeatureExtractor(nn.Sequential):
    """Two-layer MLP trunk, optionally followed by an output projection.

    Without output_size, the module returns hidden features for separate actor
    and critic heads. With output_size, it also provides the existing DQN Q head.
    """

    def __init__(self, observation_size, hidden_size=128, output_size=None):
        if observation_size <= 0 or hidden_size <= 0:
            raise ValueError("observation_size and hidden_size must be positive")
        if output_size is not None and output_size <= 0:
            raise ValueError("output_size must be positive")

        layers = [
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        ]
        if output_size is not None:
            layers.append(nn.Linear(hidden_size, output_size))
        super().__init__(*layers)
        self.feature_size = hidden_size
        self.output_size = output_size if output_size is not None else hidden_size


class PixelCNNFeatureExtractor(nn.Sequential):
    """CNN encoder for four stacked 84x84 RGB observations.

    Accepts raw frame stacks shaped (batch, 4, 3, 84, 84) and returns a
    3136-dimensional feature vector. Scaling and reshaping live here so future
    Actor-Critic models can reuse the same observation preprocessing.
    """

    output_size = 64 * 7 * 7

    def __init__(self):
        super().__init__(
            nn.Conv2d(FRAME_STACK_SIZE * RGB_CHANNELS, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

    def forward(self, frames):
        if frames.ndim != 5 or tuple(frames.shape[1:]) != OBSERVATION_SHAPE:
            raise ValueError(
                f"Observations must have shape (batch, {OBSERVATION_SHAPE})"
            )
        frames = frames.float().div(255.0).reshape(
            frames.shape[0],
            FRAME_STACK_SIZE * RGB_CHANNELS,
            FRAME_SIZE,
            FRAME_SIZE,
        )
        return super().forward(frames)
