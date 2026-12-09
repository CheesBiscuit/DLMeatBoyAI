import torch
from torch import nn


FRAME_SIZE = 84
FRAME_STACK_SIZE = 4
RGB_CHANNELS = 3
FRAME_SHAPE = (RGB_CHANNELS, FRAME_SIZE, FRAME_SIZE)
OBSERVATION_SHAPE = (FRAME_STACK_SIZE, *FRAME_SHAPE)
OBSERVATION_MODE = 'semantic_rgb_mask_v2'


class PixelCNNEncoder(nn.Sequential):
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

    def forward(self, observations):
        if (
            observations.ndim != len(OBSERVATION_SHAPE) + 1
            or tuple(observations.shape[1:]) != OBSERVATION_SHAPE
        ):
            raise ValueError(
                f"Observations must have shape (batch, {OBSERVATION_SHAPE})"
            )
        observations = observations.float().div(255.0).reshape(
            observations.shape[0],
            FRAME_STACK_SIZE * RGB_CHANNELS,
            FRAME_SIZE,
            FRAME_SIZE,
        )
        return super().forward(observations)
