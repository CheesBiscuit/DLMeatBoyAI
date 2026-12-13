"""Shared actor-critic networks for PPO across vector and pixel observations."""

from torch import nn

from feature_extractors import MLPFeatureExtractor, PixelCNNFeatureExtractor


class ActorCriticNetwork(nn.Module):
    """Actor-critic model with selectable MLP or CNN feature extraction.

    The forward pass returns action logits and state values. Logits are
    intentionally unnormalized: callers can construct a Categorical
    distribution directly from them.

    MLP observations are batches shaped (batch, observation_size).
    CNN observations are batches shaped (batch, 4, 3, 84, 84); preprocessing
    is handled by the shared pixel encoder.
    """

    def __init__(
        self,
        architecture,
        action_count,
        observation_size=None,
        hidden_size=128,
        cnn_hidden_size=512,
    ):
        super().__init__()
        architecture = str(architecture).lower()
        if architecture not in ("mlp", "cnn"):
            raise ValueError("architecture must be either 'mlp' or 'cnn'")
        if action_count <= 0:
            raise ValueError("action_count must be positive")
        if hidden_size <= 0 or cnn_hidden_size <= 0:
            raise ValueError("hidden sizes must be positive")

        self.architecture = architecture
        self.action_count = int(action_count)

        if architecture == "mlp":
            if observation_size is None or observation_size <= 0:
                raise ValueError(
                    "observation_size must be positive for the MLP architecture"
                )
            self.features = MLPFeatureExtractor(
                observation_size=int(observation_size),
                hidden_size=int(hidden_size),
            )
            shared_size = self.features.feature_size
            self.shared = nn.Identity()
        else:
            self.features = PixelCNNFeatureExtractor()
            # Match the existing pixel-PPO prototype's 512-unit shared layer
            # while reusing the DQN convolutional encoder.
            shared_size = int(cnn_hidden_size)
            self.shared = nn.Sequential(
                nn.Linear(self.features.output_size, shared_size),
                nn.ReLU(),
            )

        self.policy_head = nn.Linear(shared_size, self.action_count)
        self.value_head = nn.Linear(shared_size, 1)

    def forward(self, observations):
        features = self.shared(self.features(observations))
        action_logits = self.policy_head(features)
        state_values = self.value_head(features).squeeze(-1)
        return action_logits, state_values
