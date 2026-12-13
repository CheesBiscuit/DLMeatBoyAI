import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from checkpoint_utils import replace_with_retry
from dqn_config import DQNConfig
from pixel_cnn import OBSERVATION_MODE, OBSERVATION_SHAPE, PixelCNNEncoder


@dataclass
class PixelPPOConfig(DQNConfig):
    rollout_steps: int = 128
    ppo_epochs: int = 4
    minibatch_size: int = 64
    clip_epsilon: float = 0.2
    gae_lambda: float = 0.95
    value_loss_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    target_kl: float | None = 0.02

    def __post_init__(self):
        super().__post_init__()
        if self.rollout_steps <= 0 or self.ppo_epochs <= 0:
            raise ValueError("rollout_steps and ppo_epochs must be positive")
        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")
        if not 0 < self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must be between 0 and 1")
        if not 0 <= self.gae_lambda <= 1:
            raise ValueError("gae_lambda must be between 0 and 1")
        if self.value_loss_coefficient < 0 or self.entropy_coefficient < 0:
            raise ValueError("PPO loss coefficients must be non-negative")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("target_kl must be positive or None")


class PixelActorCritic(nn.Module):
    def __init__(self, action_count):
        super().__init__()
        self.features = PixelCNNEncoder()
        self.shared = nn.Sequential(
            nn.Linear(PixelCNNEncoder.output_size, 512),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(512, action_count)
        self.value_head = nn.Linear(512, 1)

        # Orthogonal initialization is a strong, well-tested PPO default.
        # A small actor-head gain starts with near-uniform action probabilities,
        # while the critic starts with a non-degenerate value estimate.
        nn.init.orthogonal_(self.shared[0].weight, gain=np.sqrt(2))
        nn.init.zeros_(self.shared[0].bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, observations):
        features = self.shared(self.features(observations))
        return self.policy_head(features), self.value_head(features).squeeze(1)


class PixelRolloutBuffer:
    def __init__(self, stream_count):
        if stream_count <= 0:
            raise ValueError("stream_count must be positive")
        self.streams = [[] for _ in range(stream_count)]

    def __len__(self):
        return sum(len(stream) for stream in self.streams)

    def add(
        self,
        stream_id,
        observation,
        action,
        log_probability,
        value,
        reward,
        terminated,
        truncated,
        next_value=None,
    ):
        observation = np.asarray(observation)
        if observation.shape != OBSERVATION_SHAPE or observation.dtype != np.uint8:
            raise ValueError(
                f"Observation must be uint8 with shape {OBSERVATION_SHAPE}"
            )
        if not 0 <= stream_id < len(self.streams):
            raise ValueError("stream_id is outside the configured stream range")
        done = bool(terminated or truncated)
        if terminated:
            next_value = 0.0
        elif truncated and next_value is None:
            raise ValueError("Truncated transitions require a bootstrap value")
        self.streams[stream_id].append(
            {
                'observation': observation.copy(),
                'action': int(action),
                'log_probability': float(log_probability),
                'value': float(value),
                'reward': float(reward),
                'terminated': bool(terminated),
                'done': done,
                'next_value': (
                    None if next_value is None else float(next_value)
                ),
            }
        )
        return len(self.streams[stream_id]) - 1

    def set_next_value(self, stream_id, transition_index, value):
        transition = self.streams[stream_id][transition_index]
        if transition['done']:
            raise ValueError("Cannot replace the bootstrap value of a finished transition")
        transition['next_value'] = float(value)

    def finish_stream(self, stream_id, bootstrap_value):
        stream = self.streams[stream_id]
        if stream and stream[-1]['next_value'] is None:
            if stream[-1]['done']:
                raise ValueError("Finished transition has no bootstrap value")
            stream[-1]['next_value'] = float(bootstrap_value)

    def get_training_batch(self, config, device):
        observations = []
        actions = []
        old_log_probabilities = []
        advantages = []
        returns = []

        for stream in self.streams:
            stream_advantages = [0.0] * len(stream)
            advantage = 0.0
            for index in range(len(stream) - 1, -1, -1):
                transition = stream[index]
                if transition['next_value'] is None:
                    raise ValueError(
                        "Rollout stream must be finished with a bootstrap value"
                    )
                continuation = 0.0 if transition['done'] else 1.0
                delta = (
                    transition['reward']
                    + config.gamma
                    * (1.0 - float(transition['terminated']))
                    * transition['next_value']
                    - transition['value']
                )
                advantage = (
                    delta
                    + config.gamma
                    * config.gae_lambda
                    * continuation
                    * advantage
                )
                stream_advantages[index] = advantage

            for transition, item_advantage in zip(stream, stream_advantages):
                observations.append(transition['observation'])
                actions.append(transition['action'])
                old_log_probabilities.append(transition['log_probability'])
                advantages.append(item_advantage)
                returns.append(item_advantage + transition['value'])

        if not observations:
            raise ValueError("Cannot create a PPO batch from an empty rollout")
        advantages_tensor = torch.as_tensor(
            np.asarray(advantages, dtype=np.float32), device=device
        )
        advantages_tensor = (
            advantages_tensor - advantages_tensor.mean()
        ) / (advantages_tensor.std(unbiased=False) + 1e-8)
        return (
            torch.as_tensor(np.stack(observations), device=device),
            torch.as_tensor(actions, dtype=torch.long, device=device),
            torch.as_tensor(
                old_log_probabilities, dtype=torch.float32, device=device
            ),
            advantages_tensor,
            torch.as_tensor(returns, dtype=torch.float32, device=device),
        )


class PixelPPOAgent:
    def __init__(self, action_count, config=None, device=None):
        self.config = config or PixelPPOConfig()
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but this PyTorch installation has no "
                "usable CUDA support."
            )
        self.action_count = int(action_count)
        torch.manual_seed(self.config.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.config.seed)
        self.network = PixelActorCritic(self.action_count).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=self.config.learning_rate
        )
        self.environment_steps = 0
        self.training_steps = 0

    def _observations_tensor(self, observations):
        observations = np.asarray(observations)
        if observations.dtype != np.uint8:
            raise ValueError("Observations must use uint8 RGB pixels")
        if observations.shape == OBSERVATION_SHAPE:
            observations = observations[np.newaxis, ...]
        if (
            observations.ndim != len(OBSERVATION_SHAPE) + 1
            or tuple(observations.shape[1:]) != OBSERVATION_SHAPE
        ):
            raise ValueError(
                f"Observations must have shape (batch, {OBSERVATION_SHAPE})"
            )
        return torch.as_tensor(observations, device=self.device)

    def act(self, observation, deterministic=False):
        observations = self._observations_tensor(observation)
        with torch.no_grad():
            logits, values = self.network(observations)
            distribution = Categorical(logits=logits)
            actions = (
                logits.argmax(dim=1)
                if deterministic
                else distribution.sample()
            )
            log_probabilities = distribution.log_prob(actions)
        return (
            int(actions[0].item()),
            float(log_probabilities[0].item()),
            float(values[0].item()),
        )

    def value(self, observation):
        observations = self._observations_tensor(observation)
        with torch.no_grad():
            _, values = self.network(observations)
        return float(values[0].item())

    def update(self, rollout):
        (
            observations,
            actions,
            old_log_probabilities,
            advantages,
            returns,
        ) = rollout.get_training_batch(self.config, self.device)
        count = len(actions)
        metrics = []
        approximate_kls = []
        clip_fractions = []
        completed_epochs = 0
        early_stopped = False
        for _ in range(self.config.ppo_epochs):
            indices = torch.randperm(count, device=self.device)
            epoch_completed = True
            for start in range(0, count, self.config.minibatch_size):
                batch_indices = indices[start:start + self.config.minibatch_size]
                logits, values = self.network(observations[batch_indices])
                distribution = Categorical(logits=logits)
                new_log_probabilities = distribution.log_prob(
                    actions[batch_indices]
                )
                log_ratio = (
                    new_log_probabilities - old_log_probabilities[batch_indices]
                )
                ratio = torch.exp(log_ratio)
                approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fraction = (
                    (torch.abs(ratio - 1.0) > self.config.clip_epsilon)
                    .float()
                    .mean()
                )
                approximate_kls.append(float(approximate_kl.detach().item()))
                clip_fractions.append(float(clip_fraction.detach().item()))
                if (
                    self.config.target_kl is not None
                    and approximate_kl.detach().item() > self.config.target_kl
                ):
                    early_stopped = True
                    epoch_completed = False
                    break
                batch_advantages = advantages[batch_indices]
                unclipped = ratio * batch_advantages
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_epsilon,
                    1.0 + self.config.clip_epsilon,
                ) * batch_advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = nn.functional.smooth_l1_loss(
                    values, returns[batch_indices]
                )
                entropy = distribution.entropy().mean()
                loss = (
                    policy_loss
                    + self.config.value_loss_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.config.gradient_clip
                )
                self.optimizer.step()
                metrics.append(
                    (
                        float(loss.item()),
                        float(policy_loss.item()),
                        float(value_loss.item()),
                        float(entropy.item()),
                        float(approximate_kl.item()),
                        float(
                            (
                                torch.abs(ratio - 1.0)
                                > self.config.clip_epsilon
                            ).float().mean().item()
                        ),
                    )
                )
            if epoch_completed:
                completed_epochs += 1
            if early_stopped:
                break
        if not metrics:
            raise RuntimeError(
                "PPO KL safeguard stopped before any optimizer update; "
                "reduce the learning rate or increase target_kl."
            )
        self.training_steps += len(metrics)
        return {
            'loss': float(np.mean([metric[0] for metric in metrics])),
            'policy_loss': float(np.mean([metric[1] for metric in metrics])),
            'value_loss': float(np.mean([metric[2] for metric in metrics])),
            'entropy': float(np.mean([metric[3] for metric in metrics])),
            'approximate_kl': float(np.mean(approximate_kls)),
            'clip_fraction': float(np.mean(clip_fractions)),
            'epochs_completed': completed_epochs,
            'kl_early_stopped': early_stopped,
            'approx_kl': float(np.mean(approximate_kls)),
            'early_stopped': early_stopped,
        }

    def save_checkpoint(self, path, episode, training_stats=None):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'model_type': 'pixel_ppo',
            'color_mode': 'rgb',
            'observation_mode': OBSERVATION_MODE,
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'episode': episode,
            'environment_steps': self.environment_steps,
            'training_steps': self.training_steps,
            'training_stats': training_stats or [],
            'config': asdict(self.config),
            'action_count': self.action_count,
        }
        self._save_atomically(path, checkpoint)

    def save_policy_checkpoint(self, path, episode, validation_metrics):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'model_type': 'pixel_ppo',
            'checkpoint_type': 'policy',
            'color_mode': 'rgb',
            'observation_mode': OBSERVATION_MODE,
            'network': self.network.state_dict(),
            'episode': episode,
            'config': asdict(self.config),
            'action_count': self.action_count,
            'validation': dict(validation_metrics),
        }
        self._save_atomically(path, checkpoint)

    def initialize_from_dqn_checkpoint(self, checkpoint):
        if self.environment_steps or self.training_steps:
            raise RuntimeError(
                "DQN initialization is only allowed before PPO training starts"
            )
        if (
            checkpoint.get('model_type') != 'pixel_dqn'
            or checkpoint.get('checkpoint_type') != 'policy'
        ):
            raise ValueError(
                "Initialization requires a compact pixel-DQN policy checkpoint"
            )
        if checkpoint.get('color_mode') != 'rgb':
            raise ValueError("Pixel-DQN teacher checkpoint is not RGB")
        source_mode = checkpoint.get('observation_mode')
        if source_mode not in ('semantic_rgb_mask_v1', OBSERVATION_MODE):
            raise ValueError(
                "Pixel-DQN teacher uses an unsupported observation format"
            )
        if checkpoint.get('action_count') != self.action_count:
            raise ValueError(
                "Pixel-DQN teacher action count does not match the PPO agent"
            )

        source = checkpoint['online_network']
        parameter_map = {
            'features.0.weight': 'features.0.weight',
            'features.0.bias': 'features.0.bias',
            'features.2.weight': 'features.2.weight',
            'features.2.bias': 'features.2.bias',
            'features.4.weight': 'features.4.weight',
            'features.4.bias': 'features.4.bias',
            'head.0.weight': 'shared.0.weight',
            'head.0.bias': 'shared.0.bias',
            'head.2.weight': 'policy_head.weight',
            'head.2.bias': 'policy_head.bias',
        }
        target = self.network.state_dict()
        for source_name, target_name in parameter_map.items():
            source_tensor = source.get(source_name)
            if (
                source_tensor is None
                or source_tensor.shape != target[target_name].shape
            ):
                raise ValueError(
                    f"Pixel-DQN teacher parameter {source_name} is incompatible"
                )
            target[target_name] = source_tensor.to(
                device=target[target_name].device,
                dtype=target[target_name].dtype,
            )
        self.network.load_state_dict(target)
        with torch.no_grad():
            self.network.value_head.weight.zero_()
            self.network.value_head.bias.zero_()
        return {
            'episode': int(checkpoint.get('episode', 0)),
            'level': checkpoint.get('config', {}).get('level'),
            'observation_mode': source_mode,
        }

    @staticmethod
    def _save_atomically(path, checkpoint):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent,
                prefix=f'.{path.name}.',
                suffix='.tmp',
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
            torch.save(checkpoint, temp_path)
            replace_with_retry(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def load_policy_checkpoint(self, checkpoint):
        if checkpoint.get('checkpoint_type') != 'policy':
            raise ValueError("Checkpoint is not an inference-only PPO policy")
        self._validate_checkpoint(checkpoint, validate_level=False)
        self.network.load_state_dict(checkpoint['network'])
        return checkpoint

    def load_inference_checkpoint(self, checkpoint):
        self._validate_checkpoint(checkpoint, validate_level=False)
        self.network.load_state_dict(checkpoint['network'])
        return checkpoint

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get('checkpoint_type') == 'policy':
            raise ValueError(
                "This is an inference-only policy checkpoint; resume training "
                "from latest.pt instead."
            )
        self._validate_checkpoint(checkpoint)
        self.network.load_state_dict(checkpoint['network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        for parameter_group in self.optimizer.param_groups:
            parameter_group['lr'] = self.config.learning_rate
        self.environment_steps = int(checkpoint.get('environment_steps', 0))
        self.training_steps = int(checkpoint.get('training_steps', 0))
        return checkpoint

    def _validate_checkpoint(self, checkpoint, validate_level=True):
        if checkpoint.get('model_type') != 'pixel_ppo':
            raise ValueError("Checkpoint is not a pixel-based PPO model")
        if checkpoint.get('color_mode') != 'rgb':
            raise ValueError("Pixel-PPO checkpoint is not RGB")
        if checkpoint.get('observation_mode') != OBSERVATION_MODE:
            raise ValueError("Pixel-PPO checkpoint uses an incompatible mask")
        if checkpoint['action_count'] != self.action_count:
            raise ValueError("Checkpoint action count does not match the environment")
        saved_config = checkpoint.get('config', {})
        saved_level = saved_config.get('level')
        if (
            validate_level
            and saved_level is not None
            and saved_level != self.config.level
        ):
            raise ValueError(
                f"Checkpoint level ({saved_level}) does not match configured "
                f"level ({self.config.level})."
            )
        for key in ('reward_scale', 'completion_speed_bonus'):
            saved_value = saved_config.get(key)
            current_value = getattr(self.config, key)
            if saved_value is not None and saved_value != current_value:
                raise ValueError(
                    f"Checkpoint {key} ({saved_value}) does not match "
                    f"configured {key} ({current_value}); start a fresh run."
                )
