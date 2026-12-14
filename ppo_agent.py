"""Architecture-agnostic PPO agent and rollout storage."""
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from actor_critic import ActorCriticNetwork
from checkpoint_utils import replace_with_retry


class RolloutBuffer:
    """Per-environment trajectories with correct terminal/truncation bootstraps."""

    def __init__(self, stream_count=1):
        if stream_count <= 0:
            raise ValueError("stream_count must be positive")
        self.streams = [[] for _ in range(stream_count)]

    def __len__(self):
        return sum(map(len, self.streams))

    def add(self, stream_id, observation, action, log_probability, value,
            reward, terminated, truncated, next_value=None):
        if not 0 <= stream_id < len(self.streams):
            raise ValueError("stream_id is outside the configured stream range")
        observation = np.asarray(observation)
        if observation.size == 0 or not np.isfinite(observation).all():
            raise ValueError("observation must be non-empty and finite")
        if terminated:
            next_value = 0.0
        elif truncated and next_value is None:
            raise ValueError("truncated transitions require a bootstrap value")
        self.streams[stream_id].append({
            "observation": observation.copy(),
            "action": int(action),
            "log_probability": float(log_probability),
            "value": float(value),
            "reward": float(reward),
            "terminated": bool(terminated),
            "done": bool(terminated or truncated),
            "next_value": None if next_value is None else float(next_value),
        })
        return len(self.streams[stream_id]) - 1

    def set_next_value(self, stream_id, transition_index, value):
        transition = self.streams[stream_id][transition_index]
        if transition["done"]:
            raise ValueError("cannot change the bootstrap of a finished transition")
        transition["next_value"] = float(value)

    def finish_stream(self, stream_id, bootstrap_value):
        stream = self.streams[stream_id]
        if stream and stream[-1]["next_value"] is None:
            if stream[-1]["done"]:
                raise ValueError("finished transition has no bootstrap value")
            stream[-1]["next_value"] = float(bootstrap_value)

    def get_training_batch(self, config, device):
        observations, actions, old_log_probs, advantages, returns = [], [], [], [], []
        for stream in self.streams:
            stream_advantages = [0.0] * len(stream)
            gae = 0.0
            for index in range(len(stream) - 1, -1, -1):
                item = stream[index]
                if item["next_value"] is None:
                    raise ValueError("each transition needs its next-state value")
                delta = (item["reward"] + config.gamma
                         * (1.0 - float(item["terminated"])) * item["next_value"]
                         - item["value"])
                continuation = 0.0 if item["done"] else 1.0
                gae = delta + config.gamma * config.gae_lambda * continuation * gae
                stream_advantages[index] = gae
            for item, advantage in zip(stream, stream_advantages):
                observations.append(item["observation"])
                actions.append(item["action"])
                old_log_probs.append(item["log_probability"])
                advantages.append(advantage)
                returns.append(advantage + item["value"])

        if not observations:
            raise ValueError("cannot update PPO from an empty rollout")
        advantages = torch.as_tensor(np.asarray(advantages, dtype=np.float32), device=device)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return (
            torch.as_tensor(np.stack(observations), device=device),
            torch.as_tensor(actions, dtype=torch.long, device=device),
            torch.as_tensor(old_log_probs, dtype=torch.float32, device=device),
            advantages,
            torch.as_tensor(returns, dtype=torch.float32, device=device),
        )


class PPOAgent:
    def __init__(self, architecture, action_count, observation_size=None,
                 config=None, device=None):
        from ppo_config import PPOConfig
        self.config = config or PPOConfig()
        self.architecture = str(architecture).lower()
        if self.architecture not in ("mlp", "cnn"):
            raise ValueError("architecture must be 'mlp' or 'cnn'")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this PyTorch installation")
        self.action_count = int(action_count)
        if self.action_count <= 0:
            raise ValueError("action_count must be positive")
        torch.manual_seed(self.config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)
        self.network = ActorCriticNetwork(
            self.architecture, self.action_count, observation_size=observation_size,
            hidden_size=self.config.hidden_size,
            cnn_hidden_size=self.config.cnn_hidden_size,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        self.environment_steps = 0
        self.training_steps = 0

    def _observation_tensor(self, observations):
        array = np.asarray(observations)
        if self.architecture == "cnn":
            if array.dtype != np.uint8:
                raise ValueError("CNN observations must be uint8 RGB frame stacks")
            unbatched_ndim = 4
        else:
            array = array.astype(np.float32, copy=False)
            unbatched_ndim = 1
        if array.ndim == unbatched_ndim:
            array = array[np.newaxis, ...]
        return torch.as_tensor(array, device=self.device)

    def act(self, observation, deterministic=False):
        tensor = self._observation_tensor(observation)
        with torch.inference_mode():
            logits, values = self.network(tensor)
            distribution = Categorical(logits=logits)
            actions = logits.argmax(dim=-1) if deterministic else distribution.sample()
            log_probs = distribution.log_prob(actions)
            # Transfer all three scalars together. Separate .item() calls each
            # synchronize the device and add avoidable latency to every action.
            result = torch.stack((
                actions[0].to(dtype=values.dtype), log_probs[0], values[0]
            )).cpu().tolist()
        return int(result[0]), float(result[1]), float(result[2])

    def value(self, observation):
        with torch.inference_mode():
            _, values = self.network(self._observation_tensor(observation))
            result = values[0].cpu().item()
        return float(result)

    def update(self, rollout):
        observations, actions, old_log_probs, advantages, returns = (
            rollout.get_training_batch(self.config, self.device)
        )
        count = actions.numel()
        metrics, kl_values, clip_values = [], [], []
        completed_epochs = 0
        early_stopped = False
        for _ in range(self.config.ppo_epochs):
            indices = torch.randperm(count, device=self.device)
            epoch_complete = True
            for start in range(0, count, self.config.minibatch_size):
                batch = indices[start:start + self.config.minibatch_size]
                logits, values = self.network(observations[batch])
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(actions[batch])
                log_ratio = new_log_probs - old_log_probs[batch]
                ratio = log_ratio.exp()
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fraction = ((ratio - 1.0).abs() > self.config.clip_epsilon).float().mean()
                kl_values.append(float(approx_kl.detach()))
                clip_values.append(float(clip_fraction.detach()))
                if self.config.target_kl is not None and float(approx_kl.detach()) > self.config.target_kl:
                    early_stopped = True
                    epoch_complete = False
                    break
                adv = advantages[batch]
                policy_loss = -torch.minimum(
                    ratio * adv,
                    ratio.clamp(1.0 - self.config.clip_epsilon,
                                1.0 + self.config.clip_epsilon) * adv,
                ).mean()
                value_loss = nn.functional.mse_loss(values, returns[batch])
                entropy = distribution.entropy().mean()
                loss = (policy_loss + self.config.value_loss_coefficient * value_loss
                        - self.config.entropy_coefficient * entropy)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.config.gradient_clip)
                self.optimizer.step()
                metrics.append((float(loss.detach()), float(policy_loss.detach()),
                                float(value_loss.detach()), float(entropy.detach())))
            if epoch_complete:
                completed_epochs += 1
            if early_stopped:
                break
        # A KL safeguard may reject the very first minibatch. That is a valid
        # no-op PPO update, not a fatal training error. Return explicit zero
        # optimizer metrics so the trainer can log the event and continue.
        self.training_steps += len(metrics)
        metric_means = (
            np.mean(metrics, axis=0).tolist()
            if metrics else [0.0, 0.0, 0.0, 0.0]
        )
        return {
            "loss": float(metric_means[0]),
            "policy_loss": float(metric_means[1]),
            "value_loss": float(metric_means[2]),
            "entropy": float(metric_means[3]),
            "approximate_kl": float(np.mean(kl_values)) if kl_values else 0.0,
            "approximate_kl_max": float(np.max(kl_values)) if kl_values else 0.0,
            "clip_fraction": float(np.mean(clip_values)) if clip_values else 0.0,
            "epochs_completed": completed_epochs,
            "kl_early_stopped": early_stopped,
            "optimizer_updates": len(metrics),
        }

    def save_checkpoint(self, path, episode, training_stats=None):
        self._save(path, {
            "model_type": f"{self.architecture}_ppo",
            "architecture": self.architecture,
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "episode": int(episode),
            "environment_steps": self.environment_steps,
            "training_steps": self.training_steps,
            "training_stats": training_stats or [],
            "config": asdict(self.config),
            "action_count": self.action_count,
        })

    def save_policy_checkpoint(self, path, episode, validation_metrics):
        self._save(path, {
            "model_type": f"{self.architecture}_ppo",
            "checkpoint_type": "policy",
            "architecture": self.architecture,
            "network": self.network.state_dict(),
            "episode": int(episode),
            "config": asdict(self.config),
            "action_count": self.action_count,
            "validation": dict(validation_metrics),
        })

    @staticmethod
    def _save(path, checkpoint):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                             suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
            torch.save(checkpoint, temporary)
            replace_with_retry(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get("checkpoint_type") == "policy":
            raise ValueError("policy checkpoint is inference-only; resume from latest.pt")
        self.load_state_dict(checkpoint, load_optimizer=True)
        return checkpoint

    def load_policy_checkpoint(self, checkpoint):
        if checkpoint.get("checkpoint_type") != "policy":
            raise ValueError("checkpoint is not an inference-only PPO policy")
        self.load_state_dict(checkpoint, load_optimizer=False)
        return checkpoint

    def load_state_dict(self, checkpoint, load_optimizer=False):
        if checkpoint.get("architecture") != self.architecture:
            raise ValueError("checkpoint architecture does not match the agent")
        if checkpoint.get("action_count") != self.action_count:
            raise ValueError("checkpoint action count does not match the agent")
        self.network.load_state_dict(checkpoint["network"])
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            for group in self.optimizer.param_groups:
                group["lr"] = self.config.learning_rate
            self.environment_steps = int(checkpoint.get("environment_steps", 0))
            self.training_steps = int(checkpoint.get("training_steps", 0))
        return checkpoint
