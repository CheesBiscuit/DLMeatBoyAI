import os
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from checkpoint_utils import replace_with_retry
from dqn_config import DQNConfig


class QNetwork(nn.Module):
    def __init__(self, observation_size, action_count, hidden_size=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, observations):
        return self.layers(observations)


class ReplayBuffer:
    def __init__(self, capacity, observation_size, seed=None):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.observation_size = observation_size
        self.states = np.zeros((capacity, observation_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, observation_size), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, terminated):
        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        if state.shape != (self.observation_size,) or next_state.shape != (self.observation_size,):
            raise ValueError(f"States must have shape ({self.observation_size},)")

        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.terminated[self.position] = float(terminated)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if not 0 < batch_size <= self.size:
            raise ValueError(f"Cannot sample batch of {batch_size} from {self.size} transitions")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return (
            self.states[indices].copy(),
            self.actions[indices].copy(),
            self.rewards[indices].copy(),
            self.next_states[indices].copy(),
            self.terminated[indices].copy(),
        )

    def state_dict(self):
        return {
            'capacity': self.capacity,
            'observation_size': self.observation_size,
            'position': self.position,
            'size': self.size,
            'states': torch.from_numpy(self.states[:self.size].copy()),
            'actions': torch.from_numpy(self.actions[:self.size].copy()),
            'rewards': torch.from_numpy(self.rewards[:self.size].copy()),
            'next_states': torch.from_numpy(self.next_states[:self.size].copy()),
            'terminated': torch.from_numpy(self.terminated[:self.size].copy()),
        }

    def load_state_dict(self, state):
        if state['capacity'] != self.capacity:
            raise ValueError("Checkpoint replay capacity does not match the agent")
        if state['observation_size'] != self.observation_size:
            raise ValueError("Checkpoint replay observation size does not match the agent")
        size = int(state['size'])
        if not 0 <= size <= self.capacity:
            raise ValueError("Checkpoint replay size is invalid")
        self.size = size
        self.position = int(state['position'])
        for name in ('states', 'actions', 'rewards', 'next_states', 'terminated'):
            value = state[name].detach().cpu().numpy()
            getattr(self, name)[:size] = value


class DQNAgent:
    def __init__(self, observation_size, action_count, config=None, device=None):
        self.config = config or DQNConfig()
        if self.config.target_update_interval <= 0:
            raise ValueError("target_update_interval must be positive")
        if self.config.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.observation_size = int(observation_size)
        self.action_count = int(action_count)
        self._random = random.Random(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.config.seed)
        self.online_network = QNetwork(
            self.observation_size, self.action_count, self.config.hidden_size
        ).to(self.device)
        self.target_network = QNetwork(
            self.observation_size, self.action_count, self.config.hidden_size
        ).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=self.config.learning_rate
        )
        self.loss_function = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(
            self.config.replay_capacity,
            self.observation_size,
            seed=self.config.seed,
        )
        self.epsilon = self.config.initial_epsilon
        self.environment_steps = 0
        self.training_steps = 0

    def select_action(self, state, explore=True):
        if explore and self._random.random() < self.epsilon:
            return self._random.randrange(self.action_count)
        state_tensor = torch.as_tensor(
            np.asarray(state, dtype=np.float32),
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            return int(self.online_network(state_tensor).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, terminated):
        self.replay_buffer.add(state, action, reward, next_state, terminated)

    def advance_exploration(self):
        self.environment_steps += 1
        decay_steps = max(1, self.config.epsilon_decay_steps)
        fraction = min(1.0, self.environment_steps / decay_steps)
        self.epsilon = max(
            self.config.minimum_epsilon,
            self.config.initial_epsilon
            + fraction * (self.config.minimum_epsilon - self.config.initial_epsilon),
        )

    def train_step(self):
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        states, actions, rewards, next_states, terminated = self.replay_buffer.sample(
            self.config.batch_size
        )
        states_tensor = torch.as_tensor(states, device=self.device)
        actions_tensor = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards_tensor = torch.as_tensor(rewards, device=self.device)
        next_states_tensor = torch.as_tensor(next_states, device=self.device)
        terminated_tensor = torch.as_tensor(terminated, device=self.device)

        current_q = self.online_network(states_tensor).gather(1, actions_tensor).squeeze(1)
        with torch.no_grad():
            # Double DQN decouples action selection from action evaluation,
            # reducing the positive Q-value bias of the vanilla max target.
            next_actions = self.online_network(next_states_tensor).argmax(
                dim=1, keepdim=True
            )
            next_q = self.target_network(next_states_tensor).gather(
                1, next_actions
            ).squeeze(1)
            target_q = rewards_tensor + (
                self.config.gamma * next_q * (1.0 - terminated_tensor)
            )

        loss = self.loss_function(current_q, target_q)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.online_network.parameters(), self.config.gradient_clip
        )
        self.optimizer.step()
        self.training_steps += 1
        if self.training_steps % self.config.target_update_interval == 0:
            self.update_target_network()
        return float(loss.item())

    def update_target_network(self):
        self.target_network.load_state_dict(self.online_network.state_dict())

    def save_checkpoint(self, path, episode, training_stats=None):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        safe_stats = [
            {
                key: value.item() if isinstance(value, np.generic) else value
                for key, value in row.items()
            }
            for row in (training_stats or [])
        ]
        checkpoint = {
            'online_network': self.online_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'replay_buffer': self.replay_buffer.state_dict(),
            'episode': episode,
            'epsilon': self.epsilon,
            'environment_steps': self.environment_steps,
            'training_steps': self.training_steps,
            'training_stats': safe_stats,
            'config': asdict(self.config),
            'observation_size': self.observation_size,
            'action_count': self.action_count,
        }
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

    def save_policy_checkpoint(self, path, episode, validation_metrics):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'checkpoint_type': 'dqn_policy',
            'online_network': self.online_network.state_dict(),
            'episode': episode,
            'config': asdict(self.config),
            'observation_size': self.observation_size,
            'action_count': self.action_count,
            'validation': dict(validation_metrics),
        }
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
        if checkpoint.get('checkpoint_type') != 'dqn_policy':
            raise ValueError("Checkpoint is not a validated DQN policy")
        if checkpoint['observation_size'] != self.observation_size:
            raise ValueError("Checkpoint observation size does not match the environment")
        if checkpoint['action_count'] != self.action_count:
            raise ValueError("Checkpoint action count does not match the environment")
        self.online_network.load_state_dict(checkpoint['online_network'])
        self.update_target_network()
        self.target_network.eval()
        self.epsilon = 0.0
        return checkpoint

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get('checkpoint_type') == 'dqn_policy':
            raise ValueError(
                "This is an inference-only policy checkpoint; resume training "
                "from latest.pt instead."
            )
        saved_reward_scale = checkpoint.get('config', {}).get('reward_scale')
        if (
            saved_reward_scale is not None
            and saved_reward_scale != self.config.reward_scale
        ):
            raise ValueError(
                f"Checkpoint reward scale ({saved_reward_scale}) does not match "
                f"configured reward scale ({self.config.reward_scale}); start a "
                "fresh run instead of resuming."
            )
        if checkpoint['observation_size'] != self.observation_size:
            raise ValueError("Checkpoint observation size does not match the environment")
        if checkpoint['action_count'] != self.action_count:
            raise ValueError("Checkpoint action count does not match the environment")
        self.online_network.load_state_dict(checkpoint['online_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        if 'replay_buffer' in checkpoint:
            self.replay_buffer.load_state_dict(checkpoint['replay_buffer'])
        self.epsilon = float(checkpoint['epsilon'])
        self.environment_steps = int(checkpoint.get('environment_steps', 0))
        self.training_steps = int(checkpoint.get('training_steps', 0))
        return checkpoint
