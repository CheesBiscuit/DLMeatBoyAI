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


FRAME_SIZE = 84
FRAME_STACK_SIZE = 4
RGB_CHANNELS = 3
FRAME_SHAPE = (RGB_CHANNELS, FRAME_SIZE, FRAME_SIZE)
OBSERVATION_SHAPE = (FRAME_STACK_SIZE, *FRAME_SHAPE)
OBSERVATION_MODE = 'semantic_rgb_mask_v2'


def resolve_device(device=None):
    if device is None or device == 'auto':
        selected_device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
    else:
        selected_device = torch.device(device)
    if selected_device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but this PyTorch installation has no "
                "usable CUDA support. Install a CUDA-enabled PyTorch build."
            )
        if (
            selected_device.index is not None
            and selected_device.index >= torch.cuda.device_count()
        ):
            raise ValueError(f"CUDA device index {selected_device.index} is unavailable")
    return selected_device


class PixelQNetwork(nn.Module):
    def __init__(self, action_count):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(FRAME_STACK_SIZE * RGB_CHANNELS, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, action_count),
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
        return self.head(self.features(frames))


class PixelFrameStack:
    def __init__(self, initial_frame):
        frame = self._validate_frame(initial_frame)
        self.frames = np.repeat(frame[np.newaxis, ...], FRAME_STACK_SIZE, axis=0)

    @staticmethod
    def _validate_frame(frame):
        frame = np.asarray(frame)
        expected_shape = (FRAME_SIZE, FRAME_SIZE, RGB_CHANNELS)
        if frame.shape != expected_shape:
            raise ValueError(f"Frames must have shape {expected_shape}")
        if frame.dtype != np.uint8:
            raise ValueError("Frames must use uint8 RGB pixels")
        return np.ascontiguousarray(frame.transpose(2, 0, 1))

    def append(self, frame):
        frame = self._validate_frame(frame)
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = frame
        return self.frames.copy()


class PixelReplayBuffer:
    def __init__(self, capacity, seed=None):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.frames = np.zeros((capacity, *FRAME_SHAPE), dtype=np.uint8)
        self.next_frames = np.zeros_like(self.frames)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.episode_starts = np.zeros(capacity, dtype=np.bool_)
        self.previous_indices = np.full(capacity, -1, dtype=np.int64)
        self.previous_sequences = np.full(capacity, -1, dtype=np.int64)
        self.sequences = np.full(capacity, -1, dtype=np.int64)
        self.stream_ids = np.zeros(capacity, dtype=np.int32)
        self.position = 0
        self.size = 0
        self._next_sequence = 0
        self._last_indices = {}
        self._next_episode_starts = {0}
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def start_episode(self, stream_id=0):
        self._next_episode_starts.add(int(stream_id))

    def add(self, state, action, reward, next_state, terminated, stream_id=0):
        state = np.asarray(state)
        next_state = np.asarray(next_state)
        expected_shape = OBSERVATION_SHAPE
        if state.shape != expected_shape or next_state.shape != expected_shape:
            raise ValueError(f"Observations must have shape {expected_shape}")
        if state.dtype != np.uint8 or next_state.dtype != np.uint8:
            raise ValueError("Observations must use uint8 RGB pixels")
        stream_id = int(stream_id)
        if stream_id < 0:
            raise ValueError("Stream ID must be non-negative")

        episode_start = (
            stream_id in self._next_episode_starts
            or stream_id not in self._last_indices
        )
        previous = self._last_indices.get(stream_id)
        self.previous_indices[self.position] = (
            -1 if episode_start or previous is None else previous[0]
        )
        self.previous_sequences[self.position] = (
            -1 if episode_start or previous is None else previous[1]
        )
        self.sequences[self.position] = self._next_sequence
        self.stream_ids[self.position] = stream_id
        self.frames[self.position] = state[-1]
        self.next_frames[self.position] = next_state[-1]
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.terminated[self.position] = float(terminated)
        self.episode_starts[self.position] = episode_start
        self._last_indices[stream_id] = (self.position, self._next_sequence)
        self._next_episode_starts.discard(stream_id)
        self._next_sequence += 1
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _stack_at(self, index):
        stack = np.empty(
            OBSERVATION_SHAPE, dtype=np.uint8
        )
        newest_frame = self.frames[index]
        stack[:] = newest_frame
        if self.episode_starts[index]:
            return stack
        oldest_frame = newest_frame
        history_count = 0
        history_ended_at_episode_start = False
        current_index = index
        for offset in range(1, FRAME_STACK_SIZE):
            previous_index = self.previous_indices[current_index]
            previous_sequence = self.previous_sequences[current_index]
            if (
                previous_index < 0
                or self.sequences[previous_index] != previous_sequence
            ):
                break
            previous_frame = self.frames[previous_index]
            stack[-offset - 1] = previous_frame
            oldest_frame = previous_frame
            history_count = offset
            if self.episode_starts[previous_index]:
                stack[:FRAME_STACK_SIZE - offset] = previous_frame
                history_ended_at_episode_start = True
                break
            current_index = previous_index
        if not history_ended_at_episode_start and history_count < FRAME_STACK_SIZE - 1:
            stack[:FRAME_STACK_SIZE - history_count - 1] = oldest_frame
        return stack

    def sample(self, batch_size):
        if not 0 < batch_size <= self.size:
            raise ValueError(f"Cannot sample batch of {batch_size} from {self.size} transitions")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        states = np.stack([self._stack_at(index) for index in indices])
        next_states = np.empty_like(states)
        next_states[:, :-1] = states[:, 1:]
        next_states[:, -1] = self.next_frames[indices]
        return (
            states,
            self.actions[indices].copy(),
            self.rewards[indices].copy(),
            next_states,
            self.terminated[indices].copy(),
        )

    def state_dict(self):
        return {
            'capacity': self.capacity,
            'position': self.position,
            'size': self.size,
            'frames': torch.from_numpy(self.frames.copy()),
            'next_frames': torch.from_numpy(self.next_frames.copy()),
            'actions': torch.from_numpy(self.actions.copy()),
            'rewards': torch.from_numpy(self.rewards.copy()),
            'terminated': torch.from_numpy(self.terminated.copy()),
            'episode_starts': torch.from_numpy(self.episode_starts.copy()),
            'previous_indices': torch.from_numpy(self.previous_indices.copy()),
            'previous_sequences': torch.from_numpy(self.previous_sequences.copy()),
            'sequences': torch.from_numpy(self.sequences.copy()),
            'stream_ids': torch.from_numpy(self.stream_ids.copy()),
            'next_sequence': self._next_sequence,
            'last_indices': self._last_indices,
            'next_episode_starts': sorted(self._next_episode_starts),
        }

    def load_state_dict(self, state):
        if state['capacity'] != self.capacity:
            raise ValueError("Checkpoint replay capacity does not match the agent")
        size = int(state['size'])
        position = int(state['position'])
        if not 0 <= size <= self.capacity or not 0 <= position < self.capacity:
            raise ValueError("Checkpoint replay position or size is invalid")
        self.size = size
        self.position = position
        for name in (
            'frames', 'next_frames', 'actions', 'rewards', 'terminated',
            'episode_starts',
        ):
            value = state[name].detach().cpu().numpy()
            if value.shape != getattr(self, name).shape:
                raise ValueError(f"Checkpoint replay {name} has an invalid shape")
            getattr(self, name)[:] = value
        history_fields = (
            'previous_indices',
            'previous_sequences',
            'sequences',
            'stream_ids',
        )
        if all(name in state for name in history_fields):
            for name in history_fields:
                value = state[name].detach().cpu().numpy()
                if value.shape != getattr(self, name).shape:
                    raise ValueError(f"Checkpoint replay {name} has an invalid shape")
                getattr(self, name)[:] = value
            self._next_sequence = int(state['next_sequence'])
            self._last_indices = {
                int(stream_id): (int(index), int(sequence))
                for stream_id, (index, sequence) in state['last_indices'].items()
            }
            self._next_episode_starts = {
                int(stream_id) for stream_id in state['next_episode_starts']
            }
            return

        self._restore_single_stream_history(state)

    def _restore_single_stream_history(self, state):
        order = (
            list(range(self.size))
            if self.size < self.capacity
            else [
                (self.position + offset) % self.capacity
                for offset in range(self.size)
            ]
        )
        previous_index = None
        for sequence, index in enumerate(order):
            self.sequences[index] = sequence
            self.stream_ids[index] = 0
            if previous_index is not None and not self.episode_starts[index]:
                self.previous_indices[index] = previous_index
                self.previous_sequences[index] = sequence - 1
            previous_index = index
        self._next_sequence = self.size
        self._last_indices = (
            {0: (previous_index, self._next_sequence - 1)}
            if previous_index is not None
            else {}
        )
        self._next_episode_starts = (
            {0} if state.get('next_is_episode_start', False) else set()
        )


class PixelDQNAgent:
    def __init__(self, action_count, config=None, device=None):
        self.config = config or DQNConfig()
        if self.config.target_update_interval <= 0:
            raise ValueError("target_update_interval must be positive")
        if self.config.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")
        self.device = resolve_device(device)
        self.action_count = int(action_count)
        self._random = random.Random(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.config.seed)
        self.online_network = PixelQNetwork(self.action_count).to(self.device)
        self.target_network = PixelQNetwork(self.action_count).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=self.config.learning_rate
        )
        self.loss_function = nn.SmoothL1Loss()
        self.replay_buffer = PixelReplayBuffer(
            self.config.replay_capacity, seed=self.config.seed
        )
        self.epsilon = self.config.initial_epsilon
        self.environment_steps = 0
        self.training_steps = 0
        self.epsilon_progress_history = []
        self.epsilon_progress_unlocked = False
        self.epsilon_progress_unlock_step = None
        self._epsilon_decay_start_value = self.config.epsilon_progress_floor

    def select_action(self, observation, explore=True):
        if explore and self._random.random() < self.epsilon:
            return self._random.randrange(self.action_count)
        observation = np.asarray(observation)
        expected_shape = OBSERVATION_SHAPE
        if observation.shape != expected_shape or observation.dtype != np.uint8:
            raise ValueError(f"Observation must be uint8 with shape {expected_shape}")
        observation_tensor = torch.as_tensor(
            observation, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            return int(self.online_network(observation_tensor).argmax(dim=1).item())

    def remember(
        self, state, action, reward, next_state, terminated, stream_id=0
    ):
        self.replay_buffer.add(
            state, action, reward, next_state, terminated, stream_id=stream_id
        )

    def advance_exploration(self):
        self.environment_steps += 1
        self._update_epsilon()

    def record_episode_progress(self, made_progress):
        self.epsilon_progress_history.append(bool(made_progress))
        self.epsilon_progress_history = self.epsilon_progress_history[
            -self.config.epsilon_progress_window:
        ]
        if (
            self.epsilon_progress_unlocked
            or sum(self.epsilon_progress_history)
            < self.config.epsilon_progress_episodes
        ):
            return False

        self.epsilon_progress_unlocked = True
        self.epsilon_progress_unlock_step = self.environment_steps
        self._epsilon_decay_start_value = max(
            self.epsilon, self.config.epsilon_progress_floor
        )
        self._update_epsilon()
        return True

    def _update_epsilon(self):
        decay_steps = max(1, self.config.epsilon_decay_steps)
        if not self.epsilon_progress_unlocked:
            fraction = min(1.0, self.environment_steps / decay_steps)
            self.epsilon = max(
                self.config.epsilon_progress_floor,
                self.config.initial_epsilon
                + fraction
                * (
                    self.config.epsilon_progress_floor
                    - self.config.initial_epsilon
                ),
            )
            return

        steps_since_unlock = max(
            0, self.environment_steps - self.epsilon_progress_unlock_step
        )
        fraction = min(1.0, steps_since_unlock / decay_steps)
        self.epsilon = max(
            self.config.minimum_epsilon,
            self._epsilon_decay_start_value
            + fraction
            * (
                self.config.minimum_epsilon
                - self._epsilon_decay_start_value
            ),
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

        current_q = self.online_network(states_tensor).gather(
            1, actions_tensor
        ).squeeze(1)
        with torch.no_grad():
            next_q = self.target_network(next_states_tensor).max(dim=1).values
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
            self.target_network.load_state_dict(self.online_network.state_dict())
        return float(loss.item())

    def save_checkpoint(self, path, episode, training_stats=None):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'model_type': 'pixel_dqn',
            'color_mode': 'rgb',
            'observation_mode': OBSERVATION_MODE,
            'online_network': self.online_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'replay_buffer': self.replay_buffer.state_dict(),
            'episode': episode,
            'epsilon': self.epsilon,
            'environment_steps': self.environment_steps,
            'training_steps': self.training_steps,
            'epsilon_progress_history': self.epsilon_progress_history,
            'epsilon_progress_unlocked': self.epsilon_progress_unlocked,
            'epsilon_progress_unlock_step': self.epsilon_progress_unlock_step,
            'epsilon_decay_start_value': self._epsilon_decay_start_value,
            'training_stats': training_stats or [],
            'config': asdict(self.config),
            'action_count': self.action_count,
        }
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False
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
            'model_type': 'pixel_dqn',
            'checkpoint_type': 'policy',
            'color_mode': 'rgb',
            'observation_mode': OBSERVATION_MODE,
            'online_network': self.online_network.state_dict(),
            'episode': episode,
            'config': asdict(self.config),
            'action_count': self.action_count,
            'validation': dict(validation_metrics),
        }
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False
            ) as temp_file:
                temp_path = Path(temp_file.name)
            torch.save(checkpoint, temp_path)
            replace_with_retry(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def load_policy_checkpoint(self, checkpoint):
        if (
            checkpoint.get('model_type') != 'pixel_dqn'
            or checkpoint.get('checkpoint_type') != 'policy'
        ):
            raise ValueError("Checkpoint is not a validated pixel-DQN policy")
        if checkpoint.get('color_mode') != 'rgb':
            raise ValueError("Pixel-DQN policy checkpoint is not RGB")
        if checkpoint.get('observation_mode') != OBSERVATION_MODE:
            raise ValueError(
                "Pixel-DQN policy uses an incompatible observation format"
            )
        if checkpoint['action_count'] != self.action_count:
            raise ValueError("Checkpoint action count does not match the environment")
        self.online_network.load_state_dict(checkpoint['online_network'])
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.epsilon = 0.0
        return checkpoint

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get('model_type') != 'pixel_dqn':
            raise ValueError("Checkpoint is not a pixel-based DQN model")
        if checkpoint.get('checkpoint_type') == 'policy':
            raise ValueError(
                "This is an inference-only policy checkpoint; resume training "
                "from latest.pt instead."
            )
        if checkpoint.get('color_mode', 'grayscale') != 'rgb':
            raise ValueError(
                "This pixel-DQN checkpoint uses grayscale frames and is "
                "incompatible with the RGB model; train a new pixel-DQN run."
            )
        if checkpoint.get('observation_mode') != OBSERVATION_MODE:
            raise ValueError(
                "This pixel-DQN checkpoint uses raw or incompatible RGB frames; "
                "train a new run with the semantic color mask."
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
        saved_speed_bonus = checkpoint.get('config', {}).get(
            'completion_speed_bonus'
        )
        if (
            saved_speed_bonus is not None
            and saved_speed_bonus != self.config.completion_speed_bonus
        ):
            raise ValueError(
                "Checkpoint completion speed bonus "
                f"({saved_speed_bonus}) does not match configured completion "
                f"speed bonus ({self.config.completion_speed_bonus}); start a "
                "fresh run instead of resuming."
            )
        if checkpoint['action_count'] != self.action_count:
            raise ValueError("Checkpoint action count does not match the environment")
        self.online_network.load_state_dict(checkpoint['online_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.replay_buffer.load_state_dict(checkpoint['replay_buffer'])
        self.epsilon = float(checkpoint['epsilon'])
        self.environment_steps = int(checkpoint.get('environment_steps', 0))
        self.training_steps = int(checkpoint.get('training_steps', 0))
        self.epsilon_progress_history = [
            bool(progress)
            for progress in checkpoint.get('epsilon_progress_history', [])
        ][-self.config.epsilon_progress_window:]
        self.epsilon_progress_unlocked = bool(
            checkpoint.get('epsilon_progress_unlocked', False)
        )
        unlock_step = checkpoint.get('epsilon_progress_unlock_step')
        self.epsilon_progress_unlock_step = (
            None if unlock_step is None else int(unlock_step)
        )
        self._epsilon_decay_start_value = float(
            checkpoint.get(
                'epsilon_decay_start_value',
                max(self.epsilon, self.config.epsilon_progress_floor),
            )
        )
        if self.epsilon_progress_unlocked:
            if self.epsilon_progress_unlock_step is None:
                self.epsilon_progress_unlock_step = self.environment_steps
        else:
            self.epsilon = max(self.epsilon, self.config.epsilon_progress_floor)
        return checkpoint
