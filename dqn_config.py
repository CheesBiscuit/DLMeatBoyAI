from dataclasses import dataclass


@dataclass
class DQNConfig:
    seed: int = 0
    level: int = 2
    observation_mode: str = 'state'  # 'state' (12 values) or 'local_grid' (375 values)
    episodes: int = 10_000
    max_episode_steps: int = 1_000
    replay_capacity: int = 100_000
    batch_size: int = 64
    learning_starts: int = 2_000
    learning_rate: float = 0.0001
    gamma: float = 0.99
    hidden_size: int = 128
    initial_epsilon: float = 1.0
    minimum_epsilon: float = 0.05
    epsilon_decay_steps: int = 100_000
    epsilon_progress_floor: float = 0.3
    epsilon_progress_window: int = 20
    epsilon_progress_episodes: int = 3
    epsilon_progress_distance_fraction: float = 0.1
    target_update_interval: int = 1_000
    gradient_clip: float = 10.0
    reward_scale: float = 1.0
    step_penalty: float = -0.01
    death_penalty: float = -30.0
    intermediate_checkpoint_reward: float = 200.0
    final_completion_reward: float = 1_000.0
    completion_speed_bonus: float = 1.0
    distance_reward_scale: float = 2.0
    checkpoint_interval: int = 25
    checkpoint_dir: str = 'checkpoints/dqn'
    log_dir: str = 'logs/dqn'

    def __post_init__(self):
        if self.observation_mode not in ('state', 'local_grid'):
            raise ValueError("observation_mode must be 'state' or 'local_grid'")
        if not 1 <= self.level <= 8:
            raise ValueError("level must be between 1 and 8")
        if self.episodes <= 0 or self.max_episode_steps <= 0:
            raise ValueError("episodes and max_episode_steps must be positive")
        if self.replay_capacity <= 0 or self.batch_size <= 0:
            raise ValueError("replay_capacity and batch_size must be positive")
        if self.batch_size > self.replay_capacity:
            raise ValueError("batch_size cannot exceed replay_capacity")
        if not 0 <= self.learning_starts <= self.replay_capacity:
            raise ValueError("learning_starts must fit within replay_capacity")
        if self.learning_rate <= 0 or not 0 <= self.gamma <= 1:
            raise ValueError("learning_rate must be positive and gamma must be in [0, 1]")
        if not 0 <= self.minimum_epsilon <= self.initial_epsilon <= 1:
            raise ValueError("epsilon values must satisfy 0 <= minimum <= initial <= 1")
        if not self.minimum_epsilon <= self.epsilon_progress_floor <= self.initial_epsilon:
            raise ValueError(
                "epsilon_progress_floor must be between minimum_epsilon and "
                "initial_epsilon"
            )
        if (
            self.epsilon_progress_window <= 0
            or not 1 <= self.epsilon_progress_episodes <= self.epsilon_progress_window
        ):
            raise ValueError(
                "epsilon_progress_episodes must be between 1 and "
                "epsilon_progress_window"
            )
        if not 0 <= self.epsilon_progress_distance_fraction <= 1:
            raise ValueError(
                "epsilon_progress_distance_fraction must be between 0 and 1"
            )
        if self.epsilon_decay_steps <= 0 or self.target_update_interval <= 0:
            raise ValueError("epsilon_decay_steps and target_update_interval must be positive")
        if self.hidden_size <= 0 or self.gradient_clip <= 0:
            raise ValueError("hidden_size and gradient_clip must be positive")
        if self.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive")
        if self.reward_scale < 0 or self.distance_reward_scale < 0:
            raise ValueError("reward scales must be non-negative")
        if self.step_penalty > 0 or self.death_penalty > 0:
            raise ValueError("step_penalty and death_penalty must be non-positive")
        if (
            self.intermediate_checkpoint_reward < 0
            or self.final_completion_reward < 0
            or self.completion_speed_bonus < 0
        ):
            raise ValueError(
                "checkpoint, completion, and speed rewards must be non-negative"
            )
