"""Configuration for PPO and the shared game environment.

This deliberately does not inherit from DQNConfig: PPO has no replay buffer,
epsilon schedule, or target-network settings.
"""
from dataclasses import dataclass


@dataclass
class PPOConfig:
    seed: int = 0
    level: int = 2
    episodes: int = 10_000
    max_episode_steps: int = 1_000
    observation_mode: str = "local_grid"

    learning_rate: float = 3e-4
    gamma: float = 0.99
    hidden_size: int = 128
    cnn_hidden_size: int = 512
    gradient_clip: float = 0.5

    rollout_steps: int = 2048
    ppo_epochs: int = 4
    minibatch_size: int = 256
    clip_epsilon: float = 0.2
    gae_lambda: float = 0.95
    value_loss_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    target_kl: float | None = 0.02

    reward_scale: float = 1.0
    step_penalty: float = -0.01
    death_penalty: float = -30.0
    intermediate_checkpoint_reward: float = 200.0
    final_completion_reward: float = 1_000.0
    completion_speed_bonus: float = 1.0
    distance_reward_scale: float = 2.0

    checkpoint_interval: int = 25
    checkpoint_dir: str = "checkpoints/ppo"
    log_dir: str = "logs/ppo"

    def __post_init__(self):
        if not 1 <= self.level <= 8:
            raise ValueError("level must be between 1 and 8")
        if self.episodes <= 0 or self.max_episode_steps <= 0:
            raise ValueError("episodes and max_episode_steps must be positive")
        if self.observation_mode != "local_grid":
            raise ValueError("observation_mode must be 'local_grid'")
        if self.learning_rate <= 0 or not 0 <= self.gamma <= 1:
            raise ValueError("learning_rate must be positive and gamma in [0, 1]")
        if self.hidden_size <= 0 or self.cnn_hidden_size <= 0:
            raise ValueError("hidden sizes must be positive")
        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")
        if self.rollout_steps <= 0 or self.ppo_epochs <= 0 or self.minibatch_size <= 0:
            raise ValueError("rollout_steps, ppo_epochs and minibatch_size must be positive")
        if not 0 < self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must be between 0 and 1")
        if not 0 <= self.gae_lambda <= 1:
            raise ValueError("gae_lambda must be between 0 and 1")
        if self.value_loss_coefficient < 0 or self.entropy_coefficient < 0:
            raise ValueError("PPO loss coefficients must be non-negative")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("target_kl must be positive or None")
        if self.reward_scale < 0 or self.distance_reward_scale < 0:
            raise ValueError("reward scales must be non-negative")
        if self.step_penalty > 0 or self.death_penalty > 0:
            raise ValueError("step_penalty and death_penalty must be non-positive")
        if min(self.intermediate_checkpoint_reward, self.final_completion_reward,
               self.completion_speed_bonus) < 0:
            raise ValueError("positive reward terms must be non-negative")
        if self.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive")