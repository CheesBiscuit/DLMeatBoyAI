import math
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces

from level import Level
from level_data import lvls
from settings import screen_height, screen_width


ACTION_NAMES = (
    'nothing',
    'left',
    'right',
    'jump',
    'jump_left',
    'jump_right',
)


class SMBEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 60}

    def __init__(
        self,
        level=2,
        render_mode=None,
        max_episode_steps=2_000,
        reward_scale=1.0,
        distance_reward_scale=0.5,
        checkpoint_reward=100.0,
    ):
        if render_mode not in (None, 'human'):
            raise ValueError(f"Unsupported render mode: {render_mode}")
        if not 1 <= level <= len(lvls):
            raise ValueError(f"Level must be between 1 and {len(lvls)}")
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")

        super().__init__()
        self.level_number = level
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.reward_scale = reward_scale
        self.distance_reward_scale = distance_reward_scale
        self.checkpoint_reward = checkpoint_reward
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )

        self._surface = pygame.Surface((screen_width, screen_height))
        self._display = None
        self._clock = pygame.time.Clock()
        self._backgrounds = {}
        self._closed = False
        self._done = True
        self._episode_length = 0
        self._episode_reward = 0.0
        self._minimum_distance = math.inf
        self._jump_held = False
        self._visited_checkpoints = set()
        self._last_action = 0
        self._last_info = {}

        if self.render_mode == 'human':
            pygame.init()
            self._display = pygame.display.set_mode((screen_width, screen_height))
            pygame.display.set_caption('Super Meat Boy DQN')

        self._build_level()

    def _background_for_level(self, level_number):
        if level_number not in self._backgrounds:
            extension = 'jpeg' if level_number in (1, 2, 3) else 'jpg'
            path = Path(__file__).parent / 'level_editor' / f'lvl{level_number}.{extension}'
            self._backgrounds[level_number] = pygame.image.load(os.fspath(path))
        return self._backgrounds[level_number]

    def _player_scale_for_level(self):
        return 0.35 if self.level_number in (1, 2, 3, 6, 7, 8) else 0.2

    def _jump_speed_for_level(self):
        return -9 if self.level_number in (5, 7) else -10

    def _build_level(self):
        background = self._background_for_level(self.level_number) if self.render_mode == 'human' else None
        self.level = Level(
            lvls[self.level_number - 1],
            self._surface,
            single_player=True,
            background=background,
            player_scale=self._player_scale_for_level(),
            player_jump_speed=self._jump_speed_for_level(),
        )
        if self.level.player is None:
            raise ValueError(f"Level {self.level_number} has no player start tile ('P')")
        if not self.level.ckpts.sprites():
            raise ValueError(f"Level {self.level_number} has no goal tile ('T')")

    @property
    def player(self):
        return self.level.player

    @property
    def goal_rect(self):
        return self.level.ckpts.sprite.rect

    def _distance_to_goal(self):
        return math.hypot(
            self.player.rect.centerx - self.goal_rect.centerx,
            self.player.rect.centery - self.goal_rect.centery,
        )

    def _distance_to_nearest_hazard(self):
        if not self.level.hazards:
            return math.hypot(screen_width, screen_height)

        px, py = self.player.rect.center
        nearest = math.inf
        for hazard in self.level.hazards.sprites():
            rect = hazard.rect
            closest_x = min(max(px, rect.left), rect.right)
            closest_y = min(max(py, rect.top), rect.bottom)
            distance = math.hypot(px - closest_x, py - closest_y)
            nearest = min(nearest, distance)
        return nearest

    def _get_observation(self):
        player = self.player
        dx = (self.goal_rect.centerx - player.rect.centerx) / screen_width
        dy = (self.goal_rect.centery - player.rect.centery) / screen_height
        screen_diagonal = math.hypot(screen_width, screen_height)
        observation = np.array(
            [
                2.0 * player.rect.centerx / screen_width - 1.0,
                2.0 * player.rect.centery / screen_height - 1.0,
                player.direction.x / 1.25,
                player.direction.y / 20.0,
                float(player.on_ground),
                float(player.on_left),
                float(player.on_right),
                float(player.on_ceiling),
                2.0 * dx,
                2.0 * dy,
                min(1.0, self._distance_to_nearest_hazard() / screen_diagonal),
                float(np.sign(dx)),
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(
            np.clip(observation, -1.0, 1.0),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).astype(np.float32, copy=False)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        selected_level = options.get('level', self.level_number)
        if not isinstance(selected_level, int) or not 1 <= selected_level <= len(lvls):
            raise ValueError(f"Level must be between 1 and {len(lvls)}")
        if selected_level != self.level_number:
            self.level_number = selected_level
            self._build_level()
        else:
            self.player.reset()

        self._episode_length = 0
        self._episode_reward = 0.0
        self._minimum_distance = self._distance_to_goal()
        self._jump_held = False
        self._visited_checkpoints.clear()
        self._done = False
        self._last_action = 0
        self._last_info = {
            'success': False,
            'episode_length': 0,
            'final_distance_to_goal': self._minimum_distance,
            'death_reason': None,
            'total_episode_reward': 0.0,
        }
        return self._get_observation(), dict(self._last_info)

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Action must be an integer from 0 to 5; got {action!r}")

        action = int(action)
        jump_action = action in (3, 4, 5)
        jump_pressed = jump_action and not self._jump_held
        self._jump_held = jump_action

        previous_distance = self._distance_to_goal()
        success, death_reason = self.level.step_single(action, jump_pressed)
        reached_checkpoints = []
        if not success and death_reason is None:
            for index, checkpoint in enumerate(self.level.checkpoints.sprites()):
                if (
                    index not in self._visited_checkpoints
                    and checkpoint.rect.colliderect(self.player.rect)
                ):
                    self._visited_checkpoints.add(index)
                    reached_checkpoints.append(index)
        current_distance = self._distance_to_goal()
        self._episode_length += 1
        self._minimum_distance = min(self._minimum_distance, current_distance)

        reward = -0.01
        reward += self.distance_reward_scale * (
            previous_distance - current_distance
        ) / math.hypot(screen_width, screen_height)
        reward += self.checkpoint_reward * len(reached_checkpoints)
        terminated = bool(success or death_reason is not None)
        truncated = not terminated and self._episode_length >= self.max_episode_steps
        if success:
            reward += 1_000.0
        elif death_reason is not None:
            reward -= 100.0
        reward *= self.reward_scale
        self._episode_reward += reward
        self._done = terminated or truncated

        info = {
            'success': bool(success),
            'episode_length': self._episode_length,
            'final_distance_to_goal': current_distance,
            'minimum_distance_to_goal': self._minimum_distance,
            'death_reason': death_reason,
            'checkpoints_reached': len(self._visited_checkpoints),
            'total_episode_reward': self._episode_reward,
            'level': self.level_number,
        }
        self._last_action = action
        self._last_info = info
        return self._get_observation(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode is None or self._closed:
            return None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None

        self._surface.blit(self.level.background, (0, 0))
        self.level.tiles.draw(self._surface)
        self.level.diagonal_tiles.draw(self._surface)
        self.level.hazards.draw(self._surface)
        self.level.ckpts.draw(self._surface)
        self.level.checkpoints.draw(self._surface)
        self._surface.blit(self.player.image, self.player.rect)

        font = pygame.font.Font(None, 22)
        lines = (
            f"Action: {ACTION_NAMES[self._last_action]}",
            f"Position: ({self.player.rect.x}, {self.player.rect.y})",
            f"Episode reward: {self._episode_reward:.2f}",
            f"Completed: {self._last_info.get('success', False)}",
        )
        for index, text in enumerate(lines):
            label = font.render(text, True, (255, 255, 255))
            self._surface.blit(label, (8, 8 + index * 22))

        self._display.blit(self._surface, (0, 0))
        pygame.display.flip()
        self._clock.tick(self.metadata['render_fps'])
        return None

    def close(self):
        if self._display is not None and pygame.display.get_init():
            pygame.display.quit()
        self._display = None
        self._closed = True
