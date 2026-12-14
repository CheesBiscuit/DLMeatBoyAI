import math
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces

from dqn_config import DQNConfig
from level import Level
from level_data import lvls
from settings import screen_height, screen_width, tile_size_x, tile_size_y


MASK_BACKGROUND = (0, 0, 0)
MASK_SOLID = (255, 255, 255)
MASK_HAZARD = (0, 0, 255)
MASK_GOAL = (0, 255, 0)
MASK_CHECKPOINT = (255, 255, 0)
MASK_PLAYER = (255, 0, 0)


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
        config=None,
        observation_mode=None,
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
        self.config = config or DQNConfig()
        self.observation_mode = observation_mode or self.config.observation_mode
        if self.observation_mode not in ('local_grid', 'pixels'):
            raise ValueError("observation_mode must be 'local_grid' or 'pixels'")
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        observation_size = 12 + 11 * 11 * 3 if self.observation_mode == 'local_grid' else 1
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(observation_size,), dtype=np.float32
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
        self._deaths = 0
        self._final_goal_reached = False
        self._distance_travelled_towards_checkpoints = 0.0
        self._checkpoint_rewards_accumulated = 0.0
        self._distance_rewards_accumulated = 0.0
        self._death_penalties_accumulated = 0.0
        self._final_completion_reward_accumulated = 0.0
        self._completion_speed_reward_accumulated = 0.0
        self._last_action = 0
        self._last_info = {}

        if self.render_mode == 'human':
            pygame.init()
            self._display = pygame.display.set_mode((screen_width, screen_height))
            pygame.display.set_caption('Super Meat Boy DQN')

        self._build_level()
        self._frame_surfaces = {}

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
            background=background,
            player_scale=self._player_scale_for_level(),
            player_jump_speed=self._jump_speed_for_level(),
        )
        if self.level.player is None:
            raise ValueError(f"Level {self.level_number} has no player start tile ('P')")
        if not self.level.ckpts.sprites():
            raise ValueError(f"Level {self.level_number} has no goal tile ('T')")
        self._build_masked_static_scene()
        self._build_static_semantic_grid()

    @property
    def player(self):
        return self.level.player

    @property
    def goal_rect(self):
        return self.level.ckpts.sprite.rect

    @property
    def closed(self):
        return self._closed

    def _distance_to_goal(self):
        return self._distance_to_rect(self.goal_rect)

    def _distance_to_rect(self, rect):
        return math.hypot(
            self.player.rect.centerx - rect.centerx,
            self.player.rect.centery - rect.centery,
        )

    def _next_target(self):
        checkpoints = self.level.checkpoints.sprites()
        for index, checkpoint in enumerate(checkpoints):
            if index not in self._visited_checkpoints:
                return 'checkpoint', index, checkpoint.rect
        return 'goal', None, self.goal_rect

    def _potential(self, distance):
        screen_diagonal = math.hypot(screen_width, screen_height)
        return max(0.0, 1.0 - min(1.0, distance / screen_diagonal))

    def _episode_info(self, success=False, death_reason=None):
        target_type, checkpoint_index, target_rect = self._next_target()
        distance_to_target = self._distance_to_rect(target_rect)
        if success:
            distance_to_target = 0.0
        return {
            'success': bool(success),
            'episode_length': self._episode_length,
            'environment_steps': self._episode_length,
            'final_distance_to_goal': self._distance_to_goal(),
            'minimum_distance_to_goal': self._minimum_distance,
            'distance_remaining_to_target': distance_to_target,
            'target_type': target_type,
            'next_checkpoint_index': checkpoint_index,
            'death_reason': death_reason,
            'checkpoints_reached': len(self._visited_checkpoints),
            'deaths': self._deaths,
            'final_goal_reached': self._final_goal_reached,
            'distance_travelled_towards_checkpoints':
                self._distance_travelled_towards_checkpoints,
            'checkpoint_rewards_accumulated':
                self._checkpoint_rewards_accumulated,
            'distance_rewards_accumulated':
                self._distance_rewards_accumulated,
            'death_penalties_accumulated': self._death_penalties_accumulated,
            'final_completion_reward_accumulated':
                self._final_completion_reward_accumulated,
            'completion_speed_reward_accumulated':
                self._completion_speed_reward_accumulated,
            'total_episode_reward': self._episode_reward,
            'level': self.level_number,
        }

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
        if self.observation_mode == 'pixels':
            # Pixel agents obtain visual state through get_frame; skip the unused
            # local-grid calculation on every environment step.
            return np.zeros(1, dtype=np.float32)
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
        observation = np.nan_to_num(
            np.clip(observation, -1.0, 1.0),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).astype(np.float32, copy=False)
        return np.concatenate((observation, self._get_local_semantic_grid().reshape(-1)))

    def _build_static_semantic_grid(self):
        """Precompute immutable solid/slope occupancy in world tile coordinates."""
        columns = math.ceil(screen_width / tile_size_x)
        rows = math.ceil(screen_height / tile_size_y)
        static_grid = np.zeros((rows, columns), dtype=np.float32)
        for tile in (*self.level.tiles.sprites(), *self.level.diagonal_tiles.sprites()):
            rect = tile.rect
            left = max(0, int(rect.left // tile_size_x))
            right = min(columns - 1, int(max(rect.left, rect.right - 1) // tile_size_x))
            top = max(0, int(rect.top // tile_size_y))
            bottom = min(rows - 1, int(max(rect.top, rect.bottom - 1) // tile_size_y))
            if left <= right and top <= bottom:
                static_grid[top:bottom + 1, left:right + 1] = 1.0
        self._static_semantic_grid = static_grid

    def _get_local_semantic_grid(self):
        """Return an 11x11x3 egocentric map with cached static terrain."""
        radius = 5
        grid = np.zeros((11, 11, 3), dtype=np.float32)
        center_col = int(self.player.rect.centerx // tile_size_x)
        center_row = int(self.player.rect.centery // tile_size_y)

        world_left, world_top = center_col - radius, center_row - radius
        world_right, world_bottom = world_left + 11, world_top + 11
        src_left = max(0, world_left)
        src_top = max(0, world_top)
        src_right = min(self._static_semantic_grid.shape[1], world_right)
        src_bottom = min(self._static_semantic_grid.shape[0], world_bottom)
        if src_left < src_right and src_top < src_bottom:
            dst_left, dst_top = src_left - world_left, src_top - world_top
            grid[
                dst_top:dst_top + (src_bottom - src_top),
                dst_left:dst_left + (src_right - src_left),
                0,
            ] = self._static_semantic_grid[src_top:src_bottom, src_left:src_right]

        def mark_rect(rect, channel):
            left = int(rect.left // tile_size_x)
            right = int(max(rect.left, rect.right - 1) // tile_size_x)
            top = int(rect.top // tile_size_y)
            bottom = int(max(rect.top, rect.bottom - 1) // tile_size_y)
            for world_row in range(top, bottom + 1):
                local_row = world_row - center_row + radius
                if not 0 <= local_row < 11:
                    continue
                for world_col in range(left, right + 1):
                    local_col = world_col - center_col + radius
                    if 0 <= local_col < 11:
                        grid[local_row, local_col, channel] = 1.0

        for hazard in self.level.hazards.sprites():
            mark_rect(hazard.rect, 1)
        _, _, target_rect = self._next_target()
        mark_rect(target_rect, 2)
        return grid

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
        self._deaths = 0
        self._final_goal_reached = False
        self._distance_travelled_towards_checkpoints = 0.0
        self._checkpoint_rewards_accumulated = 0.0
        self._distance_rewards_accumulated = 0.0
        self._death_penalties_accumulated = 0.0
        self._final_completion_reward_accumulated = 0.0
        self._completion_speed_reward_accumulated = 0.0
        self._done = False
        self._last_action = 0
        self._last_info = self._episode_info()
        return self._get_observation(), dict(self._last_info)

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Action must be an integer from 0 to 5; got {action!r}")

        action = int(action)
        jump_action = action in (3, 4, 5)
        player = self.player
        jump_ready = player.on_ground or (
            (player.on_left or player.on_right)
            and player.block_wall_jump == 0
        )
        jump_pressed = jump_action and (not self._jump_held or jump_ready)
        self._jump_held = jump_action

        _, _, previous_target_rect = self._next_target()
        previous_target_distance = self._distance_to_rect(previous_target_rect)
        previous_potential = self._potential(previous_target_distance)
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
        distance_after_movement = self._distance_to_rect(previous_target_rect)
        if death_reason is None:
            self._distance_travelled_towards_checkpoints += max(
                0.0, previous_target_distance - distance_after_movement
            )
        current_distance = self._distance_to_goal()
        self._episode_length += 1
        self._minimum_distance = min(self._minimum_distance, current_distance)

        terminated = bool(success or death_reason is not None)
        truncated = not terminated and self._episode_length >= self.max_episode_steps
        target_type, _, target_rect = self._next_target()
        current_target_distance = self._distance_to_rect(target_rect)
        next_potential = self._potential(current_target_distance)
        if terminated:
            next_potential = 0.0
        distance_reward = self.config.distance_reward_scale * (
            self.config.gamma * next_potential - previous_potential
        )
        checkpoint_reward = (
            self.config.intermediate_checkpoint_reward * len(reached_checkpoints)
        )
        completion_reward = 0.0
        completion_speed_reward = 0.0
        if success and not self._final_goal_reached:
            remaining_steps = max(0, self.max_episode_steps - self._episode_length)
            completion_reward = self.config.final_completion_reward
            completion_speed_reward = (
                self.config.completion_speed_bonus * remaining_steps
            )
            self._final_goal_reached = True
        death_penalty = 0.0
        if death_reason is not None and self._deaths == 0:
            death_penalty = self.config.death_penalty
            self._deaths += 1
        reward_components = (
            self.config.step_penalty
            + distance_reward
            + checkpoint_reward
            + completion_reward
            + completion_speed_reward
            + death_penalty
        )
        reward = reward_components * self.config.reward_scale
        self._checkpoint_rewards_accumulated += (
            checkpoint_reward * self.config.reward_scale
        )
        self._distance_rewards_accumulated += (
            distance_reward * self.config.reward_scale
        )
        self._death_penalties_accumulated += (
            death_penalty * self.config.reward_scale
        )
        self._final_completion_reward_accumulated += (
            completion_reward * self.config.reward_scale
        )
        self._completion_speed_reward_accumulated += (
            completion_speed_reward * self.config.reward_scale
        )
        self._episode_reward += reward
        self._done = terminated or truncated

        info = self._episode_info(success=success, death_reason=death_reason)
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

        self._draw_scene()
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

    def get_frame(self, size=(84, 84)):
        if self._closed:
            raise RuntimeError("Cannot capture a frame from a closed environment")
        if len(size) != 2 or any(not isinstance(dimension, int) or dimension <= 0 for dimension in size):
            raise ValueError("Frame size must contain two positive integers")

        self._draw_masked_scene()
        scaled_surface = self._frame_surfaces.get(size)
        if scaled_surface is None:
            scaled_surface = pygame.Surface(size)
            self._frame_surfaces[size] = scaled_surface
        pygame.transform.scale(self._surface, size, scaled_surface)
        rgb = pygame.surfarray.array3d(scaled_surface).transpose(1, 0, 2)
        return rgb.copy()

    def _build_masked_static_scene(self):
        """Rasterize immutable terrain once; only dynamic objects are drawn per frame."""
        self._masked_static_surface = pygame.Surface((screen_width, screen_height))
        self._masked_static_surface.fill(MASK_BACKGROUND)
        for tile in self.level.tiles:
            pygame.draw.rect(self._masked_static_surface, MASK_SOLID, tile.rect)
        for tile in self.level.diagonal_tiles:
            mask = pygame.mask.from_surface(tile.image)
            silhouette = mask.to_surface(
                setcolor=MASK_SOLID,
                unsetcolor=(*MASK_BACKGROUND, 0),
            )
            self._masked_static_surface.blit(silhouette, tile.rect)

    def _draw_masked_scene(self):
        self._surface.blit(self._masked_static_surface, (0, 0))
        for hazard in self.level.hazards:
            pygame.draw.rect(self._surface, MASK_HAZARD, hazard.rect)
        for goal in self.level.ckpts:
            pygame.draw.rect(self._surface, MASK_GOAL, goal.rect)
        for checkpoint in self.level.checkpoints:
            checkpoint_marker = checkpoint.rect.inflate(20, 20)
            pygame.draw.rect(self._surface, MASK_CHECKPOINT, checkpoint_marker)

        player_mask = pygame.mask.from_surface(self.player.image)
        player_silhouette = player_mask.to_surface(
            setcolor=MASK_PLAYER,
            unsetcolor=(*MASK_BACKGROUND, 0),
        )
        self._surface.blit(player_silhouette, self.player.rect)

    def _draw_scene(self):
        self._surface.blit(self.level.background, (0, 0))
        self.level.tiles.draw(self._surface)
        self.level.diagonal_tiles.draw(self._surface)
        self.level.hazards.draw(self._surface)
        self.level.ckpts.draw(self._surface)
        self.level.checkpoints.draw(self._surface)
        self._surface.blit(self.player.image, self.player.rect)

    def close(self):
        if self._display is not None and pygame.display.get_init():
            pygame.display.quit()
        self._display = None
        self._closed = True
