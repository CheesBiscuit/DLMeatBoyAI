import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

import numpy as np
import pygame

from dqn_agent import DQNAgent, ReplayBuffer
from dqn_config import DQNConfig
from level import Level
from level_data import lvls
from settings import level_map, screen_height, screen_width
from smb_env import SMBEnv
from tiles import Ckpt


class DQNEnvironmentTests(unittest.TestCase):
    def test_y_tile_is_a_yellow_dqn_checkpoint(self):
        level_count = len(lvls)
        lvls.append({'tiles': ['        ', '  P y T']})
        env = SMBEnv(level=level_count + 1, max_episode_steps=5)
        try:
            env.reset()
            self.assertEqual(len(env.level.checkpoints), 1)
            checkpoint = env.level.checkpoints.sprites()[0]
            self.assertEqual(checkpoint.rect.topleft, (40, 10))
            self.assertEqual(checkpoint.image.get_at((0, 0))[:3], (255, 255, 0))
            self.assertEqual(env._next_target()[0], 'checkpoint')

            env.player.rect.topleft = checkpoint.rect.topleft
            _, _, terminated, _, info = env.step(0)
            self.assertFalse(terminated)
            self.assertEqual(info['checkpoints_reached'], 1)
            self.assertEqual(info['target_type'], 'goal')
        finally:
            env.close()
            lvls.pop()

    def test_reset_and_all_actions_return_valid_observations(self):
        env = SMBEnv(level=2, max_episode_steps=50)
        try:
            for action in range(6):
                observation, info = env.reset(seed=action)
                self.assertEqual(observation.shape, (12,))
                self.assertTrue(env.observation_space.contains(observation))
                self.assertFalse(info['success'])
                next_observation, reward, terminated, truncated, _ = env.step(action)
                self.assertTrue(env.observation_space.contains(next_observation))
                self.assertTrue(np.isfinite(next_observation).all())
                self.assertTrue(np.isfinite(reward))
                self.assertIsInstance(terminated, bool)
                self.assertIsInstance(truncated, bool)
        finally:
            env.close()

    def test_jump_action_is_triggered_only_on_press(self):
        env = SMBEnv(level=2, max_episode_steps=20)
        try:
            env.reset()
            env.player.on_ground = True
            env.player.direction.y = 0
            env.step(3)
            first_vertical_velocity = env.player.direction.y
            env.step(3)
            self.assertGreater(env.player.direction.y, first_vertical_velocity)
            self.assertLess(env.player.direction.y, 0)
        finally:
            env.close()

    def test_wall_jump_action_uses_existing_wall_jump_physics(self):
        env = SMBEnv(level=2, max_episode_steps=20)
        try:
            env.reset()
            env.player.rect.topleft = (200, 100)
            env.player.on_ground = False
            env.player.on_left = True
            env.player.block_wall_jump = 0
            env.step(5)
            self.assertTrue(env.player.wall_jump_right)
            self.assertEqual(env.player.direction.x, 1.25)
        finally:
            env.close()

    def test_death_terminates_with_reason(self):
        env = SMBEnv(level=2, max_episode_steps=20)
        try:
            env.reset()
            env.player.rect.x = 0
            _, _, terminated, truncated, info = env.step(0)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertFalse(info['success'])
            self.assertEqual(info['death_reason'], 'out_of_bounds')
        finally:
            env.close()

    def test_goal_contact_terminates_successfully(self):
        env = SMBEnv(level=2, max_episode_steps=20)
        try:
            env.reset()
            env.player.rect.topleft = env.goal_rect.topleft
            env.player.direction.update(0, 0)
            _, reward, terminated, truncated, info = env.step(0)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertTrue(info['success'])
            self.assertTrue(info['final_goal_reached'])
            self.assertIsNone(info['death_reason'])
            self.assertEqual(info['final_completion_reward_accumulated'], 1_000.0)
            self.assertGreater(reward, 0)
            with self.assertRaises(RuntimeError):
                env.step(0)
        finally:
            env.close()

    def test_episode_limit_truncates_without_terminating(self):
        env = SMBEnv(level=2, max_episode_steps=1)
        try:
            env.reset()
            env.player.rect.topleft = (200, 100)
            env.player.direction.update(0, 0)
            _, _, terminated, truncated, info = env.step(0)
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertIsNone(info['death_reason'])
        finally:
            env.close()

    def test_intermediate_checkpoint_rewards_only_once(self):
        env = SMBEnv(level=2, max_episode_steps=5)
        try:
            env.reset()
            env.level.checkpoints.add(
                Ckpt(env.player.rect.topleft, 10, 10, 'yellow')
            )
            _, first_reward, _, _, first_info = env.step(0)
            _, second_reward, _, _, second_info = env.step(0)
            self.assertGreater(first_reward, 190)
            self.assertLess(second_reward, 1)
            self.assertEqual(first_info['checkpoints_reached'], 1)
            self.assertEqual(second_info['checkpoints_reached'], 1)
            self.assertEqual(
                second_info['checkpoint_rewards_accumulated'], 200.0
            )
        finally:
            env.close()

    def test_distance_reward_tracks_target_progress_and_retreat(self):
        env = SMBEnv(level=2, max_episode_steps=5)
        try:
            env.reset()
            start_x, start_y = env.player.rect.center
            env.level.checkpoints.add(
                Ckpt((start_x + 300, start_y), 10, 10, 'yellow')
            )

            def move_to(x):
                def step_single(action, jump_pressed=False):
                    env.player.rect.center = (x, start_y)
                    return False, None
                return step_single

            env.level.step_single = move_to(start_x + 50)
            _, _, _, _, toward_info = env.step(0)
            self.assertGreater(toward_info['distance_rewards_accumulated'], 0)
            self.assertGreater(
                toward_info['distance_travelled_towards_checkpoints'], 0
            )

            env.level.step_single = move_to(start_x)
            _, _, _, _, away_info = env.step(0)
            self.assertLess(
                away_info['distance_rewards_accumulated'],
                toward_info['distance_rewards_accumulated'],
            )
        finally:
            env.close()

    def test_checkpoint_progression_switches_target_and_stays_once_per_attempt(self):
        env = SMBEnv(level=2, max_episode_steps=10)
        try:
            env.reset()
            start_x, start_y = env.player.rect.topleft
            first = Ckpt((start_x, start_y), 10, 10, 'yellow')
            second = Ckpt((start_x + 250, start_y), 10, 10, 'yellow')
            env.level.checkpoints.add(first, second)

            def stay_in_place(action, jump_pressed=False):
                return False, None

            env.level.step_single = stay_in_place
            _, _, _, _, first_info = env.step(0)
            self.assertEqual(first_info['checkpoints_reached'], 1)
            self.assertEqual(first_info['target_type'], 'checkpoint')
            self.assertEqual(first_info['next_checkpoint_index'], 1)
            self.assertEqual(first_info['checkpoint_rewards_accumulated'], 200.0)

            _, _, _, _, repeated_info = env.step(0)
            self.assertEqual(repeated_info['checkpoints_reached'], 1)
            self.assertEqual(repeated_info['checkpoint_rewards_accumulated'], 200.0)

            def reach_second(action, jump_pressed=False):
                env.player.rect.center = second.rect.center
                return False, None

            env.level.step_single = reach_second
            _, _, _, _, second_info = env.step(0)
            self.assertEqual(second_info['checkpoints_reached'], 2)
            self.assertEqual(second_info['target_type'], 'goal')
            self.assertIsNone(second_info['next_checkpoint_index'])
        finally:
            env.close()

    def test_no_intermediate_checkpoints_targets_goal_and_death_has_no_positive_shaping(self):
        env = SMBEnv(level=2, max_episode_steps=5, config=DQNConfig())
        try:
            _, reset_info = env.reset()
            self.assertEqual(reset_info['target_type'], 'goal')
            self.assertIsNone(reset_info['next_checkpoint_index'])
            self.assertEqual(
                reset_info['distance_remaining_to_target'],
                reset_info['final_distance_to_goal'],
            )

            def die(action, jump_pressed=False):
                env.player.rect.center = (10, 10)
                return False, 'hazard'

            env.level.step_single = die
            _, reward, terminated, _, info = env.step(0)
            self.assertTrue(terminated)
            self.assertLess(reward, -30.0)
            self.assertEqual(info['deaths'], 1)
            self.assertEqual(info['death_penalties_accumulated'], -30.0)
            self.assertLess(info['distance_rewards_accumulated'], 0)

            _, reset_info = env.reset()
            self.assertEqual(reset_info['deaths'], 0)
            self.assertEqual(reset_info['distance_rewards_accumulated'], 0.0)
            self.assertEqual(reset_info['checkpoints_reached'], 0)
        finally:
            env.close()

    def test_rendering_enabled(self):
        env = SMBEnv(level=2, render_mode='human', max_episode_steps=5)
        try:
            env.reset()
            env.step(0)
            self.assertIsNone(env.render())
        finally:
            env.close()


class DQNAgentTests(unittest.TestCase):
    def test_replay_buffer_samples_transitions(self):
        replay = ReplayBuffer(capacity=4, observation_size=12, seed=3)
        for action in range(4):
            state = np.full(12, action, dtype=np.float32)
            replay.add(state, action, float(action), state + 1, action == 3)
        states, actions, rewards, next_states, terminated = replay.sample(2)
        self.assertEqual(states.shape, (2, 12))
        self.assertEqual(next_states.shape, (2, 12))
        self.assertEqual(actions.shape, (2,))
        self.assertEqual(rewards.shape, (2,))
        self.assertEqual(terminated.shape, (2,))

    def test_training_episode_and_checkpoint_round_trip(self):
        config = DQNConfig(
            seed=4,
            replay_capacity=8,
            batch_size=1,
            learning_starts=1,
            hidden_size=16,
            target_update_interval=1,
            max_episode_steps=2,
        )
        env = SMBEnv(level=2, max_episode_steps=2)
        agent = DQNAgent(12, 6, config=config, device='cpu')
        try:
            state, _ = env.reset(seed=config.seed)
            terminated = truncated = False
            while not (terminated or truncated):
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                agent.remember(state, action, reward, next_state, terminated)
                loss = agent.train_step()
                self.assertIsNotNone(loss)
                state = next_state
            self.assertGreater(agent.training_steps, 0)

            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / 'agent.pt'
                agent.save_checkpoint(
                    checkpoint,
                    episode=1,
                    training_stats=[{
                        'episode_reward': np.float64(1.0),
                        'episode_length': np.int64(2),
                    }],
                )
                restored = DQNAgent(12, 6, config=config, device='cpu')
                saved = restored.load_checkpoint(checkpoint)
                self.assertEqual(saved['episode'], 1)
                self.assertEqual(saved['training_stats'][0]['episode_reward'], 1.0)
                self.assertEqual(saved['training_stats'][0]['episode_length'], 2)
                self.assertEqual(restored.training_steps, agent.training_steps)
                self.assertEqual(len(restored.replay_buffer), len(agent.replay_buffer))
                for actual, expected in zip(
                    restored.online_network.parameters(),
                    agent.online_network.parameters(),
                ):
                    self.assertTrue(torch_equal(actual, expected))
        finally:
            env.close()


class GeneticAlgorithmCompatibilityTests(unittest.TestCase):
    def test_original_level_still_creates_genetic_population(self):
        pygame.init()
        surface = pygame.display.set_mode((screen_width, screen_height))
        level = Level(level_map, surface)
        self.assertEqual(len(level.player_collection.players), 170)
        level.run()
        self.assertEqual(len(level.player_collection.players), 170)
        pygame.quit()


def torch_equal(first, second):
    import torch

    return torch.equal(first.detach().cpu(), second.detach().cpu())


if __name__ == '__main__':
    unittest.main()
