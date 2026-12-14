import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

import numpy as np

from dqn_agent import DQNAgent, ReplayBuffer
from dqn_config import DQNConfig
from level_data import lvls
from smb_env import SMBEnv
from tiles import Ckpt
from train_dqn import evaluate_greedy_policy, should_save_validated_policy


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

    def test_reset_and_all_actions_return_valid_local_grid_observations(self):
        env = SMBEnv(level=2, max_episode_steps=50, observation_mode='local_grid')
        try:
            for action in range(6):
                observation, info = env.reset(seed=action)
                self.assertEqual(observation.shape, (375,))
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

    def test_pixel_observation_mode_skips_local_grid_and_returns_placeholder(self):
        env = SMBEnv(level=2, max_episode_steps=5, observation_mode='pixels')
        try:
            observation, _ = env.reset(seed=123)
            self.assertEqual(observation.shape, (1,))
            self.assertEqual(env.observation_space.shape, (1,))
            self.assertTrue(env.observation_space.contains(observation))
            with patch.object(env, '_get_local_semantic_grid', side_effect=AssertionError('unused grid computed')):
                next_observation, _, _, _, _ = env.step(0)
            self.assertEqual(next_observation.shape, (1,))
        finally:
            env.close()

    def test_pixel_frame_capture_reuses_static_terrain_and_returns_rgb(self):
        env = SMBEnv(level=2, max_episode_steps=5, observation_mode='pixels')
        try:
            env.reset(seed=123)
            cached_surface = env._masked_static_surface
            first = env.get_frame((84, 84))
            second = env.get_frame((84, 84))
            self.assertIs(env._masked_static_surface, cached_surface)
            self.assertEqual(first.shape, (84, 84, 3))
            self.assertEqual(first.dtype, np.uint8)
            self.assertEqual(second.shape, (84, 84, 3))
            self.assertIn((84, 84), env._frame_surfaces)
        finally:
            env.close()

    def test_legacy_state_observation_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'local_grid'):
            DQNConfig(observation_mode='state')
        with self.assertRaisesRegex(ValueError, 'local_grid'):
            SMBEnv(level=2, observation_mode='state')

    def test_local_grid_observation_shape_and_bounds(self):
        env = SMBEnv(level=2, max_episode_steps=20, observation_mode='local_grid')
        try:
            observation, _ = env.reset(seed=123)
            self.assertEqual(observation.shape, (375,))
            self.assertEqual(env.observation_space.shape, (375,))
            self.assertTrue(env.observation_space.contains(observation))
            self.assertTrue(np.isfinite(observation).all())
            local_grid = observation[12:].reshape(11, 11, 3)
            self.assertTrue(np.isin(local_grid, (0.0, 1.0)).all())
            next_observation, _, _, _, _ = env.step(0)
            self.assertTrue(env.observation_space.contains(next_observation))
        finally:
            env.close()

    def test_local_grid_tracks_player_center_cell_and_nearby_geometry(self):
        env = SMBEnv(level=2, max_episode_steps=20, observation_mode='local_grid')
        try:
            env.reset(seed=123)
            grid = env._get_local_semantic_grid()
            self.assertEqual(grid.shape, (11, 11, 3))
            # The grid is egocentric: moving the player by one tile shifts the
            # sampled neighborhood while retaining the fixed 11x11 shape.
            env.player.rect.x += 10
            shifted = env._get_local_semantic_grid()
            self.assertEqual(shifted.shape, (11, 11, 3))
            self.assertTrue(np.isfinite(shifted).all())
        finally:
            env.close()

    def test_held_jump_does_not_retrigger_while_airborne(self):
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

    def test_held_jump_action_retriggers_when_grounded(self):
        env = SMBEnv(level=2, max_episode_steps=20)
        try:
            env.reset()
            env.player.on_ground = True
            env.player.direction.y = 0
            env.step(3)

            env.player.on_ground = True
            env.player.direction.y = 0
            env.step(3)

            self.assertLess(env.player.direction.y, 0)
        finally:
            env.close()

    def test_held_jump_retriggers_when_wall_jump_cooldown_is_ready(self):
        env = SMBEnv(level=2, max_episode_steps=20)
        try:
            env.reset()
            env.player.on_ground = False
            env.player.on_left = True
            env.player.block_wall_jump = 0
            env.player.direction.update(0, 0)
            env._jump_held = True

            env.step(5)

            self.assertTrue(env.player.wall_jump_right)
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
            self.assertEqual(
                info['completion_speed_reward_accumulated'], 19.0
            )
            self.assertGreater(reward, 0)
            with self.assertRaises(RuntimeError):
                env.step(0)
        finally:
            env.close()

    def test_faster_goal_completion_earns_more_episode_reward(self):
        def complete_after_wait(wait_steps):
            config = DQNConfig(
                step_penalty=-0.01,
                completion_speed_bonus=1.0,
                distance_reward_scale=0.0,
                intermediate_checkpoint_reward=0.0,
            )
            env = SMBEnv(
                level=2,
                max_episode_steps=10,
                config=config,
            )
            try:
                env.reset(seed=0)
                step_results = [(False, None)] * wait_steps + [(True, None)]
                with patch.object(env.level, 'step_single', side_effect=step_results):
                    for _ in range(wait_steps + 1):
                        _, _, _, _, info = env.step(0)
                self.assertTrue(info['success'])
                return (
                    info['total_episode_reward'],
                    info['completion_speed_reward_accumulated'],
                )
            finally:
                env.close()

        fast_reward, fast_speed_reward = complete_after_wait(0)
        delayed_reward, delayed_speed_reward = complete_after_wait(4)
        self.assertEqual(fast_speed_reward, 9.0)
        self.assertEqual(delayed_speed_reward, 5.0)
        self.assertAlmostEqual(fast_reward - delayed_reward, 4.04)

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
            env.level.checkpoints.empty()
            env.level.checkpoints.add(
                Ckpt(env.player.rect.topleft, 10, 10, 'yellow')
            )
            _, first_reward, _, _, first_info = env.step(0)
            _, second_reward, _, _, second_info = env.step(0)
            self.assertGreater(first_reward, 190)
            self.assertLess(second_reward, 1)
            self.assertEqual(first_info['checkpoints_reached'], 1)
            self.assertEqual(second_info['checkpoints_reached'], 1)
            self.assertAlmostEqual(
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
            env.level.checkpoints.empty()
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
            env.level.checkpoints.empty()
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
        replay = ReplayBuffer(capacity=4, observation_size=375, seed=3)
        for action in range(4):
            state = np.full(375, action, dtype=np.float32)
            replay.add(state, action, float(action), state + 1, action == 3)
        states, actions, rewards, next_states, terminated = replay.sample(2)
        self.assertEqual(states.shape, (2, 375))
        self.assertEqual(next_states.shape, (2, 375))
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
        agent = DQNAgent(375, 6, config=config, device='cpu')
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
                restored = DQNAgent(375, 6, config=config, device='cpu')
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

    def test_checkpoint_rejects_different_reward_scale(self):
        old_config = DQNConfig(
            reward_scale=1.0,
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
            hidden_size=8,
        )
        new_config = DQNConfig(
            reward_scale=0.001,
            replay_capacity=2,
            batch_size=1,
            learning_starts=0,
            hidden_size=8,
        )
        old_agent = DQNAgent(375, 6, config=old_config, device='cpu')
        new_agent = DQNAgent(375, 6, config=new_config, device='cpu')
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'old-rewards.pt'
            old_agent.save_checkpoint(checkpoint, episode=1)
            with self.assertRaisesRegex(ValueError, 'reward scale'):
                new_agent.load_checkpoint(checkpoint)

    def test_policy_checkpoint_loads_for_inference_without_training_state(self):
        config = DQNConfig(
            replay_capacity=4,
            batch_size=1,
            learning_starts=1,
            hidden_size=8,
        )
        agent = DQNAgent(375, 6, config=config, device='cpu')
        metrics = {
            'episodes': 10,
            'successes': 9,
            'success_rate': 0.9,
            'average_completion_time_seconds': 4.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'best.pt'
            agent.save_policy_checkpoint(checkpoint_path, 20, metrics)
            import torch

            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            restored = DQNAgent(375, 6, config=config, device='cpu')
            restored.load_policy_checkpoint(checkpoint)

            self.assertEqual(restored.epsilon, 0.0)
            self.assertEqual(len(restored.replay_buffer), 0)
            self.assertEqual(checkpoint['validation'], metrics)
            for actual, expected in zip(
                restored.online_network.parameters(),
                agent.online_network.parameters(),
            ):
                self.assertTrue(torch_equal(actual, expected))
            with self.assertRaisesRegex(ValueError, 'inference-only'):
                restored.load_checkpoint(checkpoint_path)

    def test_greedy_validation_uses_deterministic_actions_and_reports_success(self):
        class ValidationEnv:
            metadata = {'render_fps': 60}

            def __init__(self):
                self.seeds = []

            def reset(self, seed):
                self.seeds.append(seed)
                self.current_seed = seed
                return np.zeros(375, dtype=np.float32), {}

            def step(self, action):
                return (
                    np.zeros(375, dtype=np.float32),
                    0.0,
                    True,
                    False,
                    {
                        'success': self.current_seed == 102,
                        'episode_length': 60,
                    },
                )

        class ValidationAgent:
            def __init__(self):
                self.exploration_flags = []

            def select_action(self, state, explore=True):
                self.exploration_flags.append(explore)
                return 0

        env = ValidationEnv()
        agent = ValidationAgent()
        result = evaluate_greedy_policy(agent, env, episodes=2, seed=101)

        self.assertEqual(env.seeds, [101, 102])
        self.assertEqual(agent.exploration_flags, [False, False])
        self.assertEqual(result['successes'], 1)
        self.assertEqual(result['success_rate'], 0.5)
        self.assertEqual(result['average_completion_time_seconds'], 1.0)

    def test_only_qualifying_improved_validation_replaces_best_policy(self):
        baseline = {
            'successes': 8,
            'success_rate': 0.8,
            'average_completion_time_seconds': 4.0,
        }
        self.assertFalse(should_save_validated_policy(baseline, None, 0.9))

        improved = {
            'successes': 9,
            'success_rate': 0.9,
            'average_completion_time_seconds': 4.5,
        }
        self.assertTrue(should_save_validated_policy(improved, None, 0.9))
        self.assertFalse(
            should_save_validated_policy(improved, improved, 0.9)
        )
        faster_tie = dict(improved, average_completion_time_seconds=4.0)
        self.assertTrue(
            should_save_validated_policy(faster_tie, improved, 0.9)
        )
        no_success = dict(improved, successes=0, success_rate=0.0)
        self.assertFalse(should_save_validated_policy(no_success, None, 0.0))




def torch_equal(first, second):
    import torch

    return torch.equal(first.detach().cpu(), second.detach().cpu())


if __name__ == '__main__':
    unittest.main()
