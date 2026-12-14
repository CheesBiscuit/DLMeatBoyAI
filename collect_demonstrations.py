"""Collect successful trajectories from a validated MLP- or pixel-DQN policy."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dqn_agent import DQNAgent
from dqn_config import DQNConfig
from pixel_dqn import PixelDQNAgent, PixelFrameStack, FRAME_SIZE
from smb_env import SMBEnv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("mlp", "cnn"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Validated DQN best.pt policy checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=0.05, help="Small epsilon exploration to diversify demonstrations")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.episodes <= 0 or not 0 <= args.epsilon <= 1:
        raise ValueError("episodes must be positive and epsilon must be in [0, 1]")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    env = SMBEnv(level=args.level, max_episode_steps=args.max_episode_steps,\n                observation_mode='pixels' if args.architecture == 'cnn' else 'local_grid')
    try:
        config = DQNConfig(level=args.level, max_episode_steps=args.max_episode_steps)
        if args.architecture == "mlp":
            if checkpoint.get("checkpoint_type") != "dqn_policy":
                raise ValueError("MLP collection requires a validated DQN policy checkpoint")
            agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, config=config, device="cpu")
        else:
            if checkpoint.get("model_type") != "pixel_dqn" or checkpoint.get("checkpoint_type") != "policy":
                raise ValueError("CNN collection requires a validated pixel-DQN policy checkpoint")
            agent = PixelDQNAgent(env.action_space.n, config=config, device="cpu")
        agent.load_policy_checkpoint(checkpoint)
        agent.epsilon = args.epsilon
        observations, actions, episode_ids, episode_lengths = [], [], [], []
        successful = 0
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if args.architecture == "cnn" else None
            state = stack.frames.copy() if stack is not None else observation.copy()
            episode_obs, episode_actions = [], []
            terminated = truncated = False
            info = {}
            while not (terminated or truncated):
                action = agent.select_action(state, explore=True)
                episode_obs.append(state.copy())
                episode_actions.append(action)
                observation, _, terminated, truncated, info = env.step(action)
                state = stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE))) if stack is not None else observation.copy()
            if info.get("success"):
                successful += 1
                observations.extend(episode_obs)
                actions.extend(episode_actions)
                episode_ids.extend([episode] * len(episode_actions))
                episode_lengths.append(len(episode_actions))
            print(f"Episode {episode + 1}/{args.episodes}: success={bool(info.get('success'))}, steps={len(episode_actions)}")
        if not observations:
            raise RuntimeError("No successful demonstrations were collected. Train and validate DQN first, or increase episodes.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output,
            observations=np.asarray(observations, dtype=np.uint8 if args.architecture == "cnn" else np.float32),
            actions=np.asarray(actions, dtype=np.int64), episode_ids=np.asarray(episode_ids, dtype=np.int64),
            episode_lengths=np.asarray(episode_lengths, dtype=np.int64), architecture=np.asarray(args.architecture),
            action_count=np.asarray(env.action_space.n), level=np.asarray(args.level),
            source_checkpoint=np.asarray(str(args.checkpoint)), successful_episodes=np.asarray(successful))
        print(f"Saved {successful} successful episodes / {len(actions)} transitions to {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
