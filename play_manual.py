import argparse

from dependency_manager import ensure_dependencies

ensure_dependencies('gymnasium', 'numpy', 'pygame')

import pygame

from dqn_config import DQNConfig
from smb_env import SMBEnv


def parse_args():
    parser = argparse.ArgumentParser(description='Play a level with keyboard controls.')
    parser.add_argument('--level', type=int, default=DQNConfig().level)
    parser.add_argument('--max-episode-steps', type=int, default=DQNConfig().max_episode_steps)
    return parser.parse_args()


def current_action():
    keys = pygame.key.get_pressed()
    left = keys[pygame.K_LEFT] or keys[pygame.K_a]
    right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
    jump = keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w]
    if jump:
        if left:
            return 4
        if right:
            return 5
        return 3
    if left:
        return 1
    if right:
        return 2
    return 0


def main():
    args = parse_args()
    env = SMBEnv(
        level=args.level,
        render_mode='human',
        max_episode_steps=args.max_episode_steps,
    )
    try:
        env.reset()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
            _, _, terminated, truncated, info = env.step(current_action())
            env.render()
            if terminated or truncated:
                print(
                    f"Episode ended: success={info['success']}, "
                    f"steps={info['episode_length']}, "
                    f"reward={info['total_episode_reward']:.2f}"
                )
                env.reset()
    finally:
        env.close()


if __name__ == '__main__':
    main()
