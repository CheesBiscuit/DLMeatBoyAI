import csv
import statistics
from pathlib import Path

import torch

from pixel_dqn import FRAME_SIZE, PixelFrameStack


VALIDATION_FIELDS = (
    'episode',
    'environment_steps',
    'policy_mode',
    'episodes',
    'successes',
    'success_rate',
    'average_reward',
    'average_episode_length',
    'average_completion_time_seconds',
)


def evaluate_policy(agent, env, episodes, seed, deterministic, render=False):
    successful_completion_times = []
    successes = 0
    rewards = []
    episode_lengths = []
    cpu_rng_state = None
    cuda_rng_states = None
    if not deterministic:
        cpu_rng_state = torch.get_rng_state()
        if torch.cuda.is_available():
            cuda_rng_states = torch.cuda.get_rng_state_all()
        torch.manual_seed(seed)

    try:
        for episode_index in range(episodes):
            env.reset(seed=seed + episode_index)
            stack = PixelFrameStack(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
            state = stack.frames.copy()
            terminated = False
            truncated = False
            info = {}
            episode_reward = 0.0
            while not (terminated or truncated):
                action, _, _ = agent.act(
                    state,
                    deterministic=deterministic,
                )
                _, reward, terminated, truncated, info = env.step(action)
                state = stack.append(env.get_frame((FRAME_SIZE, FRAME_SIZE)))
                episode_reward += reward
                if render:
                    env.render()
            rewards.append(episode_reward)
            episode_lengths.append(info['episode_length'])
            if info['success']:
                successes += 1
                successful_completion_times.append(
                    info['episode_length'] / env.metadata['render_fps']
                )
    finally:
        if cpu_rng_state is not None:
            torch.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)

    return {
        'episodes': episodes,
        'successes': successes,
        'success_rate': successes / episodes,
        'average_reward': statistics.fmean(rewards),
        'average_episode_length': statistics.fmean(episode_lengths),
        'average_completion_time_seconds': (
            statistics.fmean(successful_completion_times)
            if successful_completion_times
            else None
        ),
    }


def write_validation_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=VALIDATION_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({field: result.get(field) for field in VALIDATION_FIELDS})
        file.flush()
