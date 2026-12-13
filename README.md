# SuperMeatBoyAI — MLP/CNN DQN and PPO

This repository supports four reinforcement-learning experiments:

- **MLP-DQN** observes a 375-value vector: 12 normalized player-state values
  plus an egocentric 11x11x3 semantic tile grid.
- **CNN-DQN** observes four stacked 84x84 RGB semantic game frames.
- **MLP-PPO** uses the local-grid vector with a shared actor-critic MLP.
- **CNN-PPO** uses four stacked semantic RGB frames with a shared actor-critic CNN.

All four use the same six-action game environment and reward design. DQN and PPO
have separate algorithm-specific agents, configurations, and checkpoints.

## Install

```bash
python -m pip install -r requirements.txt
```

On Windows:

```powershell
py -3 -m pip install -r requirements.txt
```

## Train

The unified entry point selects the algorithm and architecture:

```bash
python train.py --algorithm dqn --architecture mlp --level 2 --episodes 10000
python train.py --algorithm dqn --architecture cnn --level 2 --episodes 10000
python train.py --algorithm ppo --architecture mlp --level 2 --episodes 10000
python train.py --algorithm ppo --architecture cnn --level 2 --episodes 10000
```

DQN remains the default, so existing calls to `train_dqn.py` continue to work.
PPO also has a direct entry point, `train_ppo.py`. Add `--render` to display
the game. PPO supports `--device auto|cpu|cuda`, `--rollout-steps`,
`--ppo-epochs`, `--minibatch-size`, and `--learning-rate`.

Each fresh run receives its own timestamped output directory. Resume the newest
run by adding `--resume`, or provide an explicit `latest.pt` path. Do not
resume from `best.pt`: it is an inference-only validated policy.

## Evaluation and checkpoints

The existing DQN evaluation scripts remain available:
`evaluate.py` for MLP-DQN and `evaluate_pixel_dqn.py` for CNN-DQN.
PPO training runs greedy validation and saves `best.pt` only when the configured
success-rate threshold is reached. PPO checkpoints are kept separately:

- `checkpoints/mlp_ppo/level_<N>/`
- `checkpoints/cnn_ppo/level_<N>/`

DQN checkpoints remain under `checkpoints/dqn` and `checkpoints/pixel_dqn`.
Training CSVs and plots are written under the corresponding `logs/` paths.

## Research comparison

Compare the four combinations using the same level, reward settings, training
environment-step budget, evaluation seeds, and greedy evaluation protocol.
Report success rate, reward, episode length, completion time, and wall-clock
training time across multiple random seeds. Treat DQN-to-PPO checkpoint transfer
as a separate experiment, not as a baseline.

## Manual play and tests

```bash
python play_manual.py --level 2
python -m unittest discover -s tests -v
```
