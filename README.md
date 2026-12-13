# SuperMeatBoyAI — MLP and CNN DQN

This repository trains and evaluates two Deep Q-Network (DQN) agents to play
Super Meat Boy-style platform levels:

- **MLP-DQN** observes a 375-value vector: 12 normalized player-state values
  plus an egocentric 11x11x3 semantic tile grid.
- **CNN-DQN** observes four stacked 84x84 RGB semantic game frames.

Both agents use six discrete actions, a target network, replay-based learning,
greedy validation, and PyTorch checkpoints. The game simulation and rendering
are shared between the two agents.

## Install

Install the dependencies into the Python environment you intend to use:

```bash
python -m pip install -r requirements.txt
```

On Windows, the equivalent command is:

```powershell
py -3 -m pip install -r requirements.txt
```

## Train

Train the MLP:

```bash
python train_dqn.py --architecture mlp --level 2 --episodes 10000
```

Train the CNN:

```bash
python train_dqn.py --architecture cnn --level 2 --episodes 10000 --num-agents 4
```

Training is headless by default. Add `--render` to display the first training
environment. The CNN trainer can run multiple environment instances with
`--num-agents`; they share one model and replay buffer.

Start a fresh run by omitting `--resume`. Each fresh run gets its own
timestamped output directory. Resume the newest run for that model and level
with:

```bash
python train_dqn.py --architecture mlp --level 2 --resume
python train_dqn.py --architecture cnn --level 2 --resume
```

You can also pass an explicit `latest.pt` path to `--resume`. Do not resume
from `best.pt`: it is a compact inference-only checkpoint, while
`latest.pt` contains the optimizer, replay buffer and training progress.

## Evaluate

Evaluate an MLP checkpoint:

```bash
python evaluate.py --level 2 --episodes 5
```

Evaluate a CNN checkpoint:

```bash
python evaluate_pixel_dqn.py --level 2 --episodes 5
```

Evaluation prefers the newest validated `best.pt` checkpoint for that level.
If no validated policy exists, it falls back to `latest.pt` and warns that
the checkpoint has not passed greedy validation. Use `--checkpoint` to
select a specific checkpoint. CNN evaluation accepts `--device auto|cpu|cuda`
and `--epsilon` for controlled action randomness.

## Checkpoints and metrics

- MLP checkpoints: `checkpoints/dqn/level_<N>/local_grid/run_<ID>/`
- CNN checkpoints: `checkpoints/pixel_dqn/level_<N>/run_<ID>/`
- Training CSVs and plots are written under the corresponding `logs/`
  directories.

`latest.pt` is the resumable training checkpoint. `best.pt` is saved only
when greedy validation meets the configured success-rate threshold. Training
records episode reward, length, success, completion time, checkpoints, deaths,
epsilon and loss.

The MLP accepts only the 375-value `local_grid` observation. The CNN uses
four stacked semantic RGB frames (solid terrain, hazards, goal, checkpoints
and player). These input representations are not interchangeable; do not
load an MLP checkpoint into the CNN or vice versa. Start a fresh run after
changing reward settings or observation representation.

## Research comparison

The research plan compares the implemented MLP-DQN and CNN-DQN, and proposes
a future PPO-CNN experiment. PPO-CNN is not implemented yet. The experimental
protocol, observation details, comparison controls and reporting requirements
are documented in [EXPERIMENTAL_SETUP.md](EXPERIMENTAL_SETUP.md).

## VSC GPU training with Slurm

A VS Code Tunnel is for interactive development; it does not allocate a GPU
for long-running training. Submit a Slurm batch job to request a GPU:

```bash
sbatch --export=ALL,LEVEL=2,EPISODES=10000 SLURM/train_mlp.slurm
sbatch --export=ALL,LEVEL=2,EPISODES=10000,NUM_AGENTS=4 SLURM/train_cnn.slurm
```

Add `,RESUME=auto` to the export list to resume the latest checkpoint.
The Slurm scripts load the PyTorch CUDA and matplotlib modules from the VSC
Lab 0 example, request a GPU and fail before training if CUDA is unavailable.
They contain the example WICE account and short-test GPU partition from the
guide. Check the current VSC course instructions and change the partition and
wall time for longer runs according to the resources available to your account.

See [SLURM/README.md](SLURM/README.md) for setup, job monitoring, resource
guidance and troubleshooting. Environment simulation remains primarily on
the CPU; the GPU accelerates neural-network computation, not automatically
every game step.

## Manual play and tests

Play a level with the keyboard:

```bash
python play_manual.py --level 2
```

Run the unit tests:

```bash
python -m unittest discover -s tests
```

Reset MLP-DQN checkpoints (this does not delete logs or CNN checkpoints):

```bash
python reset_progress.py --dry-run
python reset_progress.py
```

The reset utility lists the files first and asks for confirmation before
deleting them.
