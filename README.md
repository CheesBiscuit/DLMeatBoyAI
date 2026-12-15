# SuperMeatBoyAI — MLP/CNN DQN and PPO

This repository trains and evaluates four reinforcement-learning experiments
for Super Meat Boy-style platform levels:

- **MLP-DQN** observes a 375-value vector: 12 normalized player-state values
  plus an egocentric 11x11x3 semantic tile grid.
- **CNN-DQN** observes four stacked 84x84 RGB semantic game frames.
- **MLP-PPO** uses the local-grid vector with a shared actor-critic MLP.
- **CNN-PPO** uses four stacked semantic RGB frames with a shared actor-critic CNN.

All four use the same six-action game environment and reward design. DQN and PPO
have separate algorithm-specific agents, configurations, and checkpoints.

## Install

Install the dependencies into the Python environment you intend to use:

```bash
python -m pip install -r requirements.txt
```

On Windows:

```powershell
py -3 -m pip install -r requirements.txt
```

## Train

Use the unified entry point to select algorithm and architecture:

```bash
python train.py --algorithm dqn --architecture mlp --level 2 --episodes 10000
python train.py --algorithm dqn --architecture cnn --level 2 --episodes 10000
python train.py --algorithm ppo --architecture mlp --level 2 --episodes 10000
python train.py --algorithm ppo --architecture cnn --level 2 --episodes 10000
```

DQN remains the default, so the existing `train_dqn.py` commands continue to
work. The CNN DQN trainer also supports `--num-agents` for parallel game
instances sharing one model and replay buffer. PPO is also available directly
through `train_ppo.py`; it accepts `--device auto|cpu|cuda`,
`--rollout-steps`, `--ppo-epochs`, `--minibatch-size`, and
`--learning-rate`.

Training is headless by default. Add `--render` to display the game.
Each fresh run receives its own timestamped output directory. Resume the newest
run with `--resume`, or pass an explicit `latest.pt` path. Do not resume from
`best.pt`: it is an inference-only validated policy.

## Evaluate

The existing DQN evaluation scripts remain available:

```bash
python evaluate.py --level 2 --episodes 5
python evaluate_pixel_dqn.py --level 2 --episodes 5
```

PPO training runs greedy validation and saves `best.pt` only when the
configured success-rate threshold is reached. A dedicated PPO evaluation
command can be added separately; PPO policies can already be loaded through
the agent's policy-checkpoint API.

## Checkpoints and metrics

- MLP-DQN: `checkpoints/dqn/level_<N>/local_grid/run_<ID>/`
- CNN-DQN: `checkpoints/pixel_dqn/level_<N>/run_<ID>/`
- MLP-PPO: `checkpoints/mlp_ppo/level_<N>/run_<ID>/`
- CNN-PPO: `checkpoints/cnn_ppo/level_<N>/run_<ID>/`

Training CSVs and plots are written under the corresponding `logs/`
directories. `latest.pt` is the resumable training checkpoint; `best.pt`
contains a validated inference policy.

The MLP accepts only the 375-value `local_grid` observation. The CNN uses
four stacked semantic RGB frames (solid terrain, hazards, goal, checkpoints
and player). These input representations are not interchangeable; do not load
an MLP checkpoint into the CNN or vice versa. Start a fresh run after changing
reward settings or observation representation.

## Research comparison

Compare the four combinations using the same level, reward settings,
environment-step budget, evaluation seeds, and greedy evaluation protocol.
Report success rate, reward, episode length, completion time, and wall-clock
training time across multiple random seeds. Treat DQN-to-PPO checkpoint
transfer as a separate experiment, not as a baseline.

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
guidance and troubleshooting. Environment simulation remains primarily on the
CPU; the GPU accelerates neural-network computation, not automatically
every game step.

## Manual play and tests

Play a level with the keyboard:

```bash
python play_manual.py --level 2
```

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

Reset MLP-DQN checkpoints (this does not delete logs or CNN checkpoints):

```bash
python reset_progress.py --dry-run
python reset_progress.py
```

The reset utility lists the files first and asks for confirmation before
deleting them.


## Proposal research pipeline: DQN → behavioral cloning → PPO

The proposal's sequential-learning experiment is implemented in the research branch. First train a DQN policy, collect successful trajectories, train a supervised behavioral-cloning policy, and initialize PPO from that policy:

```bash
python collect_demonstrations.py --architecture cnn --level 1 --checkpoint checkpoints/pixel_dqn/level_1/run_<RUN_ID>/best.pt --episodes 500 --output data/demonstrations/level1_cnn.npz
python train_bc.py --dataset data/demonstrations/level1_cnn.npz --output checkpoints/behavioral_cloning/level1_cnn.pt
python evaluate_bc.py --checkpoint checkpoints/behavioral_cloning/level1_cnn.pt --level 1 --episodes 50
python train.py --algorithm ppo --architecture cnn --level 1 --initialize-from-bc checkpoints/behavioral_cloning/level1_cnn.pt
python evaluate_ppo.py --checkpoint checkpoints/cnn_ppo/level_1/run_<RUN_ID>/best_observed.pt --episodes 50 --seed 9000
```

The collector retains successful episodes only and records source-checkpoint metadata. Behavioral cloning supports both MLP and CNN observations. PPO initialization loads the complete actor-critic weights from BC and creates a fresh PPO optimizer; subsequent learning uses PPO's on-policy updates. See [RESEARCH_PIPELINE.md](RESEARCH_PIPELINE.md) for the full protocol, fair baselines, metrics, and limitations.


## Poster graphs

DQN (MLP/CNN) and PPO training runs refresh `training_metrics.png` every 25
episodes by default (configurable with `--plot-interval`). The CSV episode log
is retained beside the figure. Behavioral cloning writes
`<output>_metrics.csv` and `<output>_training.png` during training, showing
training/validation loss and action-prediction accuracy.

Greedy evaluation scripts save per-episode CSVs. After evaluating the methods
with the same level and held-out seed list, create the poster comparison charts:

```bash
python plot_poster_comparison.py \
  --evaluation DQN=evaluation/dqn_cnn_evaluation.csv \
  --evaluation PPO=evaluation/ppo_evaluation.csv \
  --evaluation BC=evaluation/bc_evaluation.csv \
  --evaluation DQN-BC-PPO=evaluation/bc_ppo_seed0.csv
```

This creates `poster_success_rate.png`, `poster_completion_time.png`, and
`poster_summary.csv` under `poster_graphs/`. Completion time is calculated
only over successful episodes; the summary also reports the number of successes.
Use greedy evaluation CSVs, not exploratory training episodes, for the poster's
final method comparison. The BC training accuracy graph measures action
imitation, not game completion.

## Faster CNN rollouts

CNN workflows now request the pixel-only environment observation mode. This avoids computing the unused 375-value local-grid observation on every step. Static terrain masks and the MLP semantic terrain grid are precomputed when a level is loaded, and the 84×84 scaling surface is reused between frames. Keep rendering disabled during training (the default); enabling `--render` intentionally limits the loop to the display frame rate.

## Automated multi-level research run

Run a balanced comparison of all four maintained agents (DQN/PPO x MLP/CNN)
without training all eight levels:

```powershell
python run_research_experiment.py
```

The default matrix is **3 levels (1, 2, 3) x 2 training seeds x 4 agents = 24
training runs**. Each run is trained in resumable 100-episode chunks, in
round-robin order, for at most 1,000 episodes. The default training wall-clock
budget is 3.5 hours; evaluation and report generation happen after the
training budget. A run stops early once its trainer has saved a policy that
meets the 90% greedy-validation threshold. If the time budget expires, the
runner evaluates every checkpoint already produced and records incomplete or
unvalidated runs rather than silently presenting them as successful.

Useful options:

```powershell
python run_research_experiment.py --levels 1,2,3 --seeds 0,1 --max-hours 3.5
python run_research_experiment.py --levels 1,4,7 --seeds 0,1 --episodes 1500
python run_research_experiment.py --dry-run
```

Results are written under `research_results/full_run/`: per-run greedy
evaluation CSVs, seed-aggregated evaluations, `research_summary.csv`,
`run_manifest.json`, and per-level poster graphs. Only threshold-validated
policies enter the poster comparison; available but unvalidated checkpoints
are still evaluated and clearly marked in the summary. The manifest records
the selected levels/seeds, run status, checkpoints and training time. Existing model hyperparameters are retained as the baseline;
rendering is disabled, training plots are refreshed infrequently, and
validation uses one episode because the current environment's reset/gameplay
is deterministic. The CNN-DQN parallel-environment count defaults to one;
increase `--num-agents` only after benchmarking throughput on your machine.

The 3.5-hour limit applies to the training phase, not final evaluation. It is
a soft limit: the current training chunk is allowed to finish so the trainer
can save a consistent checkpoint. A time-limited or episode-capped run is not
automatically a satisfactory result; check `checkpoint_status` and the
per-method success rates before using the results in a poster. This runner
compares the four scratch-trained baselines; the separate DQN -> behavioral
cloning -> PPO proposal pipeline remains a distinct experiment.

