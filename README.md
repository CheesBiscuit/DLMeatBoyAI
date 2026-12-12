# SuperMeatBoyAI

Code for [this video](https://youtu.be/5BmET_okYVk) on teaching an AI how to play Super Meat Boy using genetic algorithms

[Great tutorial](https://www.youtube.com/playlist?list=PLZ1QII7yudbebDQ1Kiqdh1LNz6PavcptO) on how to use genetic algorithms with games in python

## Run modes

Each runnable entry point checks that its required libraries can be imported.
If a library is missing or fails to load, the dependency manager installs its
declared requirement with pip into the Python environment running the command.
This may require network access. To install everything up front, run from the
repository root:

```powershell
py -3 -m pip install -r requirements.txt
```

The existing genetic algorithm remains the default:

```powershell
py -3 main.py
```

Play manually with the arrow keys or A/D, and Space/Up/W to jump:

```powershell
py -3 play_manual.py --level 2
```

Train the independent DQN:

```powershell
py -3 train_dqn.py --level 2
```

Training is headless by default. Add `--render` to display every training frame.
Use `--episodes` and `--max-episode-steps` to override the defaults in
`dqn_config.py`. DQN checkpoints are stored under
`checkpoints/dqn/level_<N>/`; CSV statistics and plots go to
`logs/dqn/level_<N>/`. Training logs record successful completion time in
simulated seconds (`episode_length / render_fps`). The genetic algorithm
continues to use its existing `weights/` files.

Every 100 episodes, training evaluates the policy greedily (epsilon zero) on
10 fixed-seed episodes. It writes `best.pt` only when the validation success
rate is at least 90%; this compact policy checkpoint is for simulation.
`latest.pt` remains the full training checkpoint for resuming. Adjust validation
with `--validation-interval`, `--validation-episodes`, and
`--minimum-validation-success-rate`. If no policy reaches the threshold, no
validated `best.pt` is produced.
Repeated jump actions retrigger on landing (and when a wall jump is available),
so a greedy policy can keep requesting jumps without relying on epsilon
exploration to release and press the jump action.

Resume from the latest checkpoint for that level:

```powershell
py -3 train_dqn.py --level 2 --resume
```

Or resume from an explicit checkpoint path:

```powershell
py -3 train_dqn.py --level 2 --resume checkpoints/dqn/level_2/latest.pt
```

Evaluate a trained model with rendering and greedy (epsilon-zero) actions:

```powershell
py -3 evaluate.py --level 2 --episodes 5
```

Evaluation automatically prefers the newest validated `best.pt` for that
level. If none exists, it uses the newest `latest.pt` and prints a warning that
the policy has not passed greedy validation. An explicit `best.pt` path can
also be passed with `--checkpoint`.

Choose another level by passing `--level N` to the training, evaluation, or
manual-play command. The DQN uses a 12-value normalized observation, six
discrete actions, a two-hidden-layer Q-network, experience replay, and a
periodically synchronized target network. Episode limits are truncations, so
the agent still bootstraps across time limits. Its reward penalizes each step,
rewards progress toward the goal, and grants a completion bonus for unused
episode steps. After changing reward settings, train from scratch rather than
resuming a checkpoint with replay data collected under the old rewards. Model
checkpoints include the optimizer and training progress for resuming.

The DQN environment recognizes optional `{'type': 'checkpoint', 'x': ..., 'y': ...}`
objects in a level's `objects` list as one-time intermediate checkpoints. Their
list order defines the progression order. The current built-in levels do not
define intermediate checkpoints; their `T` tile is the completion goal.
The level editor also supports painting `y` tiles (press **Y**) as yellow
intermediate checkpoints; they are detected by the DQN like object checkpoints.

Raw reward values are configured in `dqn_config.py`: step penalty `-0.01`, death
penalty `-30`, intermediate checkpoint reward `+200`, final completion reward
`+1000`, completion speed bonus `+1` per remaining episode step, and distance
shaping scale `2.0`. All reward components are multiplied by `reward_scale`,
which defaults to `1.0` for both DQN models. Distance shaping tracks the next
unvisited checkpoint (then the finish) using the DQN discount factor.
Checkpoint progress is retained until the episode ends and is reset on the
next episode; the current game terminates on death rather than respawning
mid-episode. Training CSVs include
reward components, deaths, checkpoint progress, target distance, environment
steps, and simulated completion time. Existing CSV columns are upgraded with
defaults when resumed. Start fresh rather than resume an older checkpoint when
changing reward scales; checkpoint loading rejects a mismatched `reward_scale`
because its replay buffer contains differently scaled transitions. If the
standard log or checkpoint path already exists, a fresh run uses timestamped
subdirectories so it does not overwrite that run;
the checkpoint path is printed and can be passed to `--resume <CHECKPOINT>` to
continue it later. Checkpoint replacement retries brief file-lock errors,
which can occur when Windows temporarily scans or reads a checkpoint.

Run the DQN and genetic-algorithm smoke tests with:

```powershell
py -3 -m unittest discover -s tests
```

Reset genetic-algorithm weights and state-DQN checkpoints with the
confirmation-based utility:

```powershell
py -3 reset_progress.py --dry-run
py -3 reset_progress.py
```

The utility lists the exact files before confirmation. It leaves training logs,
pixel-DQN checkpoints, and rendered output untouched. Use `--yes` only when
running it non-interactively.

Train a separate CNN DQN directly from four stacked 84-by-84 RGB game frames
(the existing state-based DQN remains unchanged):

```powershell
py -3 train_pixel_dqn.py --level 2 --num-agents 10
```

`--num-agents` controls the number of parallel game instances sharing one
model and replay buffer (default `1`). Add `--render` to display the first
instance while all instances train. Pixel-model checkpoints and logs are stored
under `checkpoints/pixel_dqn/` and `logs/pixel_dqn/`; replay stores individual
RGB frames rather than duplicated frame stacks to limit memory use. RGB replay
uses about three times the frame storage of the previous grayscale format;
grayscale pixel-DQN checkpoints must be retrained because their network inputs
are incompatible. The model uses CUDA automatically when the installed
PyTorch build supports it; `--device cpu` and `--device cuda` can override
selection. If CUDA is unavailable, install a CUDA-enabled PyTorch build for
your Python and driver using the
[official PyTorch selector](https://pytorch.org/get-started/locally/).
Epsilon decays no lower than `0.3` until at least 3 of the latest 20 completed
episodes show progress (reach the goal/checkpoint or reduce distance to the
target by at least 10%). It then decays toward the usual `0.05` floor. Tune the
gate using `--epsilon-progress-floor`, `--epsilon-progress-window`,
`--epsilon-progress-episodes`, and `--epsilon-progress-distance-fraction`.
The pixel trainer logs successful completion time in simulated seconds in its
CSV and console output; the evaluator reports it too. A successful episode
also earns `completion_speed_bonus * unused_episode_steps`, so faster finishes
get a larger return. Set `--completion-speed-bonus` to tune this for CNN
training; changing it requires a fresh run rather than resuming a replay buffer
with rewards collected under the old bonus.
Pixel-DQN frames are semantic color masks: black background, white solid
surfaces/slopes, blue hazards, green goal, yellow intermediate checkpoints,
and a red player silhouette. The level artwork is excluded so decorative
background colors do not become model features. Yellow checkpoint cues are
enlarged in the CNN input so they remain visible after downscaling. Checkpoints
trained on earlier raw RGB or semantic-mask frames need a fresh run.

Pixel training runs greedy validation every 100 completed training episodes
and at the end of training, using 10 episodes with exploration disabled. It
saves a compact `best.pt` policy when the success rate is at least 90%;
`latest.pt` remains the full checkpoint used to resume training. Configure the
validation interval, episode count, and success threshold with
`--validation-interval`, `--validation-episodes`, and
`--minimum-validation-success-rate`. Pixel evaluation prefers the newest
validated `best.pt`; if none exists, it uses the newest `latest.pt` and warns
that the policy has not passed greedy validation.

Resume or evaluate the pixel model with:

```powershell
py -3 train_pixel_dqn.py --level 2 --resume --device cuda
py -3 evaluate_pixel_dqn.py --level 2 --episodes 5 --device cuda
```

Pixel evaluation is greedy by default. To introduce controlled action
randomness and see alternative routes, pass an exploration probability, for
example `--epsilon 0.1`.

Train a separate pixel-input PPO model with the same level, checkpoint,
statistics, validation, and rendering workflow:

```powershell
py -3 train_pixel_ppo.py --level 2 --num-agents 4
py -3 train_pixel_ppo.py --level 2 --resume
py -3 train_pixel_ppo.py --level 1 --initialize-from-dqn checkpoints/pixel_dqn/level_1/run_YYYYMMDD_HHMMSS/best.pt
py -3 evaluate_pixel_ppo.py --level 2 --episodes 5
py -3 evaluate_pixel_ppo.py --checkpoint checkpoints/pixel_ppo/level_1/run_YYYYMMDD_HHMMSS/best_sampled.pt --levels 1 2 3 --episodes 10
```

When `--resume` is used without a path, PPO searches checkpoint directories
for the newest `latest.pt` (restricted to `--level` when supplied). If no
checkpoint is found, it exits with a clear error instead of silently selecting
a default checkpoint location. An explicit path resumes that exact run.

PPO stores independent rollouts per parallel environment, uses generalized
advantage estimation, and updates a clipped actor-critic policy. Its
checkpoints and logs are kept separate from DQN under
`checkpoints/pixel_ppo/` and `logs/pixel_ppo/`; `latest.pt` resumes training
while `best.pt` and `best_sampled.pt` contain the best greedily validated and
sampled policies, respectively. Validation results are recorded in each run's
`validation.csv`.
Pixel-DQN and pixel-PPO use the same CNN encoder implementation; only their
algorithm-specific output heads and update procedures differ.
To initialize PPO from a validated pixel-DQN `best.pt`, use
`--initialize-from-dqn`. Matching CNN layers and the DQN action-value head are
copied into PPO's visual encoder and policy head; the critic starts at zero
value. This starts a fresh PPO run and cannot be combined with `--resume`.
Older DQN policies using `semantic_rgb_mask_v1` can initialize the current
mask version, but PPO will fine-tune those transferred weights.
The evaluator tests both sampled and greedy actions by default, records results
in `logs/pixel_ppo/evaluation_results.csv`, and accepts `--levels` to evaluate a
checkpoint on held-out levels without changing its training level. Use
`--policy-mode sampled` or `--policy-mode greedy` to select one behavior, and
`--render` to view episodes instead of running headless.
Tune rollout length and PPO updates with `--rollout-steps`, `--ppo-epochs`,
`--minibatch-size`, `--learning-rate`, `--clip-epsilon`,
`--value-loss-coefficient`, `--entropy-coefficient`, `--gae-lambda`, and
`--gamma`.
PPO also monitors the approximate KL divergence from the rollout policy and
stops the remaining update epochs when it exceeds `--target-kl` (default
`0.02`). Set `--target-kl 0` to disable this safeguard.
When resuming, the trainer restores the checkpoint's PPO and environment
configuration by default; only options explicitly supplied on the command line
override those saved values. The optimizer learning rate is synchronized with
the resolved configuration.
Pixel observations preserve the original game-frame aspect ratio: the scene is
scaled to fit inside 84-by-84 and letterboxed rather than stretched.
To run a measured training budget, set `--max-environment-steps`; the cap counts
all environment steps across agents and includes steps already taken by a
resumed checkpoint. For example, start with 100,000 total steps, then extend the
same run to 200,000 if validation and progress metrics are improving:

```powershell
py -3 train_pixel_ppo.py --level 2 --max-environment-steps 100000
py -3 train_pixel_ppo.py --level 2 --resume checkpoints/pixel_ppo/level_2/run_YYYYMMDD_HHMMSS/latest.pt --max-environment-steps 200000
```

Replace the example run directory with the checkpoint path printed when the
first training command starts.

The trainer runs sampled and greedy validation every 100 completed episodes
(10 episodes by default) and also validates when the step cap is reached.
Compare success rate and completion time across validations; if these stay flat
for several checks, stop and adjust training rather than extending the budget
without evidence of improvement.
