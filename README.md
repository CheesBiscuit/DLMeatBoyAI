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

Train the MLP DQN (375-value local-grid observations):

```powershell
py -3 train_dqn.py --architecture mlp --level 2
```

Train the CNN DQN (four stacked 84x84 RGB semantic frames):

```powershell
py -3 train_dqn.py --architecture cnn --level 2 --num-agents 10
```

The older `train_pixel_dqn.py` command remains available as an equivalent
CNN-specific entry point.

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

Evaluate a trained model with rendering and greedy (epsilon-zero) actions.
For the MLP, `local_grid` is the only supported vector observation mode. It
combines the 12 original normalized player-state features with an egocentric
11x11x3 semantic tile grid (solid terrain, hazards, and the next objective),
for 375 inputs total. Evaluate it with:

```powershell
py -3 evaluate.py --level 2 --episodes 5
```

Evaluation automatically prefers the newest validated `best.pt` for that
level and observation mode. If none exists, it uses the newest `latest.pt` and
warns that the policy has not passed greedy validation. An explicit checkpoint
path can also be passed with `--checkpoint`.

Choose another level by passing `--level N` to the training, evaluation, or
manual-play command. The MLP accepts only the 375-value `local_grid` vector
observation described above. The CNN instead consumes four stacked 84x84 RGB
semantic game frames. Both use six discrete actions and a target network; the
MLP uses a two-hidden-layer Q-network, while the CNN uses its convolutional
network and frame-based replay buffer. Episode limits are truncations, so the
agent still bootstraps across time limits. Its reward penalizes each step,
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

Reset genetic-algorithm weights and MLP-DQN checkpoints with the
confirmation-based utility:

```powershell
py -3 reset_progress.py --dry-run
py -3 reset_progress.py
```

The utility lists the exact files before confirmation. It leaves training logs,
CNN-DQN checkpoints, and rendered output untouched. Use `--yes` only when
running it non-interactively.

Train a separate CNN DQN directly from four stacked 84-by-84 RGB game frames
(the existing state-based DQN remains unchanged):

```powershell
py -3 train_pixel_dqn.py --level 2 --num-agents 10
```

`--num-agents` controls the number of parallel game instances sharing one
model and replay buffer (default `1`). Add `--render` to display the first
instance while all instances train. Pixel-model checkpoints and logs are stored
under `checkpoints/pixel_dqn/level_<N>/run_<ID>/` and
`logs/pixel_dqn/level_<N>/run_<ID>/`; replay stores individual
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


## Training on the VSC GPU cluster

The VS Code Tunnel is an interactive development session; it does not itself
allocate a GPU for training. For long training runs, submit a Slurm batch job
from a compute-enabled cluster environment. The repository includes separate
GPU job scripts for the MLP and CNN:

```bash
sbatch --export=ALL,LEVEL=2,EPISODES=10000 SLURM/train_mlp.slurm
sbatch --export=ALL,LEVEL=2,EPISODES=10000,NUM_AGENTS=4 SLURM/train_cnn.slurm
```

To resume the newest checkpoint for that model and level, add
`,RESUME=auto` to the `--export` list. The scripts load the PyTorch CUDA and
matplotlib modules used in the VSC Lab 0 guide, request one GPU, and verify
that CUDA is available before starting training. They use the course WICE
account and short-test GPU partition shown in that guide. Before longer runs,
check current VSC course instructions and change the SBATCH partition and
wall-time directives to a production GPU partition and time limit available
to your account; the debug queue is intended for short tests.

See [SLURM/README.md](SLURM/README.md) for setup, submission, monitoring,
resuming and resource guidance. Do not install a generic PyTorch wheel over
the cluster's CUDA-enabled PyTorch module. The game environment still runs
primarily on the CPU, so GPU acceleration applies mainly to neural-network
computation rather than automatically accelerating every simulation step.
