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
`logs/dqn/level_<N>/`. The genetic algorithm continues to use its existing
`weights/` files.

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

Choose another level by passing `--level N` to the training, evaluation, or
manual-play command. The DQN uses a 12-value normalized observation, six
discrete actions, a two-hidden-layer Q-network, experience replay, and a
periodically synchronized target network. Episode limits are truncations, so
the agent still bootstraps across time limits. Model checkpoints include the
optimizer and training progress for resuming.

The DQN environment recognizes optional `{'type': 'checkpoint', 'x': ..., 'y': ...}`
objects in a level's `objects` list as one-time intermediate checkpoints. Their
list order defines the progression order. The current built-in levels do not
define intermediate checkpoints; their `T` tile is the completion goal.
The level editor also supports painting `y` tiles (press **Y**) as yellow
intermediate checkpoints; they are detected by the DQN like object checkpoints.

Reward values are configured in `dqn_config.py`: step penalty `-0.01`, death
penalty `-30`, intermediate checkpoint reward `+200`, final completion reward
`+1000`, and distance shaping scale `2.0`. Distance shaping tracks the next
unvisited checkpoint (then the finish) using the DQN discount factor. Checkpoint
progress is retained until the episode ends and is reset on the next episode;
the current game terminates on death rather than respawning mid-episode.
Training CSVs include reward components, deaths, checkpoint progress, target
distance, and environment steps. Existing CSV columns are upgraded with
defaults when resumed. Start a fresh run after changing rewards rather than
resuming an older checkpoint, whose replay buffer contains transitions scored
with the old rewards. If the standard log or checkpoint path already exists, a
fresh run uses timestamped subdirectories so it does not overwrite that run;
the checkpoint path is printed and can be passed to `--resume <CHECKPOINT>` to
continue it later.

Run the DQN and genetic-algorithm smoke tests with:

```powershell
py -3 -m unittest discover -s tests
```
