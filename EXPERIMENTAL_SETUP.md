# Reinforcement-learning research protocol

This document describes the planned experimental comparison. It is separate
from the project README: the README explains how to install, train and evaluate
the maintained agents; this file records the research questions, comparison
conditions and reporting requirements.

## Model status

The maintained entry points implement four combinations:

1. **DQN + MLP** using the `local_grid` vector observation (375 float values).
2. **DQN + CNN** using four stacked semantic RGB frames (84 x 84 pixels per
   frame, three colour channels per frame).
3. **PPO + MLP** using the same local-grid vector representation.
4. **PPO + CNN** using four stacked semantic RGB frames and a shared
   actor-critic network.

The unified entry point is `train.py`; PPO can also be trained directly with
`train_ppo.py`. The CNN encoder is shared as an implementation component,
but DQN and PPO maintain separate model parameters and training algorithms.

The former 12-input, state-only MLP observation is not a maintained mode or a
currently runnable baseline. The 12 original player-state features remain in
the MLP observation as part of the 375-value vector; they are concatenated
with the local semantic grid.

## Implemented observation representations

### DQN + MLP: local-grid vector

The MLP receives a 375-value vector consisting of 12 normalized player-state
features followed by an 11 x 11 x 3 egocentric semantic grid, flattened in
NumPy C order.

The 12 state features encode:

- normalized player-centre position;
- horizontal and vertical movement direction;
- ground, left-wall, right-wall and ceiling contact flags;
- normalized horizontal and vertical offsets to the finish goal;
- normalized distance to the nearest hazard; and
- the sign of the horizontal goal offset.

The local grid is centred on the tile containing the player's centre and
aligned to the environment's 10-pixel tile coordinates. Its three binary
channels represent:

1. solid terrain, including coarse occupancy for diagonal/slope tiles;
2. hazards; and
3. the next unvisited checkpoint, or the finish goal when no checkpoint
   remains.

This is a local observation, not a complete level map. Geometry outside the
11 x 11 window is not supplied. Slopes are represented as occupied tile cells,
not exact polygons, so the grid is a coarse symbolic representation rather
than a lossless geometry encoding.

### DQN + CNN: stacked semantic RGB frames

The CNN receives four consecutive semantic RGB frames. Each frame is resized
to 84 x 84 pixels and stored as uint8 RGB data; the model input shape is
`(4, 3, 84, 84)`. The semantic image distinguishes background, solid terrain,
hazards, goal, checkpoints and player using the environment's colour mask.

The four-frame stack provides recent visual history, unlike the MLP's
single-step vector observation. The two DQN agents therefore do not receive
identical observations.

## Experimental questions

The implemented comparison has two related questions:

1. How do DQN + MLP and DQN + CNN compare when trained on the same level and
   evaluated under the same environment conditions?
2. How do PPO + CNN and DQN + CNN compare when the visual preprocessing and
   CNN feature-extractor architecture are held constant?

The first comparison changes both the observation representation and the
network architecture. It measures the combined effect of those choices; it
does not isolate the effect of MLP versus CNN architecture alone.

The second comparison is intended to isolate the learning algorithm more
cleanly. PPO and DQN use the same semantic-frame preprocessing and reusable
CNN feature-extractor implementation, but have separately trained weights.
Hold environment and evaluation conditions constant; report that the
algorithm-specific optimization and update schedules remain different.

## Controls and reporting protocol

For every comparison:

- Use the same level data, game physics, action space, reward definition and
  episode-step limit.
- Set and record the training seed for every independent run. Use multiple
  independent seeds; do not report a single run as representative.
- Compare learning against total environment interaction steps, not episode
  count alone. This matters particularly when the CNN trainer uses multiple
  parallel environments.
- Use the same evaluation protocol and held-out evaluation seeds for all
  agents. PPO supports a fixed validation seed through `--validation-seed`.
  The DQN evaluation scripts should also expose explicit evaluation seeds
  before final cross-algorithm results are reported.
- Evaluate policies without exploration for the primary results. If additional
  stochastic evaluation is useful, report it separately and state its
  exploration setting.
- Report mean and standard deviation across independent training seeds.
  Include success rate, episode return, completion time for successful
  episodes, deaths and checkpoints reached. Plot learning curves against
  environment steps.
- Save the exact code revision, model configuration, training seed,
  evaluation seeds, checkpoint and metric files for each run.

Do not assume the current default hyperparameters are already matched. The
MLP and CNN trainers have different replay-buffer and batch-size defaults.
Before claiming a controlled comparison, select and record the settings for
each model and make the relevant settings comparable where the algorithms
permit. Where a setting is architecture- or algorithm-specific, document the
difference rather than forcing an artificial match.

## Current implementation and validation notes

- The MLP observation mode is `local_grid` only. The old `state` mode and
  its training/evaluation commands are no longer supported.
- The unified training entry point is `train.py`; choose the algorithm with
  `--algorithm dqn|ppo` and the representation with
  `--architecture mlp|cnn`.
- The current CNN evaluator is `evaluate_pixel_dqn.py`; the MLP evaluator is
  `evaluate.py`.
- PPO + MLP and PPO + CNN are implemented through `train_ppo.py`; use
  `train.py --algorithm ppo --architecture mlp|cnn` for unified dispatch.
- PPO logs policy/value losses, entropy, approximate KL, clip fraction,
  epochs completed, KL early stops and optimizer update counts to its episode
  CSV. It preserves the best observed greedy policy separately from a policy
  that meets the configured reliability threshold.
- The project unit tests were most recently reported as passing by the
  project owner. GPU/Slurm training has not yet been verified on the VSC
  cluster, so cluster execution should be treated as untested until a real
  Slurm job completes successfully.
