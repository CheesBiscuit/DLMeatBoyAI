# Reinforcement-learning comparison: implementation notes

## Current implemented change: enriched DQN MLP observation

The environment now supports two flat-vector observation modes:

- `state`: the original 12 normalized player-state features (kept as the
  compatibility baseline for existing checkpoints).
- `local_grid`: the same 12 features followed by an 11 x 11 x 3 egocentric
  semantic grid, flattened in NumPy C order. The total input size is 375.

The local grid is aligned to the environment's 10-pixel tile coordinates and
centred on the tile containing the player's centre. Its channels are:

1. Solid terrain, including coarse occupancy for diagonal/slope tiles.
2. Hazards, including the occupied rectangle of a hazard.
3. The next unvisited checkpoint, or the finish goal if no checkpoint remains.

All grid values are binary (0 or 1). The player position, velocity, contact
flags, goal-relative offsets, nearest-hazard distance, and horizontal goal
direction remain in the original 12-value state vector.

The grid is intentionally a *local* observation, not a complete map. Geometry
outside the 11 x 11 window is not supplied to this MLP. Slopes are represented
as occupied tile cells rather than exact polygons; this is a coarse symbolic
representation, not a lossless geometry encoding.

## Commands

Train the original 12-input MLP baseline:

```bash
python train_dqn.py --level 2 --observation-mode state
```

Train the enriched 375-input MLP:

```bash
python train_dqn.py --level 2 --observation-mode local_grid
```

Evaluate the enriched MLP:

```bash
python evaluate.py --level 2 --observation-mode local_grid --episodes 100
```

The two modes write checkpoints and logs to separate locations. The original
`state` paths are unchanged. `local_grid` runs are stored beneath
`checkpoints/dqn/level_<N>/local_grid/` and `logs/dqn/level_<N>/local_grid/`.

## Planned comparison

The three principal models remain:

1. DQN + MLP using `local_grid` (375 inputs).
2. DQN + CNN using the existing four-frame semantic RGB input.
3. PPO + CNN using the same semantic RGB preprocessing and CNN feature
   extractor as the pixel DQN, with separate actor and critic heads.

Keep the original 12-input DQN MLP as an additional baseline, not as a fourth
principal model. Use identical level data, physics, action space, reward
configuration, episode limit, and evaluation seeds. Compare learning against
environment timesteps, not just episode count. Run multiple independent seeds
and report mean and standard deviation. The local-grid MLP and pixel CNN do not
receive identical observations, so their comparison measures the combined
effect of observation representation and architecture. DQN-CNN versus PPO-CNN
is the cleaner algorithm comparison when preprocessing and feature extraction
are held constant.

## Validation status

The changed Python files pass `compileall`. The unit test suite could not be
executed in the build environment because `pygame` is not installed there.
Run `python -m pip install -r requirements.txt` and then
`python -m unittest discover -s tests` locally to execute the tests.
