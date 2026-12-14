# Research pipeline: DQN → behavioral cloning → PPO

## Research question

Does initializing PPO from successful DQN behavior through supervised behavioral cloning improve greedy level-completion reliability and completion speed compared with PPO trained from scratch?

## Experimental groups

1. **DQN**: train and evaluate a DQN policy. This is the demonstration source and a standalone baseline.
2. **PPO scratch**: train PPO from its standard random initialization.
3. **DQN → BC → PPO**: collect successful DQN trajectories, train a policy with supervised action prediction, then initialize PPO's actor-critic network from that policy. The value head is initialized from the BC network too; PPO then updates the full actor-critic network with its own on-policy rollouts.

Use the CNN path as the primary visual experiment and MLP as a secondary observation-representation comparison. Do not mix MLP and CNN checkpoints or datasets.

## Commands (example: level 1, CNN)

Train a pixel DQN and wait until it produces a validated best.pt policy:

```bash
python train.py --algorithm dqn --architecture cnn --level 1 --episodes 10000
```

Collect successful demonstrations. The collector uses a small epsilon by default to diversify successful action sequences; only completed episodes enter the dataset:

```bash
python collect_demonstrations.py --architecture cnn --level 1 --checkpoint checkpoints/pixel_dqn/level_1/run_<RUN_ID>/best.pt --episodes 500 --epsilon 0.05 --output data/demonstrations/level1_cnn.npz
```

Train and evaluate the behavioral-cloning policy:

```bash
python train_bc.py --dataset data/demonstrations/level1_cnn.npz --output checkpoints/behavioral_cloning/level1_cnn.pt --epochs 30 --device auto
python evaluate_bc.py --checkpoint checkpoints/behavioral_cloning/level1_cnn.pt --level 1 --episodes 50 --seed 9000
```

Initialize PPO from the BC policy. The PPO optimizer is newly created; PPO does not inherit the BC optimizer state:

```bash
python train.py --algorithm ppo --architecture cnn --level 1 --episodes 10000 --initialize-from-bc checkpoints/behavioral_cloning/level1_cnn.pt
python evaluate_ppo.py --checkpoint checkpoints/cnn_ppo/level_1/run_<RUN_ID>/best_observed.pt --episodes 50 --seed 9000 --output evaluation/bc_ppo_seed0.csv
```

Run the same evaluator on a scratch-PPO checkpoint using the same `--seed`, `--episodes` and level. The evaluator writes per-episode CSV rows and reports completion rate, mean/median/best successful completion time, reward and deaths.

For MLP, replace cnn with mlp and use a validated MLP-DQN checkpoint under checkpoints/dqn/level_1/local_grid/.

## Fair comparison protocol

- Use identical level, reward configuration, max episode steps, environment-step budget and held-out evaluation seed list for all groups.
- Run PPO from scratch and BC-initialized PPO with matched PPO hyperparameters and training budgets.
- Use at least five independent training seeds; report mean and standard deviation across seeds, not only the best run.
- Keep demonstration collection seeds separate from final evaluation seeds. Record the source DQN checkpoint and exact dataset used by each BC run.
- Evaluate greedily (argmax action) without exploration. Use the same fixed evaluation seeds for all policies.
- Report completion rate, mean/median/best successful completion time, mean episode reward, episode length and deaths. Report wall-clock training time separately from environment steps.
- Do not claim path efficiency from distance_travelled_towards_checkpoints: it measures positive progress toward objectives, not the full physical route length. A true route-efficiency metric needs cumulative player displacement and a defined reference route.

## Interpretation and limitations

Behavioral-cloning accuracy measures agreement with DQN labels, not game competence. Held-out greedy environment evaluation is decisive. High training accuracy with low completion rate indicates imitation without robust task completion. PPO refinement may improve beyond imitation, but this is an empirical hypothesis, not a guarantee.

The collector refuses to save an empty dataset. If DQN has not learned to finish the selected level, there are no successful trajectories to imitate: improve and validate DQN first. Many repeated demonstrations from one deterministic policy may have little diversity; use several independently trained DQN checkpoints/seeds and combine their successful episodes in a future dataset-aggregation step if needed.

## Poster-ready metrics and plots

Each DQN/PPO training run refreshes its training dashboard every 25 episodes
(default; override with `--plot-interval`). The dashboard includes a moving
training success rate, reward trends, deaths/checkpoints, loss and successful
episode completion times. BC training saves an epoch-level CSV and a graph of
training/validation cross-entropy and action-prediction accuracy.

For the poster's method comparison, run greedy evaluation for every policy
using the same level and held-out seed list. Each evaluator writes per-episode
CSV metrics. Then use `plot_poster_comparison.py` to produce the completion
rate and median successful completion-time charts. Do not compare exploratory
DQN training success directly with greedy PPO/BC evaluation: the final comparison
must use greedy evaluation results for all methods. Report the number of
successful episodes alongside completion time.

## Artifact hygiene

Keep large .npz datasets and model checkpoints out of Git. The source checkpoint path, level, seed, architecture, episode IDs and episode lengths are stored in the dataset file. Preserve command lines and seed lists alongside experiment results.


## Runtime notes

For CNN runs, the environment uses pixel-only observation mode so it does not calculate the unused 375-value MLP observation on each step. Static terrain silhouettes are cached at level construction, and the frame-resize surface is reused. For MLP runs, static terrain occupancy for the local semantic grid is precomputed once per level; only moving hazards and the current objective are projected each step. Leave `--render` off for training throughput. These changes do not skip game simulation steps or alter the reward function.
