# Training on the VSC GPU cluster

Use the VS Code Tunnel to edit and inspect the repository. The tunnel's
interactive session is not the GPU training job. Submit one of the Slurm
scripts below to ask the scheduler for a GPU compute node.

These scripts follow the WICE course setup in the course Lab 0 guide:
- cluster: `wice`
- course account: `lp_deeplearning_gt_2026b`
- example short-test partition: `gpu_a100_debug`
- PyTorch module: `PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl`
- matplotlib module: `matplotlib`

Check the current course/VSC instructions before submitting. In particular,
the debug partition is intended for short test jobs and may impose a short
wall-time limit. For longer experiments, change the `--partition` and
`--time` SBATCH directives to a GPU partition and time limit available to
your account. Do not remove the GPU request.

## Prepare the repository

Keep your own writable copy in your personal data directory; do not run from
the shared course staging directory. For example, from a login node or the
VS Code Tunnel terminal:

```bash
cd "$VSC_DATA"
git clone https://github.com/CheesBiscuit/DLMeatBoyAI.git
cd DLMeatBoyAI
git switch refactor/unified-dqn-training
```

If you already cloned the repository, update the branch instead:

```bash
git fetch origin
git switch refactor/unified-dqn-training
git pull
```

The Slurm scripts load the course PyTorch/CUDA and matplotlib modules. They
do not run `pip install -r requirements.txt`: installing a generic PyTorch
wheel into the job environment can replace or conflict with the cluster's
CUDA-enabled module.

## Submit an MLP job

Submit from the repository root so `SLURM_SUBMIT_DIR` points to the project:

```bash
sbatch --export=ALL,LEVEL=2,EPISODES=10000 SLURM/train_mlp.slurm
```

Resume the newest MLP checkpoint for the selected level:

```bash
sbatch --export=ALL,LEVEL=2,EPISODES=10000,RESUME=auto SLURM/train_mlp.slurm
```

## Submit a CNN job

```bash
sbatch --export=ALL,LEVEL=2,EPISODES=10000,NUM_AGENTS=4 SLURM/train_cnn.slurm
```

Resume the newest CNN checkpoint:

```bash
sbatch --export=ALL,LEVEL=2,EPISODES=10000,NUM_AGENTS=4,RESUME=auto SLURM/train_cnn.slurm
```

You can also set `RESUME` to an explicit `latest.pt` checkpoint path. Do not
resume from `best.pt`; that file is a compact validated policy for evaluation,
not a full training-state checkpoint.

## Monitor the job

The scripts write Slurm stdout/stderr files in the repository root:

```bash
squeue --clusters=wice --user="$USER"
sacct --clusters=wice -j JOB_ID
```

Replace `JOB_ID` with the ID printed by `sbatch`. You can also use the VSC
OnDemand Jobs page. Cancel a job with:

```bash
scancel --clusters=wice JOB_ID
```

Each script checks `torch.cuda.is_available()` and prints the allocated GPU
before starting training. If that check fails, the job exits instead of
silently running a long experiment on the CPU.

The trainer prints the selected PyTorch device and writes checkpoints,
episode CSVs and plots to the configured project-relative `checkpoints/`
and `logs/` directories. Copy important results from temporary storage to
your backed-up data directory if you choose to run from `$VSC_SCRATCH`;
scratch is fast but is not backed up and old files may be removed.

## Interactive development versus GPU training

- VS Code Tunnel: edit code, run unit tests, inspect plots and debug short
  CPU workloads.
- Slurm batch job: run long MLP/CNN training with an allocated GPU.
- Check the Slurm output for the CUDA preflight and the trainer's
  `Training ... on cuda` message to confirm that the model is using the GPU.

The environment simulation and parts of replay-buffer handling still execute
on the CPU. A GPU accelerates neural-network forward/backward passes; it does
not automatically make every environment step faster. Compare episodes per
hour, GPU utilisation and CPU utilisation before increasing the number of
parallel CNN environments or changing resource requests.
