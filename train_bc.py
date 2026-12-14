"""Train an MLP/CNN policy by supervised behavioral cloning."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from actor_critic import ActorCriticNetwork
from behavioral_cloning.trajectory_dataset import TrajectoryDataset


def save_training_artifacts(history, output_path):
    """Write BC epoch metrics and a compact loss/accuracy learning curve."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path.with_name(output_path.stem + "_metrics.csv")
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    if any(row["validation_loss"] is not None for row in history):
        axes[0].plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axes[0].set_title("Behavioral-cloning loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()

    axes[1].plot(epochs, [row["train_accuracy"] * 100 for row in history], label="Train")
    if any(row["validation_accuracy"] is not None for row in history):
        axes[1].plot(epochs, [row["validation_accuracy"] * 100 for row in history], label="Validation")
    axes[1].set_title("Action-prediction accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    for axis in axes:
        axis.grid(True, alpha=0.25)

    graph_path = output_path.with_name(output_path.stem + "_training.png")
    figure.savefig(graph_path, dpi=160)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--plot-interval", type=int, default=1, help="Refresh BC plots every N epochs.")
    args = parser.parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        raise ValueError("epochs, batch-size and learning-rate must be positive")
    if not 0 <= args.validation_fraction < 1:
        raise ValueError("validation-fraction must be in [0, 1)")
    if args.plot_interval <= 0:
        raise ValueError("plot-interval must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dataset = TrajectoryDataset(args.dataset)
    episode_ids = np.unique(dataset.episode_ids)
    rng = np.random.default_rng(args.seed)
    shuffled = rng.permutation(episode_ids)
    validation_count = (min(len(shuffled) - 1, max(1, int(round(len(shuffled) * args.validation_fraction))))
                        if len(shuffled) > 1 and args.validation_fraction > 0 else 0)
    validation_episodes = set(shuffled[:validation_count].tolist())
    train_indices = np.flatnonzero(~np.isin(dataset.episode_ids, list(validation_episodes))).tolist()
    validation_indices = np.flatnonzero(np.isin(dataset.episode_ids, list(validation_episodes))).tolist()
    if not train_indices:
        raise ValueError("No training episodes remain after the validation split")
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(Subset(dataset, validation_indices), batch_size=args.batch_size) if validation_indices else None
    observation_size = 375 if dataset.architecture == "mlp" else None
    model = ActorCriticNetwork(dataset.architecture, dataset.action_count, observation_size=observation_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = correct = total = 0
        for observations, actions in train_loader:
            observations, actions = observations.to(device), actions.to(device)
            logits, _ = model(observations)
            loss = criterion(logits, actions)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(actions)
            correct += int((logits.argmax(dim=1) == actions).sum())
            total += len(actions)
        validation_loss = validation_accuracy = None
        if validation_loader:
            model.eval()
            val_loss_sum = val_correct = val_total = 0
            with torch.no_grad():
                for observations, actions in validation_loader:
                    observations, actions = observations.to(device), actions.to(device)
                    logits, _ = model(observations)
                    val_loss_sum += float(criterion(logits, actions)) * len(actions)
                    val_correct += int((logits.argmax(dim=1) == actions).sum())
                    val_total += len(actions)
            validation_loss, validation_accuracy = val_loss_sum / val_total, val_correct / val_total
        row = {"epoch": epoch, "train_loss": loss_sum / total, "train_accuracy": correct / total,
               "validation_loss": validation_loss, "validation_accuracy": validation_accuracy}
        history.append(row)
        print(row)
        if epoch % args.plot_interval == 0 or epoch == args.epochs:
            save_training_artifacts(history, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"checkpoint_type": "behavioral_cloning_policy", "architecture": dataset.architecture,
        "action_count": dataset.action_count, "observation_size": observation_size,
        "network": model.state_dict(), "optimizer": optimizer.state_dict(), "epochs": args.epochs,
        "seed": args.seed, "dataset": str(args.dataset), "demonstration_episodes": int(len(episode_ids)),
        "transitions": len(dataset), "history": history}, args.output)
    save_training_artifacts(history, args.output)
    print(f"Saved behavioral-cloning policy to {args.output}")
    print(f"BC metrics: {args.output.with_name(args.output.stem + '_metrics.csv')}")
    print(f"BC graph: {args.output.with_name(args.output.stem + '_training.png')}")


if __name__ == "__main__":
    main()
