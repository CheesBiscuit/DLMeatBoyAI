"""Validated episode-level trajectory storage and PyTorch dataset."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    def __init__(self, path):
        data = np.load(Path(path), allow_pickle=False)
        self.observations = data["observations"]
        self.actions = data["actions"].astype(np.int64, copy=False)
        self.episode_ids = data["episode_ids"].astype(np.int64, copy=False)
        self.architecture = str(data["architecture"].item())
        self.action_count = int(data["action_count"].item())
        if len(self.observations) == 0:
            raise ValueError("The demonstration dataset is empty")
        if not (len(self.observations) == len(self.actions) == len(self.episode_ids)):
            raise ValueError("Observations, actions and episode_ids must have equal lengths")
        if self.actions.min() < 0 or self.actions.max() >= self.action_count:
            raise ValueError("Demonstration action is outside the action space")
        expected = (375,) if self.architecture == "mlp" else (4, 3, 84, 84)
        if self.architecture not in ("mlp", "cnn") or self.observations.shape[1:] != expected:
            raise ValueError(f"Invalid {self.architecture!r} observation shape: {self.observations.shape[1:]}")

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):
        return (torch.as_tensor(self.observations[index]),
                torch.tensor(self.actions[index], dtype=torch.long))
