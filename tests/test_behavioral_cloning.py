import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from behavioral_cloning.trajectory_dataset import TrajectoryDataset
from actor_critic import ActorCriticNetwork


class BehavioralCloningTests(unittest.TestCase):
    def test_mlp_dataset_validates_and_returns_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.npz"
            np.savez_compressed(path, observations=np.zeros((3, 375), dtype=np.float32),
                actions=np.array([0, 1, 2]), episode_ids=np.array([0, 0, 1]),
                architecture=np.asarray("mlp"), action_count=np.asarray(6))
            dataset = TrajectoryDataset(path)
            observation, action = dataset[1]
            self.assertEqual(tuple(observation.shape), (375,))
            self.assertEqual(int(action), 1)

    def test_cnn_actor_critic_accepts_frame_stack_batch(self):
        model = ActorCriticNetwork("cnn", 6)
        logits, values = model(torch.zeros((2, 4, 3, 84, 84), dtype=torch.uint8))
        self.assertEqual(tuple(logits.shape), (2, 6))
        self.assertEqual(tuple(values.shape), (2,))

    def test_invalid_actions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            np.savez_compressed(path, observations=np.zeros((1, 375), dtype=np.float32),
                actions=np.array([7]), episode_ids=np.array([0]),
                architecture=np.asarray("mlp"), action_count=np.asarray(6))
            with self.assertRaises(ValueError):
                TrajectoryDataset(path)


if __name__ == "__main__":
    unittest.main()
