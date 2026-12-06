"""Write a preview GIF from a small, deterministic FrozenLake policy."""

import argparse
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gymnasium as gym
from generate_gif import generate_gif

from minari import DataCollector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory")
    args = parser.parse_args()

    # Go around the holes on the default 4x4 map, from S to G.
    policy = {0: 1, 4: 1, 8: 2, 9: 1, 13: 2, 14: 2}
    dataset_id = "frozenlake-preview-v0"
    with (
        TemporaryDirectory() as datasets_path,
        patch.dict(os.environ, {"MINARI_DATASETS_PATH": datasets_path}),
    ):
        with DataCollector(
            gym.make("FrozenLake-v1", is_slippery=False), data_format="hdf5"
        ) as collector:
            state, _ = collector.reset(seed=0)
            for _ in range(len(policy)):
                state, reward, terminated, truncated, _ = collector.step(policy[state])
                if terminated or truncated:
                    break
            if reward != 1:
                raise RuntimeError("The demo policy did not reach the goal.")
            collector.create_dataset(
                dataset_id,
                algorithm_name="Deterministic lookup policy",
                description="One successful FrozenLake episode for a GIF preview.",
                ref_min_score=0,
                ref_max_score=1,
            )

        print(generate_gif(dataset_id, args.output_directory, fps=4))


if __name__ == "__main__":
    main()
