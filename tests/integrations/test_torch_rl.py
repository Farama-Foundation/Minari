import gymnasium as gym
import numpy as np
import pytest

import minari


pytest.importorskip("torchrl")
from torchrl.data.datasets.minari_data import MinariExperienceReplay  # noqa: E402


def test_torch_minari_experience_replay():
    """
    Tests creation of the torchrl MinariExperienceReplay object.

    According to their documentation, torchrl uses the MinariExperienceReplay
    object as a way to download datasets from the remote Farama server.
    """

    batch_size = 32
    dataset = MinariExperienceReplay("D4RL/door/human-v2", batch_size=batch_size)

    gymnasium_robotics = pytest.importorskip("gymnasium_robotics")
    gym.register_envs(gymnasium_robotics)
    env = gym.make("AdroitHandDoor-v2")

    sample = dataset.sample()

    assert sample.batch_size[0] == batch_size
    assert sample.shape[0] == batch_size

    assert sample[0]["action"].shape == env.action_space.shape
    assert sample[0]["observation"].shape == env.observation_space.shape

    # Check that the dataset cannot be written to
    with pytest.raises(RuntimeError):
        dataset.empty()


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="TorchRL returns only zeros: https://github.com/pytorch/rl/issues/4899",
)
def test_torch_minari_experience_replay_values(tmp_path, monkeypatch):
    """Tests that the torchrl replay buffer holds the same values as the Minari dataset."""
    dataset_id = "D4RL/door/human-v2"
    # Use empty directories, as torchrl would otherwise reuse a previously cached copy
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path / "minari"))
    replay_buffer = MinariExperienceReplay(
        dataset_id, batch_size=32, root=tmp_path / "torchrl"
    )
    data = replay_buffer[:]

    episodes = list(minari.load_dataset(dataset_id, download=True))
    expected = {
        "observation": [episode.observations[:-1] for episode in episodes],
        "action": [episode.actions for episode in episodes],
        ("next", "observation"): [episode.observations[1:] for episode in episodes],
        ("next", "reward"): [episode.rewards[:, None] for episode in episodes],
        ("next", "terminated"): [episode.terminations[:, None] for episode in episodes],
        ("next", "truncated"): [episode.truncations[:, None] for episode in episodes],
    }
    for key, values in expected.items():
        np.testing.assert_array_equal(
            data[key].numpy(), np.concatenate(values), err_msg=str(key)
        )
