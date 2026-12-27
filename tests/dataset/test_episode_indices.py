import pickle

import gymnasium as gym
import numpy as np
import pytest

import minari
from minari import MinariDataset
from minari.data_collector import EpisodeBuffer
from minari.dataset.minari_storage import MinariStorage


@pytest.fixture
def storage(tmp_path):
    space = gym.spaces.Discrete(2)
    storage = MinariStorage.new(tmp_path, space, space)
    storage.update_metadata(
        {"dataset_id": "selection-v0", "minari_version": minari.__version__}
    )
    storage.update_episodes(
        [
            EpisodeBuffer(
                observations=[0] * (length + 1),
                actions=[0] * length,
                rewards=[1.0] * length,
                terminations=[False] * (length - 1) + [True],
                truncations=[False] * length,
            )
            for length in (2, 5)
        ]
    )
    return storage


def test_subset_keeps_its_indices_when_caller_reorders_array(storage):
    order = np.array([1, 0])
    view = MinariDataset(storage, order[:1])
    assert view.total_steps == 5

    order.sort()
    assert view.spec.total_steps == next(view.iterate_episode_metadata())["total_steps"]
    assert view[0].id == 1


def test_replacing_indices_updates_steps_and_copies_selection(storage):
    dataset = MinariDataset(storage)
    assert dataset.total_steps == 7
    indices = np.array([0])
    dataset.episode_indices = indices
    assert dataset.total_steps == 2

    indices[0] = 1
    assert dataset[0].id == 0
    assert dataset.spec.total_steps == 2


@pytest.mark.parametrize("indices", [None, np.array([0])])
def test_episode_indices_are_read_only(storage, indices):
    dataset = MinariDataset(storage, indices)
    steps = dataset.total_steps
    with pytest.raises(ValueError, match="read-only"):
        dataset.episode_indices[0] = 1
    assert dataset[0].id == 0
    assert dataset.total_steps == steps


def test_restored_selection_is_read_only(storage):
    dataset = MinariDataset(storage, np.array([1]))
    assert dataset.total_steps == 5
    # NumPy can restore a read-only array as writable during deserialization.
    restored = pickle.loads(pickle.dumps(dataset, protocol=4))
    indices = restored.episode_indices
    with pytest.raises(ValueError, match="read-only"):
        indices[0] = 0
    with pytest.raises(ValueError):
        indices.flags.writeable = True
    assert restored[0].id == 1
    assert restored.total_steps == 5
