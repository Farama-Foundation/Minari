"""Regression coverage for filtered episode metadata aggregation."""

import json

import gymnasium as gym
import numpy as np
import pytest

import minari
from minari.data_collector.episode_buffer import EpisodeBuffer
from minari.dataset._storages import get_storage_keys
from minari.dataset.minari_storage import MinariStorage


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_filtered_dataset_failed_total_steps_does_not_cache_partial_count(
    tmp_path, data_format, monkeypatch
):
    """A damaged episode must not turn a failed read into a partial count."""
    data_path = tmp_path / "data"
    storage = MinariStorage.new(
        data_path,
        gym.spaces.Discrete(20),
        gym.spaces.Discrete(2),
        data_format=data_format,
    )
    storage.update_metadata(
        {"dataset_id": "synthetic-v0", "minari_version": minari.__version__}
    )
    storage.update_episodes(
        [
            EpisodeBuffer(
                observations=np.arange(n + 1, dtype=np.int64),
                actions=np.zeros(n, dtype=np.int64),
                rewards=np.ones(n),
                terminations=np.zeros(n, dtype=bool),
                truncations=np.zeros(n, dtype=bool),
            )
            for n in (2, 3, 4)
        ]
    )
    dataset = minari.MinariDataset(storage)
    selected = dataset.filter_episodes_by_metadata(lambda m: m["id"] < 2)
    np.testing.assert_array_equal(selected.episode_indices, [0, 1])
    empty = dataset.filter_episodes_by_metadata(lambda m: False)
    assert len(empty) == empty.total_steps == 0

    if data_format == "hdf5":
        import h5py

        with h5py.File(data_path / "main_data.hdf5", "a") as file:
            del file["episode_1"].attrs["total_steps"]
    else:
        path = data_path / "1" / "metadata.json"
        metadata = json.loads(path.read_text())
        del metadata["total_steps"]
        path.write_text(json.dumps(metadata))

    with pytest.raises(KeyError, match="total_steps") as first_error:
        _ = selected.total_steps
    with pytest.raises(KeyError, match="total_steps"):
        _ = selected.total_steps

    # Repair the same on-disk metadata while the first traceback is retained.
    if data_format == "hdf5":
        with h5py.File(data_path / "main_data.hdf5", "a") as file:
            file["episode_1"].attrs["total_steps"] = 3
    else:
        metadata["total_steps"] = 3
        path.write_text(json.dumps(metadata))

    assert selected.total_steps == 5
    assert selected.total_steps == sum(len(ep) for ep in selected)

    def unexpected_read(*args, **kwargs):
        pytest.fail("Successful total_steps should remain cached.")

    monkeypatch.setattr(storage, "get_episode_metadata", unexpected_read)
    assert selected.total_steps == 5
    assert first_error.value.args == ("total_steps",)
