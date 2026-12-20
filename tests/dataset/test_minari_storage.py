import io
import json
import os
import pathlib
import shutil
from collections import OrderedDict
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.utils.env_checker import data_equivalence

import minari
from minari import DataCollector
from minari.data_collector.callbacks.step_callback import StepData
from minari.data_collector.episode_buffer import EpisodeBuffer
from minari.dataset import minari_storage
from minari.dataset._storages import get_storage_keys
from minari.dataset.minari_storage import MinariStorage
from tests.common import (
    ImageSpace,
    cartpole_test_dataset,
    check_data_integrity,
    check_load_and_delete_dataset,
    dummy_test_datasets,
    dummy_text_dataset,
)


file_path = os.path.join(os.path.expanduser("~"), ".minari", "datasets")


def _generate_episode_buffer(
    observation_space: spaces.Space, action_space: spaces.Space, length=25
):
    buffer = EpisodeBuffer(observations=observation_space.sample())

    terminations = np.zeros(length, dtype=np.bool_)
    truncations = np.zeros(length, dtype=np.bool_)
    terminated = np.random.randint(2, dtype=np.bool_)
    terminations[-1] = terminated
    truncations[-1] = not terminated
    rewards = np.random.randn(length)

    for i in range(length):
        action = action_space.sample()
        observation = observation_space.sample()
        step_data: StepData = {
            "observation": observation,
            "action": action,
            "reward": rewards[i],
            "terminated": terminations[i],
            "truncated": truncations[i],
            "info": {},
        }
        buffer = buffer.add_step_data(step_data)

    return buffer


class CloseCountingEnv(gym.Env):
    closed = 0

    def __init__(self):
        self.observation_space = spaces.Box(-1, 1, shape=(2,))
        self.action_space = spaces.Discrete(3)

    def close(self):
        CloseCountingEnv.closed += 1


@pytest.mark.parametrize(
    "given_spaces", [{}, {"observation_space": spaces.Box(-1, 1, shape=(2,))}]
)
def test_temporary_envs_are_closed(tmp_dataset_dir, given_spaces):
    env_id = "MinariStorageCloseCounting-v0"
    gym.register(env_id, entry_point=f"{__name__}:CloseCountingEnv")
    try:
        CloseCountingEnv.closed = 0
        MinariStorage.new(
            data_path=tmp_dataset_dir, env_spec=gym.spec(env_id), **given_spaces
        )
        assert CloseCountingEnv.closed == 1

        # Datasets without stored spaces get them from the environment on read.
        metadata_path = os.path.join(tmp_dataset_dir, "metadata.json")
        with open(metadata_path) as file:
            metadata = json.load(file)
        del metadata["observation_space"]
        with open(metadata_path, "w") as file:
            json.dump(metadata, file)

        storage = MinariStorage.read(tmp_dataset_dir)
        assert CloseCountingEnv.closed == 2
        assert storage.observation_space == spaces.Box(-1, 1, shape=(2,))
    finally:
        gym.registry.pop(env_id, None)


def test_non_existing_data(tmp_dataset_dir):
    with pytest.raises(ValueError, match="The data path foo doesn't exist"):
        MinariStorage.read("foo")

    with pytest.raises(ValueError, match="No data found in data path"):
        MinariStorage.read(tmp_dataset_dir)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_metadata(tmp_dataset_dir, data_format):
    action_space = spaces.Box(-1, 1)
    observation_space = spaces.Box(-1, 1)
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    assert str(storage.data_path) == tmp_dataset_dir

    extra_metadata = {"float": 3.2, "string": "test-value", "int": 2, "bool": True}
    storage.update_metadata(extra_metadata)

    storage_metadata = storage.metadata
    assert storage_metadata.keys() == {
        "action_space",
        "bool",
        "float",
        "int",
        "observation_space",
        "string",
        "total_episodes",
        "total_steps",
        "data_format",
        "jpeg_encoding",
    }

    for key, value in extra_metadata.items():
        assert storage_metadata[key] == value

    storage2 = MinariStorage.read(tmp_dataset_dir)
    assert storage_metadata == storage2.metadata


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_dict_space_order_survives_storage_reload(tmp_dataset_dir, data_format):
    space = spaces.Dict(
        OrderedDict([("z", spaces.Discrete(2)), ("a", spaces.Discrete(3))])
    )
    observation = {"z": 1, "a": 2}
    MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=space,
        action_space=space,
        data_format=data_format,
    )

    reloaded = MinariStorage.read(tmp_dataset_dir)

    for restored_space in (reloaded.observation_space, reloaded.action_space):
        assert list(restored_space.spaces) == ["z", "a"]
        np.testing.assert_array_equal(
            spaces.flatten(restored_space, observation),
            spaces.flatten(space, observation),
        )


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "observation_space",
    [spaces.Text(max_length=5), spaces.Box(low=0, high=255, shape=(3, 128, 128))],
)
def test_add_episodes(tmp_dataset_dir, data_format, observation_space):
    action_space = spaces.Box(-1, 1, shape=(10,))
    n_episodes = 10
    steps_per_episode = 25
    episodes = [
        _generate_episode_buffer(
            observation_space, action_space, length=steps_per_episode
        )
        for _ in range(n_episodes)
    ]
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes(episodes)
    del storage
    storage = MinariStorage.read(tmp_dataset_dir)

    assert storage.total_episodes == n_episodes
    assert storage.total_steps == n_episodes * steps_per_episode

    storage_episodes = storage.get_episodes(range(n_episodes))
    for ep, storage_ep in zip(episodes, storage_episodes):
        assert np.all(ep.observations == storage_ep["observations"])
        assert np.all(ep.actions == storage_ep["actions"])
        assert np.all(ep.rewards == storage_ep["rewards"])
        assert np.all(ep.terminations == storage_ep["terminations"])
        assert np.all(ep.truncations == storage_ep["truncations"])


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_add_episodes_with_nested_infos(tmp_dataset_dir, data_format):
    action_space = spaces.Box(-1, 1, shape=(10,))
    observation_space = spaces.Box(-1, 1, shape=(3,))
    steps_per_episode = 5

    def _info(step):
        return {
            "timestep": np.array([step]),
            "component_1": {"matrix": np.full((2, 2), step, dtype=np.float32)},
        }

    buffer = EpisodeBuffer(observations=observation_space.sample(), infos=_info(0))
    for i in range(1, steps_per_episode + 1):
        step_data: StepData = {
            "observation": observation_space.sample(),
            "action": action_space.sample(),
            "reward": 0.0,
            "terminated": i == steps_per_episode,
            "truncated": False,
            "info": _info(i),
        }
        buffer = buffer.add_step_data(step_data)

    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes([buffer])

    storage_ep = next(iter(storage.get_episodes([0])))
    expected_infos = {
        "timestep": np.arange(steps_per_episode + 1).reshape(-1, 1),
        "component_1": {
            "matrix": np.stack(
                [
                    np.full((2, 2), i, dtype=np.float32)
                    for i in range(steps_per_episode + 1)
                ]
            )
        },
    }
    np.testing.assert_equal(storage_ep["infos"], expected_infos)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_string_infos_round_trip(tmp_dataset_dir, data_format):
    action_space = spaces.Box(-1, 1, shape=(2,))
    observation_space = spaces.Box(-1, 1, shape=(3,))
    steps_per_episode = 3
    words = ["start", "pick", "place", "d\u00e9j\u00e0 vu"]

    def _info(step):
        return {"phase": words[step], "nested": {"label": words[step].upper()}}

    buffer = EpisodeBuffer(observations=observation_space.sample(), infos=_info(0))
    for i in range(1, steps_per_episode + 1):
        step_data: StepData = {
            "observation": observation_space.sample(),
            "action": action_space.sample(),
            "reward": 0.0,
            "terminated": i == steps_per_episode,
            "truncated": False,
            "info": _info(i),
        }
        buffer = buffer.add_step_data(step_data)

    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes([buffer])

    infos = next(iter(storage.get_episodes([0])))["infos"]
    assert list(infos["phase"]) == words
    assert list(infos["nested"]["label"]) == [word.upper() for word in words]


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_bytes_infos_round_trip(tmp_dataset_dir, data_format):
    action_space = spaces.Box(-1, 1, shape=(2,))
    observation_space = spaces.Box(-1, 1, shape=(3,))
    steps_per_episode = 3
    ascii_values = [b"a", b"bc", b"d", b"e"]
    binary_values = [b"\xff\x01", b"a", "\u00e9".encode(), b"\x80"]

    buffer = EpisodeBuffer(
        id=0,
        observations=list(np.zeros((steps_per_episode + 1, 3), dtype=np.float32)),
        actions=list(np.zeros((steps_per_episode, 2), dtype=np.float32)),
        rewards=[0.0] * steps_per_episode,
        terminations=[False, False, True],
        truncations=[False] * steps_per_episode,
        infos={"ascii": ascii_values, "nested": {"binary": binary_values}},
    )

    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes([buffer])

    infos = next(iter(storage.get_episodes([0])))["infos"]
    assert list(infos["ascii"]) == ascii_values
    assert list(infos["nested"]["binary"]) == binary_values


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_get_episodes_from_iterator(tmp_dataset_dir, data_format):
    observation_space = spaces.Box(-1, 1, shape=(3,))
    action_space = spaces.Discrete(4)
    episodes = [
        _generate_episode_buffer(observation_space, action_space) for _ in range(3)
    ]
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes(episodes)

    storage_episodes = list(storage.get_episodes(iter([2, 0])))
    assert [ep["id"] for ep in storage_episodes] == [2, 0]
    for ep_id, storage_ep in zip([2, 0], storage_episodes):
        assert np.all(episodes[ep_id].observations == storage_ep["observations"])
        assert np.all(episodes[ep_id].rewards == storage_ep["rewards"])


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_long_episode_round_trip(tmp_dataset_dir, data_format):
    # Longer than one Arrow scanner batch, followed by a short episode.
    lengths = [200_000, 10]
    episodes = []
    for length in lengths:
        truncations = np.zeros(length, dtype=np.bool_)
        truncations[-1] = True
        episodes.append(
            EpisodeBuffer(
                observations=np.arange(length + 1) % 50,
                actions=np.arange(length) % 4,
                rewards=np.arange(length, dtype=np.float64),
                terminations=np.zeros(length, dtype=np.bool_),
                truncations=truncations,
            )
        )
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=spaces.Discrete(50),
        action_space=spaces.Discrete(4),
        data_format=data_format,
    )
    storage.update_episodes(episodes)

    storage_episodes = list(storage.get_episodes(range(len(lengths))))
    assert len(storage_episodes) == len(lengths)
    for ep, storage_ep in zip(episodes, storage_episodes):
        assert np.array_equal(ep.observations, storage_ep["observations"])
        assert np.array_equal(ep.actions, storage_ep["actions"])
        assert np.array_equal(ep.rewards, storage_ep["rewards"])
        assert np.array_equal(ep.truncations, storage_ep["truncations"])


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("jpeg_encoding", [True, False])
def test_image_jpeg_encoding_round_trip(tmp_dataset_dir, data_format, jpeg_encoding):
    """Round-trip image-space data with and without JPEG encoding.

    With jpeg_encoding=False the stored arrays must be byte-identical to the
    originals; with jpeg_encoding=True we only require the shape to match,
    since JPEG is lossy.
    """
    observation_space = ImageSpace()
    action_space = spaces.Box(-1, 1, shape=(10,))
    n_episodes = 3
    steps_per_episode = 5
    episodes = [
        _generate_episode_buffer(
            observation_space, action_space, length=steps_per_episode
        )
        for _ in range(n_episodes)
    ]
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
        jpeg_encoding=jpeg_encoding,
    )
    storage.update_episodes(episodes)
    del storage

    storage = MinariStorage.read(tmp_dataset_dir)
    assert storage.jpeg_encoding is jpeg_encoding
    assert storage.metadata["jpeg_encoding"] is jpeg_encoding

    storage_episodes = list(storage.get_episodes(range(n_episodes)))
    for ep, storage_ep in zip(episodes, storage_episodes):
        obs = np.asarray(storage_ep["observations"])
        assert obs.shape == np.asarray(ep.observations).shape
        if not jpeg_encoding:
            assert np.array_equal(obs, np.asarray(ep.observations))


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("channels", [1, 2, 4])
def test_non_rgb_images_stored_raw(tmp_dataset_dir, data_format, channels):
    # JPEG cannot hold these channel counts, so they are stored as raw arrays.
    observation_space = spaces.Box(0, 255, shape=(32, 32, channels), dtype=np.uint8)
    action_space = spaces.Discrete(2)
    episodes = [_generate_episode_buffer(observation_space, action_space, length=5)]
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes(episodes)

    storage_ep = next(iter(storage.get_episodes([0])))
    assert np.array_equal(storage_ep["observations"], episodes[0].observations)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_apply(tmp_dataset_dir, data_format):
    action_space = spaces.Box(-1, 1, shape=(10,))
    observation_space = spaces.Text(max_length=5)
    n_episodes = 10
    episodes = [
        _generate_episode_buffer(observation_space, action_space)
        for _ in range(n_episodes)
    ]
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes(episodes)

    def f(ep):
        return ep["actions"].sum()

    episode_indices = [1, 3, 5]
    outs = storage.apply(f, episode_indices=episode_indices)
    assert len(episode_indices) == len(list(outs))
    for i, result in zip(episode_indices, outs):
        assert np.array(episodes[i].actions).sum() == result


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_episode_metadata(tmp_dataset_dir, data_format):
    action_space = spaces.Box(-1, 1, shape=(10,))
    observation_space = spaces.Text(max_length=5)
    n_episodes = 10
    episodes = [
        _generate_episode_buffer(observation_space, action_space)
        for _ in range(n_episodes)
    ]
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes(episodes)

    ep_metadatas = [
        {"foo1-1": True, "foo1-2": 7},
        {"foo2-1": 3.14},
        {"foo3-1": "foo", "foo3-2": 42, "foo3-3": "test"},
    ]

    ep_indices = [1, 4, 5]
    storage.update_episode_metadata(ep_metadatas, episode_indices=ep_indices)


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "dataset_id,env_id", cartpole_test_dataset + dummy_test_datasets
)
def test_minari_get_dataset_size_from_collector_env(
    dataset_id, env_id, data_format, register_dummy_envs
):
    """Test get_dataset_size method for dataset made with DataCollector environment."""
    # delete the test dataset if it already exists
    local_datasets = minari.list_local_datasets()
    if dataset_id in local_datasets:
        minari.delete_dataset(dataset_id)

    env = gym.make(env_id)

    env = DataCollector(env, data_format=data_format)
    num_episodes = 100

    # Step the environment, DataCollector wrapper will do the data collection job
    env.reset(seed=42)

    for episode in range(num_episodes):
        done = False
        while not done:
            action = env.action_space.sample()  # User-defined policy function
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        env.reset()

    # Create Minari dataset and store locally
    dataset = env.create_dataset(
        dataset_id=dataset_id,
        algorithm_name="random_policy",
        code_permalink=str(__file__),
        author="Farama",
        author_email="farama@farama.org",
        description="Test dataset",
    )

    assert dataset.storage.metadata["dataset_size"] == dataset.storage.get_size()

    check_data_integrity(dataset, list(dataset.episode_indices))

    env.close()

    check_load_and_delete_dataset(dataset_id)


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "dataset_id,env_id",
    cartpole_test_dataset + dummy_test_datasets + dummy_text_dataset,
)
def test_minari_get_dataset_size_from_buffer(
    dataset_id, env_id, data_format, register_dummy_envs
):
    """Test get_dataset_size method for dataset made using create_dataset_from_buffers method."""
    buffer = []

    # delete the test dataset if it already exists
    local_datasets = minari.list_local_datasets()
    if dataset_id in local_datasets:
        minari.delete_dataset(dataset_id)

    env = gym.make(env_id)

    num_episodes = 10
    seed = 42
    options = {"int": 3, "array": np.array([1, 2, 3])}
    observation, _ = env.reset(seed=seed, options=options)
    episode_buffer = EpisodeBuffer(observations=observation, seed=seed, options=options)

    for episode in range(num_episodes):
        terminated = False
        truncated = False

        while not terminated and not truncated:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, _ = env.step(action)
            step_data: StepData = {
                "observation": observation,
                "action": action,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": {},
            }
            episode_buffer = episode_buffer.add_step_data(step_data)

        buffer.append(episode_buffer)

        observation, _ = env.reset()
        episode_buffer = EpisodeBuffer(observations=observation)

    # Create Minari dataset and store locally
    dataset = minari.create_dataset_from_buffers(
        dataset_id=dataset_id,
        env=env,
        buffer=buffer,
        algorithm_name="random_policy",
        code_permalink=str(__file__),
        author="Farama",
        author_email="farama@farama.org",
        data_format=data_format,
        description="Test dataset",
    )

    assert dataset.storage.metadata["dataset_size"] == dataset.storage.get_size()
    ep_metadata_0 = next(iter(dataset.storage.get_episode_metadata([0])))
    assert ep_metadata_0["seed"] == seed
    assert ep_metadata_0["options"]["int"] == options["int"]
    assert np.all(ep_metadata_0["options"]["array"] == options["array"])

    check_data_integrity(dataset, list(dataset.episode_indices))

    env.close()

    check_load_and_delete_dataset(dataset_id)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_seed_change(tmp_dataset_dir, data_format):
    action_space = spaces.Box(-1, 1, shape=(10,))
    observation_space = spaces.Discrete(10)
    episodes = []
    seeds = [None, 42]
    for seed in seeds:
        ep = _generate_episode_buffer(observation_space, action_space)
        episodes.append(replace(ep, seed=seed))

    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes(episodes)

    assert storage.total_episodes == len(seeds)
    episodes_metadata = storage.get_episode_metadata(range(len(episodes)))
    assert len(list(episodes_metadata)) == len(seeds)
    for seed, ep_metadata in zip(seeds, episodes_metadata):
        assert ep_metadata.get("seed") == seed


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("selection", ["all", "selected", "empty", "iterator"])
def test_update_from_storage_selection(tmp_path, data_format, selection):
    """Copy selected episodes in order, while preserving existing target data."""
    observation_space = spaces.Box(-1, 1)
    action_space = spaces.Box(-1, 1)
    source = MinariStorage.new(
        tmp_path / "source", observation_space, action_space, data_format=data_format
    )
    target = MinariStorage.new(
        tmp_path / "target", observation_space, action_space, data_format=data_format
    )
    source.update_episodes(
        [
            _generate_episode_buffer(observation_space, action_space, length=length)
            for length in (2, 3, 4)
        ]
    )
    target.update_episodes(
        [_generate_episode_buffer(observation_space, action_space, length=1)]
    )
    indices = [] if selection == "empty" else [2, 0]
    if selection == "all":
        indices = list(range(source.total_episodes))

    expected = list(target.get_episodes([0])) + list(source.get_episodes(indices))
    if selection == "all":
        target.update_from_storage(source)
    else:
        target.update_from_storage(
            source,
            episode_indices=iter(indices) if selection == "iterator" else indices,
        )

    assert target.total_episodes == len(expected)
    assert target.total_steps == sum(len(episode["rewards"]) for episode in expected)
    actual = list(target.get_episodes(range(target.total_episodes)))
    assert len(actual) == len(expected)
    for index, (result, original) in enumerate(zip(actual, expected)):
        assert result["id"] == index
        assert data_equivalence(result, {**original, "id": index})
    assert source.total_episodes == 3
    assert source.total_steps == 9


def _simple_episode(num_steps, **kwargs):
    return EpisodeBuffer(
        observations=[np.zeros(1, dtype=np.float32)] * (num_steps + 1),
        actions=[np.zeros(1, dtype=np.float32)] * num_steps,
        rewards=[float(num_steps)] * num_steps,
        terminations=[False] * num_steps,
        truncations=[False] * (num_steps - 1) + [True],
        **kwargs,
    )


def _simple_storage(path, data_format):
    space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    return MinariStorage.new(
        path, observation_space=space, action_space=space, data_format=data_format
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_failed_batch_is_removed(tmp_path, data_format):
    """If one episode can't be written, no new episode of the batch is stored."""
    storage = _simple_storage(tmp_path, data_format)
    storage.update_episodes([_simple_episode(1)])
    good = _simple_episode(3, seed=7, options={"a": 1})
    bad = _simple_episode(2, infos={"x": [object()] * 3})
    with pytest.raises(Exception):
        storage.update_episodes([good, bad])
    assert (storage.total_episodes, storage.total_steps) == (1, 1)

    storage.update_episodes([_simple_episode(2), _simple_episode(4)])
    assert (storage.total_episodes, storage.total_steps) == (3, 7)
    episodes = storage.get_episodes(range(3))
    assert [len(episode["rewards"]) for episode in episodes] == [1, 2, 4]
    for metadata in storage.get_episode_metadata(range(3)):
        assert "seed" not in metadata
        assert "options" not in metadata


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_failed_write_keeps_existing_episode(tmp_path, data_format):
    """A write to a stored episode with options that can't be saved changes nothing."""
    storage = _simple_storage(tmp_path, data_format)
    storage.update_episodes([_simple_episode(2)])
    with pytest.raises(Exception):
        storage.update_episodes([_simple_episode(3, id=0, options={"a": object()})])
    assert (storage.total_episodes, storage.total_steps) == (1, 2)
    assert len(list(storage.get_episodes([0]))[0]["rewards"]) == 2
    metadata = list(storage.get_episode_metadata([0]))[0]
    assert metadata["total_steps"] == 2
    assert "options" not in metadata


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_leftover_episode_files_are_not_reused(tmp_path, data_format):
    """A new episode replaces an episode that is not in the totals, such as after a crash."""
    storage = _simple_storage(tmp_path, data_format)
    storage.update_episodes([_simple_episode(2, seed=7)])
    storage.update_metadata({"total_episodes": 0, "total_steps": 0})
    with pytest.warns(UserWarning, match="removed the data of episode 0"):
        storage.update_episodes([_simple_episode(3)])
    assert (storage.total_episodes, storage.total_steps) == (1, 3)
    assert len(list(storage.get_episodes([0]))[0]["rewards"]) == 3
    assert "seed" not in list(storage.get_episode_metadata([0]))[0]


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_failed_cleanup_does_not_block_later_episodes(
    tmp_path, data_format, monkeypatch
):
    """Episodes are stored again after a failed write that also fails to clean up."""
    storage = _simple_storage(tmp_path, data_format)

    def fail(*args, **kwargs):
        raise OSError("disk error")

    with monkeypatch.context() as patch:
        patch.setattr(MinariStorage, "update_metadata", fail)
        patch.setattr(shutil, "rmtree", fail)
        if data_format == "hdf5":
            patch.setattr(type(storage), "_remove_episodes", fail)
        with pytest.raises(OSError) as error:
            storage.update_episodes([_simple_episode(2, seed=7)])
    assert any("could not remove" in note for note in error.value.__notes__)

    with pytest.warns(UserWarning, match="removed the data of episode 0"):
        storage.update_episodes([_simple_episode(3, seed=8)])
    storage.update_episodes([_simple_episode(1)])
    assert (storage.total_episodes, storage.total_steps) == (2, 4)
    episodes = storage.get_episodes(range(2))
    assert [len(episode["rewards"]) for episode in episodes] == [3, 1]
    seeds = [metadata.get("seed") for metadata in storage.get_episode_metadata([0, 1])]
    assert seeds == [8, None]


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_interrupt_after_metadata_is_saved(tmp_path, data_format, monkeypatch):
    """An interruption after the totals are saved does not remove the episode."""
    storage = _simple_storage(tmp_path, data_format)
    update_metadata = MinariStorage.update_metadata

    def save_then_interrupt(self, metadata):
        update_metadata(self, metadata)
        if "total_steps" in metadata:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(MinariStorage, "update_metadata", save_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            storage.update_episodes([_simple_episode(2)])

    assert (storage.total_episodes, storage.total_steps) == (1, 2)
    assert len(list(storage.get_episodes([0]))[0]["rewards"]) == 2


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_failed_metadata_write_keeps_metadata(tmp_path, data_format, monkeypatch):
    """A metadata write that stops halfway does not damage the previous file."""
    storage = _simple_storage(tmp_path, data_format)
    storage.update_episodes([_simple_episode(2)])
    files = sorted(tmp_path.iterdir())

    class FullDiskFile(io.StringIO):
        def __init__(self, path):
            super().__init__()
            self.file = open(path, "w")

        def write(self, text):
            self.file.write(text[: len(text) // 2])
            self.file.close()
            raise OSError("No space left on device")

    def fake_open(path, mode="r", **kwargs):
        if "w" in mode or "x" in mode:
            return FullDiskFile(path)
        return open(path, mode, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(minari_storage, "open", fake_open, raising=False)
        with pytest.raises(OSError, match="No space"):
            storage.update_metadata({"description": "new"})
    assert (storage.total_episodes, storage.total_steps) == (1, 2)
    assert sorted(tmp_path.iterdir()) == files


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_scalar_and_1d_ndarray_infos_round_trip_and_copy(tmp_path, data_format):
    """Round-trip 1D ndarray and 0D ndarray infos, and copy scalar infos between storages."""
    observation_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    action_space = spaces.Discrete(2)

    source = MinariStorage.new(
        tmp_path / "source", observation_space, action_space, data_format=data_format
    )
    target = MinariStorage.new(
        tmp_path / "target", observation_space, action_space, data_format=data_format
    )

    buffer = EpisodeBuffer(
        observations=np.zeros((3, 2), dtype=np.float32),
        actions=np.array([0, 1]),
        rewards=np.array([1.0, 2.0]),
        terminations=np.array([False, True]),
        truncations=np.array([False, False]),
        infos={
            "step": [0, 1, 2],
            "flag": np.array([True, False, True]),
            "score": [np.array(0.5), np.array(1.5), np.array(2.5)],
            "nested": {"vec": np.array([[1, 2], [3, 4], [5, 6]])},
        },
    )
    source.update_episodes([buffer])
    source_ep = next(iter(source.get_episodes([0])))
    expected_infos = {
        "step": np.array([0, 1, 2]),
        "flag": np.array([True, False, True]),
        "score": np.array([0.5, 1.5, 2.5]),
        "nested": {"vec": np.array([[1, 2], [3, 4], [5, 6]])},
    }
    np.testing.assert_equal(source_ep["infos"], expected_infos)

    target.update_from_storage(source)
    copied_ep = next(iter(target.get_episodes([0])))
    np.testing.assert_equal(copied_ep["infos"], expected_infos)


def test_arrow_decode_info_empty_shape_metadata():
    """Decode legacy Arrow info columns stored with empty shape metadata."""
    import pyarrow as pa

    from minari.dataset._storages.arrow_storage import _decode_info

    struct_type = pa.list_(pa.int64(), list_size=1)
    array = pa.FixedSizeListArray.from_arrays(
        np.array([10, 20, 30], dtype=np.int64), type=struct_type
    )
    info_array = pa.StructArray.from_arrays(
        [array], fields=[pa.field("step", struct_type, metadata={"shape": ""})]
    )
    decoded = _decode_info(info_array)
    np.testing.assert_array_equal(decoded["step"], np.array([10, 20, 30]))


@pytest.mark.parametrize("data_format", ["arrow", "parquet"])
def test_ragged_object_array_info_rejected_on_write(tmp_path, data_format):
    """Reject ragged object array infos on write, as they cannot be read back."""
    storage = MinariStorage.new(
        tmp_path / "source",
        spaces.Box(-1, 1, shape=(2,), dtype=np.float32),
        spaces.Discrete(2),
        data_format=data_format,
    )
    ragged = np.empty(3, dtype=object)
    ragged[:] = [[1, 2], [3], [4, 5, 6]]
    buffer = EpisodeBuffer(
        observations=np.zeros((3, 2), dtype=np.float32),
        actions=np.array([0, 1]),
        rewards=np.array([1.0, 2.0]),
        terminations=np.array([False, True]),
        truncations=np.array([False, False]),
        infos={"ragged": ragged},
    )
    with pytest.raises(ValueError, match="ragged"):
        storage.update_episodes([buffer])
    assert storage.total_episodes == 0


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_unreadable_totals_keep_episode_files(tmp_path, data_format, monkeypatch):
    """If the totals can't be read after a failed write, the files are kept."""
    storage = _simple_storage(tmp_path, data_format)
    update_metadata = MinariStorage.update_metadata
    total_steps = MinariStorage.total_steps
    broken = False

    def fail_totals(self, metadata):
        nonlocal broken
        if "total_steps" in metadata:
            broken = True
            raise OSError("disk error")
        update_metadata(self, metadata)

    def read_total_steps(self):
        if broken:
            raise OSError("metadata unreadable")
        return total_steps.fget(self)

    with monkeypatch.context() as patch:
        patch.setattr(MinariStorage, "update_metadata", fail_totals)
        patch.setattr(MinariStorage, "total_steps", property(read_total_steps))
        with pytest.raises(OSError, match="disk error") as error:
            storage.update_episodes([_simple_episode(2)])
    assert any("could not read the metadata" in n for n in error.value.__notes__)
    if data_format == "hdf5":
        import h5py

        with h5py.File(tmp_path / "main_data.hdf5") as file:
            assert "episode_0" in file
    else:
        assert (tmp_path / "0").exists()

    # The metadata does not count the kept files, so the next write replaces them.
    assert (storage.total_episodes, storage.total_steps) == (0, 0)
    with pytest.warns(UserWarning, match="removed the data of episode 0"):
        storage.update_episodes([_simple_episode(3)])
    assert (storage.total_episodes, storage.total_steps) == (1, 3)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_stale_temporary_metadata_files_are_ignored(tmp_path, data_format):
    """A temporary file that a crash leaves behind does not break the dataset."""
    storage = _simple_storage(tmp_path, data_format)
    storage.update_episodes([_simple_episode(2)])
    folders = [tmp_path] + ([] if data_format == "hdf5" else [tmp_path / "0"])
    for folder in folders:
        (folder / ".metadata.json.0123456789abcdef.tmp").write_text('{"trunc')

    storage.update_episodes([_simple_episode(3)])
    storage.update_metadata({"description": "new"})
    episodes = list(storage.get_episodes(range(2)))
    assert [len(episode["rewards"]) for episode in episodes] == [2, 3]


def test_metadata_write_uses_unique_temporary_files(tmp_path, monkeypatch):
    """Two writers don't share a temporary file, and none is left behind."""
    paths = []
    real_replace = os.replace

    def record_replace(source, destination):
        paths.append(pathlib.Path(source).name)
        real_replace(source, destination)

    monkeypatch.setattr(minari_storage.os, "replace", record_replace)
    target = tmp_path / "metadata.json"
    minari_storage.write_json_atomic(target, "{}")
    minari_storage.write_json_atomic(target, '{"a": 1}')
    assert len(set(paths)) == 2
    assert all(name.startswith(".metadata.json.") for name in paths)
    assert [path.name for path in tmp_path.iterdir()] == ["metadata.json"]
    assert json.loads(target.read_text()) == {"a": 1}
