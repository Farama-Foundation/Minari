import json
import os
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
from minari.dataset._storages import get_minari_storage, get_storage_keys
from minari.dataset.episode_data import EpisodeData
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


def test_add_step_rejects_array_before_mutating_buffer():
    buffer = EpisodeBuffer(
        observations=[0, 1],
        actions=[0],
        rewards=[1.0],
        terminations=[False],
        truncations=np.array([False]),
    )
    with pytest.raises(TypeError, match="add_step_data requires lists"):
        buffer.add_step_data(
            {
                "observation": 2,
                "action": 1,
                "reward": 2.0,
                "terminated": True,
                "truncated": False,
                "info": {},
            }
        )
    assert buffer.observations == [0, 1]
    assert buffer.actions == [0]
    assert buffer.rewards == [1.0]
    assert buffer.terminations == [False]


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
        assert isinstance(restored_space, spaces.Dict)
        assert list(restored_space.spaces) == ["z", "a"]
        np.testing.assert_array_equal(
            spaces.flatten(restored_space, observation),
            spaces.flatten(space, observation),
        )


def _assert_key_order(value, space):
    if isinstance(space, spaces.Dict):
        assert list(value.keys()) == list(space.spaces.keys())
        for key, subspace in space.spaces.items():
            _assert_key_order(value[key], subspace)
    elif isinstance(space, spaces.Tuple):
        for subvalue, subspace in zip(value, space.spaces):
            _assert_key_order(subvalue, subspace)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_dict_space_order_survives_episode_read(tmp_dataset_dir, data_format):
    nested = spaces.Dict(
        OrderedDict(
            [
                ("velocity", spaces.Box(-1, 1, shape=(1,))),
                ("position", spaces.Box(-1, 1, shape=(2,))),
            ]
        )
    )
    observation_space = spaces.Dict(
        OrderedDict(
            [
                ("velocity", spaces.Box(-1, 1, shape=(1,))),
                ("position", nested),
                ("camera", spaces.Tuple((nested, spaces.Discrete(3)))),
            ]
        )
    )
    action_space = spaces.Dict(
        OrderedDict([("throttle", spaces.Discrete(3)), ("brake", nested)])
    )
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=observation_space,
        action_space=action_space,
        data_format=data_format,
    )
    storage.update_episodes(
        [_generate_episode_buffer(observation_space, action_space, length=5)]
    )

    episode = next(iter(storage.get_episodes([0])))

    _assert_key_order(episode["observations"], observation_space)
    _assert_key_order(episode["actions"], action_space)


_FIELD = spaces.Box(-1, 1, shape=(1,))


@pytest.mark.parametrize(
    "declared_space, stored_space, message",
    [
        pytest.param(
            spaces.Dict({"xyz": _FIELD}),
            spaces.Dict({"xyz": _FIELD, "extra": _FIELD}),
            r"observations do not match the Dict space: missing \[\], unexpected \['extra'\]",
            id="unexpected",
        ),
        pytest.param(
            spaces.Dict({"xyz": _FIELD, "extra": _FIELD}),
            spaces.Dict({"xyz": _FIELD}),
            r"observations do not match the Dict space: missing \['extra'\], unexpected \[\]",
            id="missing",
        ),
        pytest.param(
            spaces.Dict({"outer": spaces.Dict({"xyz": _FIELD})}),
            spaces.Dict({"outer": spaces.Dict({"xyz": _FIELD, "extra": _FIELD})}),
            r"outer do not match the Dict space: missing \[\], unexpected \['extra'\]",
            id="nested_unexpected",
        ),
        pytest.param(
            spaces.Dict({"outer": spaces.Dict({"xyz": _FIELD, "extra": _FIELD})}),
            spaces.Dict({"outer": spaces.Dict({"xyz": _FIELD})}),
            r"outer do not match the Dict space: missing \['extra'\], unexpected \[\]",
            id="nested_missing",
        ),
    ],
)
def test_hdf5_episode_fields_must_match_dict_space(
    tmp_dataset_dir, declared_space, stored_space, message
):
    action_space = spaces.Discrete(3)
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=declared_space,
        action_space=action_space,
        data_format="hdf5",
    )
    storage.update_episodes(
        [_generate_episode_buffer(stored_space, action_space, length=5)]
    )

    with pytest.raises(ValueError, match=message):
        next(iter(storage.get_episodes([0])))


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
    for ep, storage_ep in zip(episodes, storage_episodes, strict=False):
        assert np.all(ep.observations == storage_ep["observations"])
        assert np.all(ep.actions == storage_ep["actions"])
        assert np.all(ep.rewards == storage_ep["rewards"])
        assert np.all(ep.terminations == storage_ep["terminations"])
        assert np.all(ep.truncations == storage_ep["truncations"])


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "space,values",
    [
        (spaces.Box(-9, 9, (2,), np.float64), np.float32([[0, 0.5], [1, -0.5]])),
        (spaces.Box(-9, 9, (2,), np.float32), np.float16([[0, np.nan], [1, -0.5]])),
        (spaces.Box(-9, 9, (2,), np.float64), np.int64([[0, 5], [1, -5]])),
        (spaces.MultiDiscrete([5, 5]), np.int32([[0, 4], [1, 3]])),
        (spaces.MultiBinary(2), np.bool_([[True, False], [True, True]])),
        (spaces.MultiBinary(2), np.int64([[1, 0], [1, 1]])),
    ],
)
def test_values_with_another_dtype_than_the_space(
    tmp_dataset_dir, data_format, space, values
):
    """Values that the dtype of the space can hold are stored, whatever their own dtype."""
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=spaces.Dict({"key": space}),
        action_space=space,
        data_format=data_format,
    )
    storage.update_episodes(
        [
            EpisodeBuffer(
                observations={"key": list(values)},
                actions=list(values[:1]),
                rewards=[1.0],
                terminations=[True],
                truncations=[False],
            )
        ]
    )

    (episode,) = storage.get_episodes([0])

    np.testing.assert_array_equal(episode["observations"]["key"], values)
    np.testing.assert_array_equal(episode["actions"], values[:1])
    if data_format != "hdf5":  # HDF5 keeps the dtype of the values
        assert episode["observations"]["key"].dtype == space.dtype
        assert episode["actions"].dtype == space.dtype


@pytest.mark.parametrize("data_format", ["arrow", "parquet"])
@pytest.mark.parametrize(
    "dtype,value",
    [(np.uint8, 0.5), (np.float32, 0.1), (np.float32, 1e300), (np.bool_, 2)],
)
def test_values_that_do_not_fit_the_space_dtype_are_rejected(
    tmp_dataset_dir, data_format, dtype, value
):
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=spaces.Box(0, 1, (1,), dtype),
        action_space=spaces.Discrete(2),
        data_format=data_format,
    )
    buffer = EpisodeBuffer(
        observations=[np.array([0]), np.array([value])],
        actions=[0],
        rewards=[1.0],
        terminations=[True],
        truncations=[False],
    )

    with pytest.raises(ValueError):
        storage.update_episodes([buffer])
    assert storage.total_episodes == 0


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
    for ep_id, storage_ep in zip([2, 0], storage_episodes, strict=False):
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
    for ep, storage_ep in zip(episodes, storage_episodes, strict=False):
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
    for ep, storage_ep in zip(episodes, storage_episodes, strict=False):
        obs = np.asarray(storage_ep["observations"])
        assert obs.shape == np.asarray(ep.observations).shape
        if not jpeg_encoding:
            assert np.array_equal(obs, np.asarray(ep.observations))


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_jpeg_actions_round_trip(tmp_dataset_dir, data_format):
    """The final observation has no corresponding image action."""
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=spaces.Discrete(3),
        action_space=spaces.Box(0, 255, shape=(32, 32), dtype=np.uint8),
        data_format=data_format,
    )
    actions = [np.full((32, 32), value, dtype=np.uint8) for value in (0, 255)]
    episode = EpisodeBuffer(
        observations=[0, 1, 2],
        actions=actions,
        rewards=[0.0, 1.0],
        terminations=[False, True],
        truncations=[False, False],
    )
    storage.update_episodes([episode])

    stored = next(iter(MinariStorage.read(tmp_dataset_dir).get_episodes([0])))
    np.testing.assert_array_equal(stored["observations"], [0, 1, 2])
    np.testing.assert_allclose(stored["actions"], actions, atol=1)


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "version, encodings, write_jpeg",
    [
        ("0.4.3", [False], False),
        ("0.5.2", [False], False),
        ("0.5.2", [True], False),  # JPEG support landed before the version bump.
        ("0.5.2", [False, True], False),  # A later writer appended an episode.
        ("0.5.3", [True], True),
        (None, [True], True),
    ],
)
def test_legacy_image_encoding(tmp_path, data_format, version, encodings, write_jpeg):
    """Decode each legacy episode and use the release default for new writes."""
    # Identical grayscale frames yield fixed-width JPEG data in HDF5.
    # The RGB frames have different compressed lengths.
    rgb = np.random.default_rng(42).integers(256, size=(3, 32, 32, 3), dtype=np.uint8)
    rgb[0] = 0
    frames = {"rgb": rgb, "gray": np.full((3, 32, 32), 128, dtype=np.uint8)}
    observation_space = spaces.Dict(
        {k: spaces.Box(0, 255, v.shape[1:], np.uint8) for k, v in frames.items()}
    )
    action_space = spaces.Discrete(2)
    episode = EpisodeBuffer(
        observations=frames,
        actions=[0, 1],
        rewards=[0.0, 0.0],
        terminations=[False, True],
        truncations=[False, False],
        infos={},
    )
    MinariStorage.new(
        tmp_path, observation_space, action_space, data_format=data_format
    )
    reference = {False: frames}
    for index, encoded in enumerate(encodings):
        writer = get_minari_storage(data_format)(
            tmp_path, observation_space, action_space, jpeg_encoding=encoded
        )
        writer.update_episodes([episode])
        if encoded:
            # Compare to an explicit JPEG decode, since compression is lossy.
            reference[True] = next(iter(writer.get_episodes([index])))["observations"]

    path = tmp_path / "metadata.json"
    metadata = json.loads(path.read_text())
    del metadata["jpeg_encoding"]
    if version is not None:
        metadata["minari_version"] = version
    path.write_text(json.dumps(metadata))

    storage = MinariStorage.read(tmp_path)
    assert storage.jpeg_encoding is write_jpeg
    storage.update_episodes([episode])
    reopened = MinariStorage.read(tmp_path)
    episodes = reopened.get_episodes(range(reopened.total_episodes))
    for actual, encoded in zip(episodes, encodings + [write_jpeg], strict=True):
        for key in frames:
            pixels = actual["observations"][key]
            assert pixels.shape == frames[key].shape
            np.testing.assert_array_equal(pixels, reference[encoded][key])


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
    assert np.array_equal(
        storage_ep["observations"], np.asarray(episodes[0].observations)
    )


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
    for i, result in zip(episode_indices, outs, strict=False):
        assert np.array(episodes[i].actions).sum() == result


@pytest.mark.parametrize("data_format", ["arrow", "parquet"])
def test_batch_write_scans_dataset_size_once(tmp_dataset_dir, data_format, monkeypatch):
    """Writing more episodes should not rescan the growing dataset for each one."""
    storage = MinariStorage.new(
        data_path=tmp_dataset_dir,
        observation_space=spaces.Discrete(3),
        action_space=spaces.Discrete(2),
        data_format=data_format,
    )
    scans = 0

    def track_size():
        nonlocal scans
        scans += 1
        return float(scans)

    monkeypatch.setattr(storage, "get_size", track_size)
    episode = EpisodeBuffer(
        observations=[0, 1, 2],
        actions=[0, 1],
        rewards=[1.0, 2.0],
        terminations=[False, True],
        truncations=[False, False],
    )
    storage.update_episodes(replace(episode, seed=i) for i in range(4))

    assert scans == 1
    assert storage.metadata["dataset_size"] == 1.0
    assert storage.total_episodes == 4
    assert storage.total_steps == 8
    assert list(storage.get_episode_metadata(range(4))) == [
        {"id": i, "seed": i, "total_steps": 2} for i in range(4)
    ]

    # A standalone metadata update still needs to refresh the size and merge keys.
    storage.update_episode_metadata([{"score": 3.0}], episode_indices=[1])
    assert scans == 2
    assert storage.metadata["dataset_size"] == 2.0
    assert list(storage.get_episode_metadata([1])) == [
        {"id": 1, "seed": 1, "total_steps": 2, "score": 3.0}
    ]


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

    for _episode in range(num_episodes):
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

    for _episode in range(num_episodes):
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
    for seed, ep_metadata in zip(seeds, episodes_metadata, strict=False):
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
    for index, (result, original) in enumerate(zip(actual, expected, strict=False)):
        assert result["id"] == index
        assert data_equivalence(result, {**original, "id": index})
    assert source.total_episodes == 3
    assert source.total_steps == 9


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


@pytest.mark.parametrize("source_format", get_storage_keys())
@pytest.mark.parametrize("target_format", get_storage_keys())
def test_episode_without_infos(tmp_path, source_format, target_format):
    """Episodes stored without infos are read, printed and copied with empty infos."""
    observation_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    action_space = spaces.Discrete(2)
    source, target = (
        MinariStorage.new(
            tmp_path / name, observation_space, action_space, data_format=data_format
        )
        for name, data_format in (("source", source_format), ("target", target_format))
    )
    buffer = EpisodeBuffer(
        observations=np.zeros((3, 2), dtype=np.float32),
        actions=np.array([0, 1]),
        rewards=np.array([1.0, 2.0]),
        terminations=np.array([False, True]),
        truncations=np.array([False, False]),
    )
    assert buffer.infos is None
    source.update_episodes([buffer])
    target.update_from_storage(source)

    for storage in (source, target):
        episode = next(iter(storage.get_episodes([0])))
        assert episode["infos"] == {}
        assert "infos=dict with the following keys: []" in repr(EpisodeData(**episode))


def test_arrow_decode_sliced_fixed_size_list():
    import pyarrow as pa

    from minari.dataset._storages.arrow_storage import _decode_space

    space = spaces.Box(0, 20, shape=(2, 2), dtype=np.float32)
    source = np.arange(16, dtype=np.float32)
    values = pa.FixedSizeListArray.from_arrays(source, 4)

    decoded = _decode_space(space, values[1:-1])

    assert isinstance(decoded, np.ndarray)
    np.testing.assert_array_equal(decoded, source[4:12].reshape(2, 2, 2), strict=True)
    np.copyto(decoded, 0)
    assert values[1].as_py() == [4, 5, 6, 7]


@pytest.mark.parametrize("rows", [[], [[1, 2], None, [3, 4]]])
def test_arrow_decode_rejects_empty_or_missing_rows(rows):
    import pyarrow as pa

    from minari.dataset._storages.arrow_storage import _decode_space

    values = pa.array(rows, type=pa.list_(pa.float32(), 2))
    with pytest.raises(ValueError):
        _decode_space(spaces.Box(0, 5, shape=(2,)), values)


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
def test_update_episodes_appends_to_existing_episode(tmp_path, data_format):
    """Appending with a stored episode id keeps earlier steps and accumulates total_steps."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    storage = MinariStorage.new(tmp_path / "dataset", box, box, data_format=data_format)

    def make_buffer(
        observations, actions, rewards, terminations, truncations, **kwargs
    ):
        return EpisodeBuffer(
            observations=np.array(observations, dtype=np.float32).reshape(-1, 1),
            actions=np.array(actions, dtype=np.float32).reshape(-1, 1),
            rewards=np.array(rewards, dtype=np.float64),
            terminations=np.array(terminations, dtype=np.bool_),
            truncations=np.array(truncations, dtype=np.bool_),
            **kwargs,
        )

    storage.update_episodes(
        [
            make_buffer(
                [0, 1, 2, 3],
                [10, 11, 12],
                [1.0, 2.0, 3.0],
                [False, False, False],
                [False, False, False],
                seed=7,
                options={"mode": "train"},
            ),
            make_buffer(
                [9, 10],
                [99],
                [9.0],
                [True],
                [False],
            ),
        ]
    )

    storage.update_episodes(
        [
            make_buffer(
                [4, 5],
                [13, 14],
                [4.0, 5.0],
                [False, False],
                [False, False],
                id=0,
            ),
            make_buffer(
                [6],
                [15],
                [6.0],
                [True],
                [False],
                id=0,
            ),
        ]
    )

    assert storage.total_episodes == 2
    assert storage.total_steps == 7

    ep0, ep1 = list(storage.get_episodes([0, 1]))
    np.testing.assert_array_equal(
        ep0["observations"].reshape(-1), [0, 1, 2, 3, 4, 5, 6]
    )
    np.testing.assert_array_equal(ep0["actions"].reshape(-1), [10, 11, 12, 13, 14, 15])
    np.testing.assert_array_equal(ep0["rewards"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    np.testing.assert_array_equal(
        ep0["terminations"], [False, False, False, False, False, True]
    )
    np.testing.assert_array_equal(ep0["truncations"], [False] * 6)
    np.testing.assert_array_equal(ep1["rewards"], [9.0])

    meta0, meta1 = list(storage.get_episode_metadata([0, 1]))
    assert int(meta0["total_steps"]) == 6
    assert meta0["seed"] == 7
    assert meta0["options"] == {"mode": "train"}
    assert int(meta1["total_steps"]) == 1


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_update_episodes_append_with_infos_and_structured_spaces(tmp_path, data_format):
    """Appending works with Dict/Tuple/Text spaces and nested infos."""
    obs_space = spaces.Dict(
        {
            "vec": spaces.Box(-1, 1, shape=(2,), dtype=np.float32),
            "label": spaces.Text(max_length=8),
        }
    )
    act_space = spaces.Tuple((spaces.Discrete(3), spaces.Box(-1, 1, shape=(1,))))
    storage = MinariStorage.new(
        tmp_path / "dataset", obs_space, act_space, data_format=data_format
    )

    first = EpisodeBuffer(
        observations={
            "vec": np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float32),
            "label": ["a", "b", "c"],
        },
        actions=(
            np.array([0, 1]),
            np.array([[0.1], [0.2]], dtype=np.float32),
        ),
        rewards=np.array([1.0, 2.0], dtype=np.float32),
        terminations=np.array([False, False]),
        truncations=np.array([False, False]),
        infos={
            "step": np.array([0, 1, 2]),
            "nested": {"mat": np.arange(12, dtype=np.float32).reshape(3, 2, 2)},
        },
    )
    second = EpisodeBuffer(
        id=0,
        observations={
            "vec": np.array([[6.0, 7.0], [8.0, 9.0]], dtype=np.float32),
            "label": ["d", "e"],
        },
        actions=(
            np.array([2, 0]),
            np.array([[0.3], [0.4]], dtype=np.float32),
        ),
        rewards=np.array([3.0, 4.0], dtype=np.float64),
        terminations=np.array([False, True]),
        truncations=np.array([False, False]),
        infos={
            "step": np.array([3, 4]),
            "nested": {"mat": np.arange(12, 20, dtype=np.float32).reshape(2, 2, 2)},
        },
    )

    storage.update_episodes([first])
    storage.update_episodes([second])

    ep = next(iter(storage.get_episodes([0])))
    meta = next(iter(storage.get_episode_metadata([0])))
    assert int(meta["total_steps"]) == 4
    assert storage.total_steps == 4
    assert ep["observations"]["label"] == ["a", "b", "c", "d", "e"]
    np.testing.assert_array_equal(ep["actions"][0], [0, 1, 2, 0])
    np.testing.assert_allclose(ep["rewards"], [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(ep["infos"]["step"], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(
        ep["infos"]["nested"]["mat"],
        np.arange(20, dtype=np.float32).reshape(5, 2, 2),
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("jpeg_encoding", [True, False])
def test_update_episodes_append_image_observations(
    tmp_path, data_format, jpeg_encoding
):
    """Appending works for image observations with and without JPEG encoding."""
    obs_space = spaces.Box(0, 255, shape=(64, 64, 3), dtype=np.uint8)
    act_space = spaces.Discrete(2)
    storage = MinariStorage.new(
        tmp_path / "dataset",
        obs_space,
        act_space,
        data_format=data_format,
        jpeg_encoding=jpeg_encoding,
    )

    first_obs = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    second_obs = np.full((2, 64, 64, 3), 255, dtype=np.uint8)
    storage.update_episodes(
        [
            EpisodeBuffer(
                observations=first_obs,
                actions=np.array([0, 1]),
                rewards=np.array([1.0, 2.0]),
                terminations=np.array([False, False]),
                truncations=np.array([False, False]),
            )
        ]
    )
    storage.update_episodes(
        [
            EpisodeBuffer(
                id=0,
                observations=second_obs,
                actions=np.array([1, 0]),
                rewards=np.array([3.0, 4.0]),
                terminations=np.array([False, True]),
                truncations=np.array([False, False]),
            )
        ]
    )

    ep = next(iter(storage.get_episodes([0])))
    meta = next(iter(storage.get_episode_metadata([0])))
    assert int(meta["total_steps"]) == 4
    assert ep["observations"].shape == (5, 64, 64, 3)
    np.testing.assert_array_equal(ep["rewards"], [1.0, 2.0, 3.0, 4.0])
    if not jpeg_encoding:
        np.testing.assert_array_equal(
            ep["observations"], np.concatenate([first_obs, second_obs], axis=0)
        )


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("stored_has_infos", [True, False])
def test_update_episodes_append_rejects_infos_mismatch(
    tmp_path, data_format, stored_has_infos
):
    """Appending raises, and keeps the stored episode, if only one side has infos."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    storage = MinariStorage.new(tmp_path / "dataset", box, box, data_format=data_format)

    def make_buffer(num_obs, num_steps, has_infos, **kwargs):
        return EpisodeBuffer(
            observations=np.zeros((num_obs, 1), dtype=np.float32),
            actions=np.zeros((num_steps, 1), dtype=np.float32),
            rewards=np.zeros(num_steps),
            terminations=np.zeros(num_steps, dtype=np.bool_),
            truncations=np.zeros(num_steps, dtype=np.bool_),
            infos={"step": np.arange(num_obs)} if has_infos else None,
            **kwargs,
        )

    storage.update_episodes([make_buffer(4, 3, stored_has_infos)])
    with pytest.raises(ValueError, match="the keys don't match"):
        storage.update_episodes([make_buffer(2, 2, not stored_has_infos, id=0)])

    assert storage.total_steps == 3
    assert len(next(iter(storage.get_episodes([0])))["rewards"]) == 3


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_update_episodes_append_with_empty_infos(tmp_path, data_format):
    """Empty infos count as no infos when appending."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    storage = MinariStorage.new(tmp_path / "dataset", box, box, data_format=data_format)
    for episode_id, num_obs, infos in [(None, 3, {}), (0, 2, {}), (0, 2, None)]:
        storage.update_episodes(
            [
                EpisodeBuffer(
                    id=episode_id,
                    observations=np.zeros((num_obs, 1), dtype=np.float32),
                    actions=np.zeros((2, 1), dtype=np.float32),
                    rewards=np.zeros(2),
                    terminations=np.zeros(2, dtype=np.bool_),
                    truncations=np.zeros(2, dtype=np.bool_),
                    infos=infos,
                )
            ]
        )
    assert len(next(iter(storage.get_episodes([0])))["rewards"]) == 6


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "num_obs, infos",
    [
        pytest.param(2, {"a": np.zeros(2), "n": {"b": np.zeros(2)}}, id="extra_obs"),
        pytest.param(1, {"a": np.zeros(2), "n": {"b": np.zeros(1)}}, id="info_length"),
        pytest.param(
            1, {"a": np.zeros(1), "n": {"b": np.zeros(2)}}, id="nested_length"
        ),
        pytest.param(1, {"c": np.zeros(1), "n": {"b": np.zeros(1)}}, id="other_key"),
        pytest.param(1, {"a": np.zeros(1), "n": {"c": np.zeros(1)}}, id="nested_key"),
        pytest.param(1, {"n": {"b": np.zeros(1)}}, id="missing_key"),
        pytest.param(1, {"a": np.zeros(1), "n": np.zeros(1)}, id="not_nested"),
        pytest.param(1, {"a": np.zeros((1, 2)), "n": {"b": np.zeros(1)}}, id="shape"),
        pytest.param(1, {"a": ["text"], "n": {"b": np.zeros(1)}}, id="text"),
    ],
)
def test_rejected_append_leaves_the_episode_unchanged(
    tmp_path, data_format, num_obs, infos
):
    """An append that doesn't fit raises before anything is written."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format=data_format)
    stored = EpisodeBuffer(
        observations=np.array([[1], [2], [3]], dtype=np.float32),
        actions=np.array([[4], [5]], dtype=np.float32),
        rewards=np.array([6.0, 7.0]),
        terminations=np.array([False, True]),
        truncations=np.array([True, False]),
        infos={"a": np.array([8.0, 9.0, 10.0]), "n": {"b": np.array([1.0, 2.0, 3.0])}},
    )
    storage.update_episodes([stored])

    with pytest.raises((ValueError, TypeError)):
        storage.update_episodes(
            [
                EpisodeBuffer(
                    id=0,
                    observations=np.zeros((num_obs, 1), dtype=np.float32),
                    actions=np.zeros((1, 1), dtype=np.float32),
                    rewards=np.zeros(1),
                    terminations=np.zeros(1, dtype=np.bool_),
                    truncations=np.zeros(1, dtype=np.bool_),
                    infos=infos,
                )
            ]
        )

    storage = MinariStorage.read(path)
    assert storage.total_steps == 2
    assert storage.total_episodes == 1
    assert next(iter(storage.get_episode_metadata([0])))["total_steps"] == 2
    episode = next(iter(storage.get_episodes([0])))
    for key in ("observations", "actions", "rewards", "terminations", "truncations"):
        np.testing.assert_array_equal(episode[key], getattr(stored, key))
    assert episode["infos"].keys() == {"a", "n"}
    assert episode["infos"]["n"].keys() == {"b"}
    np.testing.assert_array_equal(episode["infos"]["a"], [8.0, 9.0, 10.0])
    np.testing.assert_array_equal(episode["infos"]["n"]["b"], [1.0, 2.0, 3.0])


def _make_steps(num_obs, rewards, **kwargs):
    num_steps = len(rewards)
    return EpisodeBuffer(
        observations=np.zeros((num_obs, 1), dtype=np.float32),
        actions=np.zeros((num_steps, 1), dtype=np.float32),
        rewards=rewards,
        terminations=np.zeros(num_steps, dtype=np.bool_),
        truncations=np.zeros(num_steps, dtype=np.bool_),
        **kwargs,
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "stored, new",
    [
        pytest.param(np.array([1]), np.array([0.5]), id="int_float"),
        pytest.param(
            np.array([1], np.float32), np.array([0.1], np.float64), id="float32_float64"
        ),
        pytest.param(
            np.array([1], np.int8), np.array([1000], np.int64), id="int8_int64"
        ),
    ],
)
def test_append_keeps_values_of_another_dtype(tmp_path, data_format, stored, new):
    """Appended values are not rounded to the dtype of the stored ones."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format=data_format)
    storage.update_episodes([_make_steps(2, stored)])
    storage.update_episodes([_make_steps(1, new, id=0)])
    storage.update_episodes([_make_steps(1, stored, id=0)])

    storage = MinariStorage.read(path)
    assert storage.total_steps == 3
    episode = next(iter(storage.get_episodes([0])))
    assert episode["rewards"].tolist() == [stored[0], new[0], stored[0]]


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_append_rejects_values_without_a_common_dtype(tmp_path, data_format):
    """An append is rejected if a stored value would have to be rounded."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format=data_format)
    large = 2**53 + 1  # not a float64
    storage.update_episodes([_make_steps(2, np.array([large]))])
    with pytest.raises(ValueError):
        storage.update_episodes([_make_steps(1, np.array([0.5]), id=0)])

    storage = MinariStorage.read(path)
    assert storage.total_steps == 1
    assert next(iter(storage.get_episodes([0])))["rewards"].tolist() == [large]


def _snapshot(path):
    """Reopen a dataset and return everything stored in it."""
    storage = MinariStorage.read(path)
    indices = range(storage.total_episodes)
    return {
        "total_steps": storage.total_steps,
        "episodes": list(storage.get_episodes(indices)),
        "metadata": list(storage.get_episode_metadata(indices)),
    }


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("seed", [None, 6])
def test_append_with_unsupported_options_changes_nothing(tmp_path, data_format, seed):
    """Options that can't be stored are rejected before anything is written."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format=data_format)
    storage.update_episodes([_make_steps(2, np.array([1.0]))])
    before = _snapshot(path)
    bad_options = {"good": 1, "bad": object()}
    with pytest.raises(TypeError):
        storage.update_episodes(
            [_make_steps(1, np.array([2.0]), id=0, seed=seed, options=bad_options)]
        )
    np.testing.assert_equal(_snapshot(path), before)

    storage.update_episodes([_make_steps(1, np.array([2.0]), id=0)])
    after = _snapshot(path)
    assert after["episodes"][0]["rewards"].tolist() == [1.0, 2.0]
    assert after["metadata"] == [{"id": 0, "total_steps": 2}]


@pytest.mark.parametrize(
    "stored, bad, good",
    [
        pytest.param(["a", "b"], ["c\x00d"], ["c"], id="nul"),
        pytest.param(np.array([b"a", b"b"]), ["c"], np.array([b"c"]), id="bytes_str"),
        pytest.param([1j, 2j], ["c"], [3j], id="complex_str"),
    ],
)
def test_hdf5_append_with_unsupported_info_changes_nothing(tmp_path, stored, bad, good):
    """Values that HDF5 can't convert are found before the episode is changed."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format="hdf5")
    storage.update_episodes([_make_steps(2, np.array([1]), infos={"info": stored})])
    before = _snapshot(path)
    with pytest.raises(ValueError):
        storage.update_episodes(
            [_make_steps(1, np.array([2]), id=0, infos={"info": bad})]
        )
    np.testing.assert_equal(_snapshot(path), before)

    storage.update_episodes([_make_steps(1, np.array([2]), id=0, infos={"info": good})])
    after = _snapshot(path)
    assert after["total_steps"] == after["metadata"][0]["total_steps"] == 2
    assert after["episodes"][0]["rewards"].tolist() == [1, 2]
    assert list(after["episodes"][0]["infos"]["info"]) == [*stored, *good]


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_append_rejects_images_of_another_size(tmp_path, data_format):
    """Images that can't be read together with the stored ones are rejected."""
    image_space = spaces.Box(0, 255, (32, 32, 3), np.uint8)
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, image_space, box, data_format=data_format)
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    storage.update_episodes(
        [replace(_make_steps(2, np.array([1.0])), observations=images)]
    )
    before = _snapshot(path)
    with pytest.raises(ValueError):
        storage.update_episodes(
            [
                replace(
                    _make_steps(1, np.array([2.0]), id=0),
                    observations=images[:1, :16, :16],
                )
            ]
        )
    np.testing.assert_equal(_snapshot(path), before)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_append_keeps_the_reset_seed_and_options(tmp_path, data_format):
    """An append can repeat the stored seed and options, but not change them."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format=data_format)
    reset = {"seed": 0, "options": {"mode": "train", "nested": {"goal": [1, 2]}}}
    storage.update_episodes([_make_steps(2, np.array([1.0]), **reset)])
    before = _snapshot(path)
    for conflict in (
        {"seed": 6},
        {"options": {"mode": "test", "nested": {"goal": [1, 2]}}},
        {"options": {"mode": "train"}},
    ):
        with pytest.raises(ValueError, match="doesn't match the episode"):
            storage.update_episodes(
                [_make_steps(1, np.array([2.0]), id=0, **{**reset, **conflict})]
            )
        np.testing.assert_equal(_snapshot(path), before)

    for same in (reset, {}, {"options": {}}):
        storage.update_episodes([_make_steps(1, np.array([2.0]), id=0, **same)])
    after = _snapshot(path)
    assert after["total_steps"] == 4
    before["metadata"][0]["total_steps"] = 4
    np.testing.assert_equal(after["metadata"], before["metadata"])


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_totals_count_the_episodes_before_a_rejected_one(tmp_path, data_format):
    """The totals match the stored steps after a batch fails, and after a retry."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format=data_format)
    storage.update_episodes([_make_steps(2, np.array([1.0]))])

    def check(rewards):
        storage = MinariStorage.read(path)
        episodes = list(storage.get_episodes(range(storage.total_episodes)))
        metadata = list(storage.get_episode_metadata(range(storage.total_episodes)))
        assert [ep["rewards"].tolist() for ep in episodes] == rewards
        assert [ep["total_steps"] for ep in metadata] == [len(r) for r in rewards]
        assert storage.total_steps == sum(len(r) for r in rewards)
        assert storage.metadata["dataset_size"] == storage.get_size()

    with pytest.raises(ValueError):
        storage.update_episodes(
            [
                _make_steps(1, np.array([2.0]), id=0),
                _make_steps(2, np.array([5.0])),
                _make_steps(2, np.array([3.0]), id=0),
            ]
        )
    check([[1.0, 2.0], [5.0]])

    storage.update_episodes([_make_steps(1, np.array([3.0]), id=0)])
    check([[1.0, 2.0, 3.0], [5.0]])


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "bad_data",
    [
        {"infos": {"ragged": np.array([[1], [1, 2]], dtype=object)}},
        {"options": {"unsupported": object()}},
    ],
    ids=["infos", "options"],
)
def test_retry_after_a_new_episode_fails(tmp_path, data_format, bad_data):
    """A new episode that can't be written leaves nothing behind."""
    box = spaces.Box(-10, 10, (1,), np.float32)
    path = tmp_path / "dataset"
    storage = MinariStorage.new(path, box, box, data_format=data_format)
    with pytest.raises((ValueError, TypeError)):
        storage.update_episodes([_make_steps(2, np.array([1.0]), **bad_data)])
    storage.update_episodes([_make_steps(2, np.array([2.0]))])

    storage = MinariStorage.read(path)
    assert (storage.total_episodes, storage.total_steps) == (1, 1)
    assert next(iter(storage.get_episodes([0])))["rewards"].tolist() == [2.0]
