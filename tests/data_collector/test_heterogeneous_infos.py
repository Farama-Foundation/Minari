"""Infos whose keys change between steps are stored padded with NaN."""

import copy
from collections import OrderedDict, defaultdict
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from minari import (
    DataCollector,
    MinariDataset,
    StepData,
    StepDataCallback,
    combine_datasets,
)
from minari.data_collector import EpisodeBuffer
from minari.dataset._storages import get_storage_keys
from minari.dataset.minari_storage import MinariStorage


NAN = np.nan
EPISODE_STEPS = 3


class ChangingInfoEnv(gym.Env):
    """Report different info keys at reset, at every step and at the last step."""

    observation_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.timestep = 0
        info = {
            "x_position": 0.0,
            "initial_qpos": np.array([1, 2], dtype=np.int32),
            "is_initial": True,
        }
        return self.observation_space.sample(), info

    def step(self, action):
        self.timestep += 1
        info = {
            "x_position": float(self.timestep),
            "x_velocity": np.float32(0.5 * self.timestep),
            "contact": {"force": np.full((2, 2), self.timestep, dtype=np.float32)},
        }
        terminated = self.timestep == EPISODE_STEPS
        info["is_success"] = np.bool_(terminated)
        if terminated:
            info["episode"] = {"l": self.timestep, "success": True}
        return self.observation_space.sample(), 1.0, terminated, False, info


def _step_data(info) -> StepData:
    return {
        "observation": np.zeros(1, dtype=np.float32),
        "action": 0,
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "info": info,
    }


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_collect_infos_with_changing_keys(data_format):
    """Every info array keeps one entry per observation, NaN where not reported."""
    with DataCollector(
        ChangingInfoEnv(), record_infos=True, data_format=data_format
    ) as collector:
        collector.reset(seed=0)
        for _ in range(EPISODE_STEPS):
            collector.step(0)
        # The second episode is cut short by `reset`, before `episode` is reported.
        collector.reset(seed=1)
        collector.step(0)
        collector.reset(seed=2)
        dataset = collector.create_dataset("changing-infos/test-v0")

    dataset = MinariDataset(dataset.storage.data_path)
    assert dataset.total_episodes == 2
    complete, cut_short = dataset.iterate_episodes()

    force = np.stack([np.full((2, 2), step) for step in (NAN, 1, 2, 3)])
    np.testing.assert_equal(
        complete.infos,
        {
            "x_position": np.array([0.0, 1.0, 2.0, 3.0]),
            "initial_qpos": np.array([[1, 2], [NAN, NAN], [NAN, NAN], [NAN, NAN]]),
            "is_initial": np.array([1, NAN, NAN, NAN]),
            "x_velocity": np.array([NAN, 0.5, 1.0, 1.5]),
            "contact": {"force": force},
            "is_success": np.array([NAN, 0, 0, 1]),
            "episode": {
                "l": np.array([NAN, NAN, NAN, 3]),
                "success": np.array([NAN, NAN, NAN, 1]),
            },
        },
    )
    # Floating-point infos keep their precision, other numeric types become float64.
    assert complete.infos["x_velocity"].dtype == np.float32
    assert complete.infos["contact"]["force"].dtype == np.float32
    assert complete.infos["initial_qpos"].dtype == np.float64
    assert complete.infos["episode"]["l"].dtype == np.float64

    np.testing.assert_equal(
        cut_short.infos,
        {
            "x_position": np.array([0.0, 1.0]),
            "initial_qpos": np.array([[1, 2], [NAN, NAN]]),
            "is_initial": np.array([1, NAN]),
            "x_velocity": np.array([NAN, 0.5]),
            "contact": {"force": force[:2]},
            "is_success": np.array([NAN, 0]),
        },
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_collect_infos_with_episode_statistics(data_format):
    """`RecordEpisodeStatistics` only adds its info at the end of an episode."""
    env = gym.wrappers.RecordEpisodeStatistics(gym.make("CartPole-v1"))
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        collector.reset(seed=0)
        collector.action_space.seed(0)
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, info = collector.step(
                collector.action_space.sample()
            )
        dataset = collector.create_dataset("cartpole/statistics-infos-v0")

    episode = dataset[0]
    statistics = episode.infos["episode"]
    assert statistics.keys() == info["episode"].keys()
    for key, values in statistics.items():
        assert values.shape == (len(episode) + 1,)
        assert np.isnan(values[:-1]).all()
        assert values[-1] == info["episode"][key]
    assert statistics["r"][-1] == episode.rewards.sum()
    assert statistics["l"][-1] == len(episode)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_collect_infos_from_mujoco_env(data_format):
    """MuJoCo v5 environments report fewer infos at reset than at each step."""
    pytest.importorskip("mujoco")
    with DataCollector(
        gym.make("Hopper-v5"), record_infos=True, data_format=data_format
    ) as collector:
        _, reset_info = collector.reset(seed=0)
        collector.action_space.seed(0)
        step_infos = [
            collector.step(collector.action_space.sample())[4] for _ in range(3)
        ]
        dataset = collector.create_dataset("hopper/infos-v0")

    assert reset_info.keys() < step_infos[0].keys()
    infos = dataset[0].infos
    assert infos.keys() == step_infos[0].keys()
    for key, values in infos.items():
        expected = [reset_info.get(key, NAN)] + [info[key] for info in step_infos]
        np.testing.assert_array_equal(values, expected)


def test_pad_infos_without_reset_info():
    """A key reported late is padded to the length of the infos already stored."""
    buffer = EpisodeBuffer(observations=np.zeros(1, dtype=np.float32))
    buffer = buffer.add_step_data(_step_data({"a": 1.0}))
    buffer = buffer.add_step_data(_step_data({"a": 2.0, "b": (3.0, np.ones(2))}))
    buffer = buffer.add_step_data(_step_data({}))

    np.testing.assert_equal(
        buffer.infos,
        {
            "a": [1.0, 2.0, NAN],
            "b": ([NAN, 3.0, NAN], [np.full(2, NAN), np.ones(2), np.full(2, NAN)]),
        },
    )


def test_pad_infos_inside_nested_dict():
    """Keys can change inside a nested dictionary that is always present."""
    buffer = EpisodeBuffer(
        observations=np.zeros(1, dtype=np.float32), infos={"contact": {"left": 1.0}}
    )
    buffer = buffer.add_step_data(_step_data({"contact": {"left": 2.0}}))
    buffer = buffer.add_step_data(_step_data({"contact": {"right": 3.0}}))

    np.testing.assert_equal(
        buffer.infos,
        {"contact": {"left": [1.0, 2.0, NAN], "right": [NAN, NAN, 3.0]}},
    )


@pytest.mark.parametrize(
    "dict_type", [OrderedDict, lambda items: defaultdict(float, items)]
)
def test_pad_infos_with_dict_subclasses(dict_type):
    """Steps after a padded one accept subclasses of `dict` at every level."""
    buffer = EpisodeBuffer(
        observations=np.zeros(1, dtype=np.float32),
        infos=dict_type({"nested": dict_type({"a": 0.0})}),
    )
    for step in (1.0, 2.0):
        info = dict_type({"nested": dict_type({"a": step}), "b": step})
        buffer = buffer.add_step_data(_step_data(info))
    buffer = buffer.add_step_data(_step_data(dict_type({"b": 3.0})))

    np.testing.assert_equal(
        buffer.infos,
        {"nested": {"a": [0.0, 1.0, 2.0, NAN]}, "b": [NAN, 1.0, 2.0, 3.0]},
    )


def test_padding_does_not_change_returned_infos():
    """The infos returned to the user only have the keys the environment reported."""
    with DataCollector(ChangingInfoEnv(), record_infos=True) as collector:
        _, reset_info = collector.reset(seed=0)
        info = collector.step(0)[4]

    assert reset_info.keys() == {"x_position", "initial_qpos", "is_initial"}
    assert info.keys() == {"x_position", "x_velocity", "contact", "is_success"}


class ScriptedInfoEnv(gym.Env):
    """Return the given infos, one list of infos per episode."""

    observation_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, *episodes):
        self.episodes = iter(episodes)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.infos = list(next(self.episodes, [{}]))
        return np.zeros(1, dtype=np.float32), self.infos.pop(0)

    def step(self, action):
        info = self.infos.pop(0)
        return np.zeros(1, dtype=np.float32), 1.0, not self.infos, False, info


def _info_buffer(infos) -> EpisodeBuffer:
    """Return a buffer after reset, with a single observation."""
    observation: Any = np.zeros(1, dtype=np.float32)
    return EpisodeBuffer(observations=observation, infos=infos)


def _collect_episode(collector, num_steps):
    collector.reset()
    for _ in range(num_steps):
        collector.step(0)


@pytest.mark.parametrize("data_format", ["arrow", "parquet"])
def test_unpadded_integers_are_not_rounded(data_format):
    """Integers of mixed types stay exact if the key is present at every step."""
    values = [0, np.uint64(2**60 + 1), np.uint64(2**60 + 3)]
    env = ScriptedInfoEnv([{"id": value} for value in values])
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 2)
        dataset = collector.create_dataset("unpadded-integers/test-v0")

    stored = dataset[0].infos["id"]
    assert stored.dtype == np.int64
    assert stored.tolist() == [int(value) for value in values]


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "bad_infos, error",
    [
        ([{"x": 1.0}, {"x": 2.0}, {"x": 3.0, "reason": "fell"}], "'reason'"),
        (
            [{"c": {"f": np.ones(2)}}, {"c": {}}, {"c": {"f": np.ones(3)}}],
            r"'c/f' has shape \(3,\)",
        ),
        ([{"x": 1.0}, {"x": 2.0}, {"x": np.ones(1)}], r"'x' has shape \(1,\)"),
        ([{"x": 1.0}, {"x": 2.0}, {"x": {"y": 3.0}}], "'x' has a value of type dict"),
        ([{"x": 1.0}, {"x": 2.0}, {"x": "a"}], "'x' has a value of type str"),
        ([{"x": "a"}, {"x": "b"}, {"x": 1.0}], "'x' has a value of type float"),
        ([{"x": 1.0}, {"x": 2.0}, {"x": [3.0]}], "'x' has a value of type list"),
    ],
)
def test_rejected_info_keeps_collected_data(data_format, bad_infos, error):
    """A rejected info leaves the earlier steps and episodes ready to be saved."""
    env = ScriptedInfoEnv([{"x": 0.0}, {"x": 1.0}], bad_infos)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 1)
        _collect_episode(collector, 1)
        with pytest.raises(ValueError, match=error):
            collector.step(0)
        # Going on would join two states that do not follow each other.
        with pytest.raises(gym.error.ResetNeeded, match="reset"):
            collector.step(0)
        collector.reset()
        dataset = collector.create_dataset("rejected-info/test-v0")

    assert dataset.total_episodes == 2
    assert [bool(ep.truncations[-1]) for ep in dataset.iterate_episodes()] == [
        False,
        True,
    ]
    for episode in dataset.iterate_episodes():
        assert len(episode.observations) == 2
        assert len(episode.rewards) == 1
        for values in episode.infos.values():
            values = values["f"] if isinstance(values, dict) else values
            assert len(values) == 2


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "values",
    [
        [None, 1.0, 2.0, 3.0],
        [None, None, 1.0, None],
        [1.0, None, None, 2.0],
        [None, np.ones(5), None, np.ones(5)],
    ],
)
def test_none_counts_as_missing(data_format, values):
    """`None` is filled with NaN and does not change the padding of other keys."""
    infos = [{"g": value, "never": None} for value in values]
    infos[-1]["late"] = True
    env = ScriptedInfoEnv(infos)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 3)
        dataset = collector.create_dataset("none-infos/test-v0")

    shape = np.shape(values[-1] if values[-1] is not None else values[-2])
    expected = np.stack([np.full(shape, NAN if v is None else v) for v in values])
    np.testing.assert_equal(
        dataset[0].infos, {"g": expected, "late": np.array([NAN, NAN, NAN, 1])}
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("reported_at_reset", [True, False])
def test_padded_uint64_is_not_negative(data_format, reported_at_reset):
    """Large unsigned integers must not be stored as negative numbers.

    Padding stores them as float64, so the value is rounded to the nearest float.
    """
    value = np.uint64(2**64 - 1)
    infos = [{"id": value}, {}] if reported_at_reset else [{}, {"id": value}]

    class SetInfo(gym.Wrapper):
        def reset(self, **kwargs):
            return self.env.reset(**kwargs)[0], infos[0]

        def step(self, action):
            return *self.env.step(action)[:4], infos[1]

    env = SetInfo(ChangingInfoEnv())
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        collector.reset(seed=0)
        collector.step(0)
        dataset = collector.create_dataset("padded-uint64/test-v0")

    expected = [float(value), NAN] if reported_at_reset else [NAN, float(value)]
    np.testing.assert_array_equal(dataset[0].infos["id"], expected)


@pytest.mark.parametrize(
    "value, value_type",
    [("reach", "str with dtype <U5"), (np.array(["a"]), "ndarray with dtype <U1")],
)
def test_pad_infos_rejects_non_numeric_values(value, value_type):
    buffer = EpisodeBuffer(
        observations=np.zeros(1, dtype=np.float32), infos={"task": value}
    )
    with pytest.raises(ValueError, match=f"'task'.*{value_type}.*StepDataCallback"):
        buffer.add_step_data(_step_data({}))


@pytest.mark.parametrize(
    "reset_info, step_infos",
    [
        ({"pair": [1.0, 2.0]}, [{}]),
        ({}, [{"pair": [1.0, 2.0]}]),
        ({}, [{}, {"pair": {"values": [1.0, 2.0]}}]),
        # Lists are also rejected if they are present at every step.
        ({"pair": [1.0, 2.0]}, [{"pair": [3.0, 4.0]}]),
        ({"pair": []}, [{"pair": []}]),
        ({"pair": [(1, 2)]}, [{"pair": [(3, 4)]}]),
        ({"pair": ([1.0],)}, [{"pair": ([2.0],)}]),
        ({"pair": [1.0, 2.0]}, [{"pair": 3.0}]),
        (None, [{"pair": [1.0, 2.0]}]),
    ],
)
def test_infos_reject_list_values(reset_info, step_infos):
    buffer = EpisodeBuffer(observations=np.zeros(1, dtype=np.float32), infos=reset_info)
    for info in step_infos[:-1]:
        buffer = buffer.add_step_data(_step_data(info))
    with pytest.raises(ValueError, match="'pair.*StepDataCallback"):
        buffer.add_step_data(_step_data(step_infos[-1]))


def test_collect_after_rejected_info():
    """Collection goes on normally after the reset that follows a rejected info."""
    good = [{"x": 0.0}, {"x": 1.0}, {"x": 2.0}]
    env = ScriptedInfoEnv([{"x": 0.0}, {"x": "a", "y": "b"}], good)
    with DataCollector(env, record_infos=True) as collector:
        with pytest.raises(ValueError, match="'y'"):
            _collect_episode(collector, 1)
        _collect_episode(collector, 2)
        dataset = collector.create_dataset("after-rejected-info/test-v0")

    assert dataset.total_episodes == 1
    np.testing.assert_equal(dataset[0].infos, {"x": np.array([0.0, 1.0, 2.0])})


def test_rejected_info_does_not_change_buffer():
    """A valid new key is not added if another key of the same info is rejected."""
    buffer = EpisodeBuffer(observations=np.zeros(1), infos={"x": 0.0})
    buffer = buffer.add_step_data(_step_data({"x": 1.0}))
    with pytest.raises(ValueError, match="'bad'"):
        buffer.add_step_data(_step_data({"x": 2.0, "ok": 1.0, "bad": "s"}))
    np.testing.assert_equal(buffer.infos, {"x": [0.0, 1.0]})
    assert buffer.observations is not None
    assert len(buffer.observations) == 2


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "contacts",
    [
        [{}, {}, {}],
        [{"force": None}, {"force": None}, {"force": None}],
        [{}, None, {"left": {}}],
        [({},), ({},), ({},)],
    ],
)
def test_nested_infos_without_values(data_format, contacts):
    """A nested dictionary can stay empty for a whole episode."""
    empty = [{"x": 1.0, "contact": contact} for contact in contacts]
    only_empty = [{"contact": contact} for contact in contacts]
    full = [{"x": 1.0, "contact": {"force": 2.0}}] * 3
    env = ScriptedInfoEnv(empty, only_empty, full)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        for _ in range(3):
            _collect_episode(collector, 2)
        dataset = collector.create_dataset("empty-nested-infos/test-v0")

    np.testing.assert_array_equal(dataset[0].infos["x"], np.ones(3))
    assert "x" not in dataset[1].infos
    np.testing.assert_equal(
        dataset[2].infos, {"x": np.ones(3), "contact": {"force": np.full(3, 2.0)}}
    )


@pytest.mark.parametrize("infos_before", [0, 1])
@pytest.mark.parametrize(
    "before, after, key",
    [
        ((1.0, 2.0), 3.0, "x"),
        ((1.0, 2.0), (1.0,), "x"),
        (({"a": 1.0},), ({"b": 1.0},), "x/0"),
        ({"a": 1.0}, 3.0, "x"),
        (3.0, {"a": 1.0}, "x"),
        (3.0, (1.0, 2.0), "x"),
        (3.0, [1.0, 2.0], "x"),
        ({"a": 1.0}, np.ones(2), "x"),
        (3.0, "a", "x"),
        (np.ones(2), np.array(["a", "b"]), "x"),
        ((1.0, "a"), (1.0, 2.0), "x/1"),
    ],
)
def test_info_structure_change_is_rejected(infos_before, before, after, key):
    """The error names the key, and the info of the reset is not changed."""
    info = {"x": before}
    buffer = EpisodeBuffer(observations=np.zeros(1), infos=info)
    for _ in range(infos_before):
        buffer = buffer.add_step_data(_step_data({"x": before}))
    reset_info = copy.deepcopy(info)
    with pytest.raises(ValueError, match=f"'{key}(/0)?' has a value of type"):
        buffer.add_step_data(_step_data({"x": after, "late": 1.0}))
    np.testing.assert_equal(info, reset_info)


@pytest.mark.parametrize("data_format", ["arrow", "parquet"])
@pytest.mark.parametrize("values", [["a", "b"], [b"a", b"b"]])
def test_none_at_reset_is_stored_for_strings(data_format, values):
    infos = [{"error": value, "c": {"error": value}} for value in [None, *values]]
    with DataCollector(
        ScriptedInfoEnv(infos), record_infos=True, data_format=data_format
    ) as collector:
        _collect_episode(collector, 2)
        dataset = collector.create_dataset("none-string/test-v0")

    stored = dataset[0].infos
    assert stored["error"].tolist() == [None, *values]
    assert stored["c"]["error"].tolist() == [None, *values]


def test_none_at_reset_is_rejected_for_strings_in_hdf5():
    """HDF5 can't store None, so the step fails instead of the end of the episode."""
    env = ScriptedInfoEnv([{"c": {"error": None}}, {"c": {"error": "a"}}])
    with DataCollector(env, record_infos=True, data_format="hdf5") as collector:
        with pytest.raises(ValueError, match="'c/error' is missing or None"):
            _collect_episode(collector, 1)


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_strings_at_every_step_next_to_padded_info(data_format):
    infos = [{"task": "a"}, {"task": "b"}, {"task": "c", "late": 1.0}]
    with DataCollector(
        ScriptedInfoEnv(infos), record_infos=True, data_format=data_format
    ) as collector:
        _collect_episode(collector, 2)
        dataset = collector.create_dataset("string-infos/test-v0")

    stored = dataset[0].infos
    tasks = [t.decode() if isinstance(t, bytes) else t for t in stored["task"]]
    assert tasks == ["a", "b", "c"]
    np.testing.assert_array_equal(stored["late"], [NAN, NAN, 1.0])


def test_shape_change_after_reset_is_rejected():
    buffer = EpisodeBuffer(observations=np.zeros(1), infos={"x": np.ones(2)})
    with pytest.raises(ValueError, match=r"'x' has shape \(3,\)"):
        buffer.add_step_data(_step_data({"x": np.ones(3)}))


@pytest.mark.parametrize(
    "value, expected", [({"a": 1.0}, {"a": [NAN, 1.0]}), (True, [NAN, True])]
)
def test_none_at_reset_is_padded_for_dicts_and_booleans(value, expected):
    buffer = EpisodeBuffer(observations=np.zeros(1), infos={"x": None})
    buffer = buffer.add_step_data(_step_data({"x": value}))
    np.testing.assert_equal(buffer.infos, {"x": expected})


def test_missing_string_after_none_at_reset_names_the_type():
    """The error is about the string, not about the list that buffers it."""
    buffer = EpisodeBuffer(observations=np.zeros(1), infos={"x": None})
    buffer = buffer.add_step_data(_step_data({"x": "a"}))
    with pytest.raises(ValueError, match="'x'.*type str"):
        buffer.add_step_data(_step_data({}))


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "values", [[False, 0.5, 1.0], [0, True, 2], [np.bool_(True), np.float32(0.5), 2]]
)
def test_booleans_mixed_with_numbers(data_format, values):
    env = ScriptedInfoEnv([{"x": value} for value in values])
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        collector.reset()
        with pytest.warns(UserWarning, match="'x' change between booleans"):
            collector.step(0)
        collector.step(0)
        dataset = collector.create_dataset("mixed-booleans/test-v0")
    np.testing.assert_array_equal(dataset[0].infos["x"], np.array(values, float))


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("values", [[1.0, None, 3.0], [True, False, True], "abc"])
def test_scalar_infos_can_be_copied_between_datasets(data_format, values):
    """Infos read back from a storage can be written again."""
    infos = [{"x": value, "nested": {"x": value}} for value in values]
    env = ScriptedInfoEnv(infos, infos)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 2)
        dataset = collector.create_dataset("copied-infos/test-v0")
        _collect_episode(collector, 2)
        collector.add_to_dataset(dataset)
    combined = combine_datasets([dataset, dataset], "copied-infos/combined-v0")

    for copied, num_episodes in ((dataset, 2), (combined, 4)):
        copied = MinariDataset(copied.storage.data_path)
        assert copied.total_episodes == num_episodes
        for episode in copied.iterate_episodes():
            np.testing.assert_equal(episode.infos, dataset[0].infos)
            assert episode.infos["x"].shape == (3,)


@pytest.mark.parametrize("shape", [b"", b"1"])
def test_decode_scalar_infos_with_shape_metadata(shape):
    """Files written by older versions have an empty shape for copied scalars."""
    pa = pytest.importorskip("pyarrow")
    from minari.dataset._storages.arrow_storage import _decode_info

    array = pa.array([[1.0], [2.0]], type=pa.list_(pa.float64(), 1))
    field = pa.field("x", array.type, metadata={"shape": shape})
    infos = _decode_info(pa.StructArray.from_arrays([array], fields=[field]))
    assert infos["x"].shape == ((2,) if shape == b"" else (2, 1))


class DictActionEnv(ScriptedInfoEnv):
    action_space = gym.spaces.Dict(a=gym.spaces.Discrete(2), b=gym.spaces.Discrete(2))


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_rejected_action_keeps_collected_data(data_format):
    """The observation of a step with a bad action must not stay in the buffer."""
    action = {"a": 0, "b": 1}
    env = DictActionEnv([{"x": float(i)} for i in range(5)])
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        collector.reset()
        collector.step(action)
        collector.step(action)
        with pytest.warns(UserWarning, match="Action"), pytest.raises(ValueError):
            collector.step({"a": 0})
        with pytest.raises(gym.error.ResetNeeded):
            collector.step(action)
        collector.reset()
        dataset = collector.create_dataset("rejected-action/test-v0")

    episode = dataset[0]
    assert len(episode.observations) == 3
    assert len(episode.rewards) == len(episode.actions["a"]) == 2
    assert episode.truncations.tolist() == [False, True]
    np.testing.assert_equal(episode.infos, {"x": np.array([0.0, 1.0, 2.0])})


def test_rejected_observation_does_not_change_buffer():
    """No key is appended if another key of the observation is missing."""
    observation = {"a": np.zeros(1), "b": np.zeros(1)}
    buffer = EpisodeBuffer(observations=observation, infos={})
    buffer = buffer.add_step_data({**_step_data({}), "observation": observation})
    with pytest.raises(ValueError):
        buffer.add_step_data({**_step_data({}), "observation": {"a": np.zeros(1)}})
    assert isinstance(buffer.observations, dict)
    assert [len(values) for values in buffer.observations.values()] == [2, 2]
    assert isinstance(buffer.actions, list)
    assert len(buffer.actions) == len(buffer) == 1


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("ends_episode", [True, False])
@pytest.mark.parametrize("fail_in", ["infos", "options"])
def test_collect_after_failed_write(data_format, ends_episode, fail_in):
    """An episode that can't be written does not block the other episodes."""
    good = [{"x": 0.0}, {"x": 1.0}]
    # Neither object can be stored, but the buffer accepts both.
    bad = [{"x": object()}] * 3 if fail_in == "infos" else [{"x": 0.0}] * 3
    options = {"bad": object()} if fail_in == "options" else None
    env = ScriptedInfoEnv(good, bad, good)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 1)
        collector.reset(options=options)
        collector.step(0)
        with pytest.raises(Exception) as error:
            collector.step(0) if ends_episode else collector.reset()
        assert any("discarded" in note for note in error.value.__notes__)
        with pytest.raises(gym.error.ResetNeeded):
            collector.step(0)
        _collect_episode(collector, 1)
        dataset = collector.create_dataset("failed-write/test-v0")

    dataset = MinariDataset(dataset.storage.data_path)
    assert dataset.total_episodes == 2
    assert dataset.total_steps == 2
    for episode in dataset.iterate_episodes():
        np.testing.assert_equal(episode.infos, {"x": np.array([0.0, 1.0])})


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_failed_callback_requires_reset(data_format):
    """A step that the callback can't process leaves a gap, as a rejected one."""

    class FailingCallback(StepDataCallback):
        def __call__(self, env, obs, info, *args, **kwargs):
            if info["x"] == 2.0:
                raise RuntimeError("callback failed")
            return super().__call__(env, obs, info, *args, **kwargs)

    env = ScriptedInfoEnv([{"x": float(i)} for i in range(5)])
    with DataCollector(
        env,
        step_data_callback=FailingCallback,
        record_infos=True,
        data_format=data_format,
    ) as collector:
        _collect_episode(collector, 1)
        with pytest.raises(RuntimeError, match="callback failed"):
            collector.step(0)
        with pytest.raises(gym.error.ResetNeeded):
            collector.step(0)
        dataset = collector.create_dataset("failed-callback/test-v0")

    assert dataset[0].truncations.tolist() == [True]
    np.testing.assert_equal(dataset[0].infos, {"x": np.array([0.0, 1.0])})


@pytest.mark.parametrize("dict_type", [dict, OrderedDict])
def test_env_can_reuse_its_info_dict(dict_type):
    """Changing the info dictionary in place does not change the reset info."""

    class ReusedInfoEnv(ScriptedInfoEnv):
        def reset(self, **kwargs):
            obs, _ = super().reset(**kwargs)
            self.info = dict_type(x=0.0, nested=dict_type(x=0.0), pair=(dict(x=0.0),))
            return obs, self.info

        def step(self, action):
            self.info["x"] += 1
            self.info["nested"]["x"] += 1
            self.info["pair"][0]["x"] += 1
            self.info["late"] = self.info["x"]
            return *super().step(action)[:4], self.info

    env = ReusedInfoEnv([{}] * 3)
    with DataCollector(env, record_infos=True, data_format="hdf5") as collector:
        _collect_episode(collector, 2)
        dataset = collector.create_dataset("reused-info/test-v0")

    values = np.array([0.0, 1.0, 2.0])
    infos = dataset[0].infos
    np.testing.assert_array_equal(infos["x"], values)
    np.testing.assert_array_equal(infos["nested"]["x"], values)
    np.testing.assert_array_equal(infos["pair"]["_index_0"]["x"], values)
    np.testing.assert_array_equal(infos["late"], [NAN, 1.0, 2.0])


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_info_dict_reused_after_last_step(data_format):
    """Stepping past the end of an episode starts from a copy of the last info."""

    class ReusedInfoEnv(ScriptedInfoEnv):
        info = {"x": 0.0}

        def reset(self, **kwargs):
            return super().reset(**kwargs)[0], self.info

        def step(self, action):
            self.info["x"] += 1
            obs, reward, *_ = super().step(action)
            return obs, reward, self.info["x"] == 2, False, self.info

    env = ReusedInfoEnv([{}] * 5)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 4)
        dataset = collector.create_dataset("reused-last-info/test-v0")

    np.testing.assert_array_equal(dataset[0].infos["x"], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(dataset[1].infos["x"], [2.0, 3.0, 4.0])


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("options", [None, {"minari_autoseed": False}])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_failed_totals_update(data_format, options, error_type, monkeypatch):
    """A failure after the episode data is written does not affect other episodes."""
    episodes = [[{"x": float(i)}] * (i + 2) for i in range(3)]
    env = ScriptedInfoEnv(*episodes)

    def fail(*args, **kwargs):
        raise error_type("interrupted")

    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        for i in range(3):
            collector.reset(options=options)
            for _ in range(i):
                collector.step(0)
            if i == 1:
                with monkeypatch.context() as patch:
                    patch.setattr(MinariStorage, "update_metadata", fail)
                    with pytest.raises(error_type) as error:
                        collector.step(0)
                discarded = any(
                    "discarded" in note
                    for note in getattr(error.value, "__notes__", [])
                )
                assert discarded == (error_type is OSError)
            else:
                collector.step(0)
        dataset = collector.create_dataset("failed-totals/test-v0")

    # An episode that can't be written is discarded, an interrupted one is kept.
    expected = [0, 2] if error_type is OSError else [0, 1, 2]
    dataset = MinariDataset(dataset.storage.data_path)
    assert dataset.total_episodes == len(expected)
    assert dataset.total_steps == sum(i + 1 for i in expected)
    for episode, i in zip(dataset.iterate_episodes(), expected, strict=True):
        assert len(episode.rewards) == i + 1
        np.testing.assert_array_equal(episode.infos["x"], np.full(i + 2, float(i)))


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("error_type", [KeyboardInterrupt, OSError])
def test_error_after_totals_are_saved(data_format, error_type, monkeypatch):
    """An episode counted before an error is not written a second time."""
    env = ScriptedInfoEnv(*([[{"x": 1.0}] * 3] * 2))
    update_metadata = MinariStorage.update_metadata

    def save_then_fail(self, metadata):
        update_metadata(self, metadata)
        if "total_steps" in metadata:
            raise error_type("interrupted")

    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        collector.reset()
        collector.step(0)
        with monkeypatch.context() as patch:
            patch.setattr(MinariStorage, "update_metadata", save_then_fail)
            with pytest.raises(error_type) as error:
                collector.step(0)
        notes = getattr(error.value, "__notes__", [])
        assert not any("discarded" in note for note in notes)
        _collect_episode(collector, 2)
        dataset = collector.create_dataset("interrupt-after-save/test-v0")

    dataset = MinariDataset(dataset.storage.data_path)
    assert (dataset.total_episodes, dataset.total_steps) == (2, 4)
    assert [len(episode.rewards) for episode in dataset.iterate_episodes()] == [2, 2]


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_failed_create_dataset_keeps_open_episode(data_format):
    """A create_dataset call with a dataset ID that is taken does not end the episode."""
    env = ScriptedInfoEnv([{"x": 1.0}] * 3, [{"x": 2.0}] * 4)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 2)
        collector.create_dataset("taken-id/test-v0")

        collector.reset()
        collector.step(0)
        with pytest.raises(ValueError, match="already exists"):
            collector.create_dataset("taken-id/test-v0")
        collector.step(0)
        collector.step(0)
        dataset = collector.create_dataset("free-id/test-v0")

    dataset = MinariDataset(dataset.storage.data_path)
    assert (dataset.total_episodes, dataset.total_steps) == (1, 3)
    np.testing.assert_array_equal(dataset[0].infos["x"], np.full(4, 2.0))


@pytest.mark.parametrize(
    "value, conversion",
    [(True, "boolean values of 'flag'"), (np.int64(3), "integer values of 'flag'")],
)
def test_padding_integers_warns(value, conversion):
    """Storing integers or booleans as float64 to pad them is not silent."""
    buffer = EpisodeBuffer(
        observations=np.zeros(1, dtype=np.float32), infos={"flag": value}
    )
    with pytest.warns(UserWarning, match=f"{conversion} are stored as float64"):
        buffer.add_step_data(_step_data({}))


@pytest.mark.parametrize("value", [1.5, np.float32(1.5), np.zeros(2)])
def test_padding_floats_warns(value):
    """Floating-point values that are filled with NaN are named in a warning."""
    buffer = _info_buffer({})
    with pytest.warns(UserWarning, match="info keys 'a/b' are missing") as record:
        buffer.add_step_data(_step_data({"a": {"b": value}}))
    assert "float64" not in str(record[0].message)


def test_padding_warning_points_to_the_caller():
    """The warning names the code that calls `step`, not Minari."""
    env = ScriptedInfoEnv([{}, {"x": 1.0}])
    with DataCollector(env, record_infos=True) as collector:
        collector.reset()
        with pytest.warns(UserWarning, match="'x' are missing") as record:
            collector.step(0)
    assert record[0].filename == __file__


def test_no_warning_for_infos_at_every_step(recwarn):
    buffer = _info_buffer({"a": 1})
    buffer = buffer.add_step_data(_step_data({"a": 2}))
    buffer.add_step_data(_step_data({"a": 3}))
    assert not [w for w in recwarn if "info keys" in str(w.message)]


def test_padded_booleans_are_not_mixed_with_numbers(recwarn):
    """The NaN that fills a missing boolean does not count as another number."""
    buffer = _info_buffer({})
    buffer = buffer.add_step_data(_step_data({"done": True}))
    buffer = buffer.add_step_data(_step_data({}))
    buffer = buffer.add_step_data(_step_data({"done": False}))
    assert not [w for w in recwarn if "change between booleans" in str(w.message)]
    assert buffer.infos is not None
    np.testing.assert_array_equal(buffer.infos["done"], [NAN, 1.0, NAN, 0.0])


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("key", ["action", "reward", "terminated", "truncated"])
def test_callback_without_required_key(data_format, key):
    """Nothing is appended if the step data misses a key."""

    class IncompleteCallback(StepDataCallback):
        def __call__(self, env, obs, info, *args, **kwargs):
            step_data = super().__call__(env, obs, info, *args, **kwargs)
            if info["x"] == 2.0:
                del step_data[key]
            return step_data

    env = ScriptedInfoEnv([{"x": float(i)} for i in range(5)])
    with DataCollector(
        env,
        step_data_callback=IncompleteCallback,
        record_infos=True,
        data_format=data_format,
    ) as collector:
        _collect_episode(collector, 1)
        with pytest.raises(KeyError, match=key):
            collector.step(0)
        dataset = collector.create_dataset("incomplete-step/test-v0")

    assert len(dataset[0].observations) == 2
    assert len(dataset[0].actions) == len(dataset[0].rewards) == 1
    np.testing.assert_equal(dataset[0].infos, {"x": np.array([0.0, 1.0])})


@pytest.mark.parametrize("key", ["reward", "terminated", "truncated"])
def test_incomplete_step_data_does_not_change_buffer(key):
    buffer = EpisodeBuffer(observations=np.zeros(1), infos={"x": 0.0})
    buffer = buffer.add_step_data(_step_data({"x": 1.0}))
    step_data = _step_data({"x": 2.0})
    del step_data[key]
    with pytest.raises(KeyError, match=key):
        buffer.add_step_data(step_data)
    assert buffer.observations is not None and buffer.actions is not None
    assert len(buffer.observations) == 2
    assert len(buffer.actions) == len(buffer) == 1
    assert buffer.infos == {"x": [0.0, 1.0]}


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_create_dataset_again_after_failed_write(data_format):
    """The dataset ID is still free if the open episode can't be written."""
    env = ScriptedInfoEnv([{"x": 0.0}, {"x": 1.0}], [{"x": object()}] * 3)
    with DataCollector(env, record_infos=True, data_format=data_format) as collector:
        _collect_episode(collector, 1)
        _collect_episode(collector, 1)
        with pytest.raises(Exception) as error:
            collector.create_dataset("create-again/test-v0")
        assert any("discarded" in note for note in error.value.__notes__)
        dataset = collector.create_dataset("create-again/test-v0")

    assert dataset.total_episodes == 1
    np.testing.assert_equal(dataset[0].infos, {"x": np.array([0.0, 1.0])})


@pytest.mark.parametrize("infos_before", [0, 1])
@pytest.mark.parametrize(
    "before, after, key",
    [
        ((1.0, None), (1.0, None), "x/1"),
        ((1.0, 2.0), (1.0, None), "x/1"),
        (({"a": None},), ({"a": None},), "x/0/a"),
        (((None,),), ((None,),), "x/0/0"),
    ],
)
def test_none_inside_tuple_is_rejected(infos_before, before, after, key):
    buffer = EpisodeBuffer(observations=np.zeros(1), infos={"x": before})
    if infos_before and before != after:
        buffer = buffer.add_step_data(_step_data({"x": before}))
    with pytest.raises(ValueError, match=f"'{key}' is None.*StepDataCallback"):
        buffer.add_step_data(_step_data({"x": after}))


def test_none_inside_tuple_at_reset_is_rejected():
    buffer = EpisodeBuffer(observations=np.zeros(1), infos={"x": (None, 1.0)})
    with pytest.raises(ValueError, match="'x/0' is None.*reset info"):
        buffer.add_step_data(_step_data({"x": (5.0, 1.0)}))
