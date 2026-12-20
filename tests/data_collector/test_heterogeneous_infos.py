"""Infos whose keys change between steps are stored padded with NaN."""

import copy
from collections import OrderedDict, defaultdict

import gymnasium as gym
import numpy as np
import pytest

from minari import DataCollector, MinariDataset, StepData
from minari.data_collector import EpisodeBuffer
from minari.dataset._storages import get_storage_keys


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
def test_padded_uint64_keeps_its_value(data_format, reported_at_reset):
    """Large unsigned integers must not be stored as negative numbers."""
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
        ({"pair": [1.0, 2.0]}, [{"pair": [3.0, 4.0]}, {}]),
        ({"pair": []}, [{"pair": []}, {}]),
        ({"pair": [(1, 2)]}, [{"pair": [(3, 4)]}, {}]),
        ({}, [{}, {"pair": {"values": [1.0, 2.0]}}]),
    ],
)
def test_pad_infos_rejects_list_values(reset_info, step_infos):
    buffer = EpisodeBuffer(observations=np.zeros(1, dtype=np.float32), infos=reset_info)
    for info in step_infos[:-1]:
        buffer = buffer.add_step_data(_step_data(info))
    with pytest.raises(ValueError, match="'pair'.*StepDataCallback"):
        buffer.add_step_data(_step_data(step_infos[-1]))


@pytest.mark.parametrize("values", [[], [1, 2], [1, 2, 3, 4]])
def test_late_info_counts_timesteps_not_list_items(values):
    """A list that is always present must not set the padding length."""
    info = {"sensors": values}
    buffer = EpisodeBuffer(observations=np.zeros(1, dtype=np.float32), infos=info)
    for _ in range(2):
        buffer = buffer.add_step_data(_step_data(info))
    buffer = buffer.add_step_data(_step_data({**info, "success": True}))
    assert buffer.infos is not None
    np.testing.assert_equal(buffer.infos["success"], [NAN, NAN, NAN, True])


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
        ([1.0, 2.0], 3.0, "x"),
        ([], 3.0, "x"),
        ([1.0, 2.0], [1.0], "x"),
        ((1.0, 2.0), 3.0, "x"),
        ((1.0, 2.0), (1.0,), "x"),
        (({"a": 1.0},), ({"b": 1.0},), "x/0"),
        ({"a": 1.0}, 3.0, "x"),
        (3.0, {"a": 1.0}, "x"),
        (3.0, (1.0, 2.0), "x"),
        (3.0, [1.0, 2.0], "x"),
        ({"a": 1.0}, np.ones(2), "x"),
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
    assert info == reset_info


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
