import json
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import data_equivalence

import minari
from minari import DataCollector, MinariDataset
from minari.data_collector import EpisodeBuffer
from minari.dataset._storages import get_storage_keys
from minari.namespace import list_local_namespaces
from minari.utils import combine_datasets
from tests.common import create_dummy_dataset_with_collecter_env_helper


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "encodings", [(False, False), (False, True), (True, False), (True, True)]
)
def test_combine_image_encoding(data_format, encodings):
    """Combining raw image datasets must not introduce lossy compression."""
    image_space = gym.spaces.Box(0, 255, shape=(32, 32, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    # The second input uses a different storage backend, so every case also
    # combines across backends.
    formats = get_storage_keys()
    other_format = formats[(formats.index(data_format) + 1) % len(formats)]
    datasets = []
    for index, (jpeg_encoding, source_format) in enumerate(
        zip(encodings, (data_format, other_format), strict=False)
    ):
        buffer = EpisodeBuffer(
            observations=list(rng.integers(256, size=(2, 32, 32, 3), dtype=np.uint8)),
            actions=[index],
            rewards=[float(index)],
            terminations=[True],
            truncations=[False],
        )
        datasets.append(
            minari.create_dataset_from_buffers(
                f"images-{index}-v0",
                [buffer],
                observation_space=image_space,
                action_space=gym.spaces.Discrete(2),
                data_format=source_format,
                jpeg_encoding=jpeg_encoding,
                algorithm_name="synthetic",
            )
        )

    combine_datasets(datasets, "combined-images-v0")
    combined = minari.load_dataset("combined-images-v0")
    assert data_format == combined.storage.FORMAT
    assert combined.storage.jpeg_encoding is all(encodings)

    for source_dataset, copied in zip(datasets, combined, strict=True):
        source = source_dataset[0].observations
        if all(encodings):
            # The images are decoded and JPEG-encoded again, which adds loss.
            # Only check that they stay close to the source images.
            error = np.abs(copied.observations.astype(int) - source.astype(int))
            assert error.mean() < 20
        else:
            np.testing.assert_array_equal(copied.observations, source)


def _check_env_recovery(gymnasium_environment: gym.Env, dataset: MinariDataset):
    """Test that the recovered environment from MinariDataset is the same as the one used to generate the dataset.

    Args:
        gymnasium_environment (gym.Env): original Gymnasium environment
        dataset (MinariDataset): Minari dataset created with gymnasium_environment
    """
    recovered_env = dataset.recover_environment()

    # Check that environment spec is the same
    assert recovered_env.spec == gymnasium_environment.spec

    # Check that action/observation spaces are the same
    assert data_equivalence(
        recovered_env.observation_space, gymnasium_environment.observation_space
    )
    assert data_equivalence(
        dataset.spec.observation_space, gymnasium_environment.observation_space
    )
    assert data_equivalence(
        recovered_env.action_space, gymnasium_environment.action_space
    )
    assert data_equivalence(
        dataset.spec.action_space, gymnasium_environment.action_space
    )


def _check_load_and_delete_dataset(dataset_id: str):
    """Test loading and deletion of local Minari datasets.

    Args:
        dataset_id (str): name of Minari dataset to test
    """
    # check dataset name is present in local database
    local_datasets = minari.list_local_datasets()
    assert dataset_id in local_datasets

    # load dataset
    loaded_dataset = minari.load_dataset(dataset_id)
    assert isinstance(loaded_dataset, MinariDataset)
    assert dataset_id == loaded_dataset.spec.dataset_id

    # delete dataset and check that it's no longer present in local database
    minari.delete_dataset(dataset_id)
    local_datasets = minari.list_local_datasets()
    assert dataset_id not in local_datasets


def test_combine_datasets():
    num_datasets, num_episodes = 5, 10
    test_datasets_ids = [f"cartpole/test-{i}-v0" for i in range(num_datasets)]

    # generating multiple test datasets
    test_max_episode_steps = [5, 3, 7, 10, None]
    data_formats = ["hdf5", "arrow", None, "arrow", None]

    test_datasets = []
    for dataset_id, max_episode_steps, data_format in zip(
        test_datasets_ids, test_max_episode_steps, data_formats, strict=False
    ):
        env = gym.make("CartPole-v1", max_episode_steps=max_episode_steps)
        assert env.spec is not None
        env.spec.max_episode_steps = (
            max_episode_steps  # with None max_episode_steps=default
        )
        env = DataCollector(env, data_format=data_format)
        dataset = create_dummy_dataset_with_collecter_env_helper(
            dataset_id, env, num_episodes
        )
        test_datasets.append(dataset)

    combined_dataset = combine_datasets(
        test_datasets, new_dataset_id="cartpole/combined-test-v0"
    )

    assert test_datasets[1][0].id == 0
    assert isinstance(combined_dataset, MinariDataset)
    assert list(combined_dataset.spec.combined_datasets) == test_datasets_ids, list(
        combined_dataset.spec.combined_datasets
    )
    assert combined_dataset.spec.total_episodes == num_datasets * num_episodes
    assert isinstance(combined_dataset.spec.total_steps, int)
    assert combined_dataset.spec.total_steps == sum(
        d.spec.total_steps for d in test_datasets
    )
    assert combined_dataset.spec.env_spec is not None
    assert combined_dataset.spec.env_spec.max_episode_steps is None

    _check_load_and_delete_dataset("cartpole/combined-test-v0")

    # Check that we get max(max_episode_steps) when there is no max_episode_steps=None
    test_datasets.pop()
    test_max_episode_steps.pop()
    combined_dataset = combine_datasets(
        test_datasets, new_dataset_id="cartpole/combined-test-v0"
    )
    assert combined_dataset.spec.env_spec is not None
    assert combined_dataset.spec.env_spec.max_episode_steps == max(
        test_max_episode_steps
    )
    _check_env_recovery(
        gym.make("CartPole-v1", max_episode_steps=max(test_max_episode_steps)),
        combined_dataset,
    )
    _check_load_and_delete_dataset("cartpole/combined-test-v0")


def _create_space_test_dataset(
    dataset_id: str,
    observation_space: gym.spaces.Box,
    action_space: gym.spaces.Box,
    env: str | None,
    data_format: str,
) -> MinariDataset:
    observation = observation_space.low + np.float32(0.5)
    action = action_space.low + np.float32(0.5)
    return minari.create_dataset_from_buffers(
        dataset_id,
        buffer=[
            EpisodeBuffer(
                observations=[observation.copy(), observation.copy()],
                actions=[action.copy()],
                rewards=[1.0],
                terminations=[True],
                truncations=[False],
                infos={},
            )
        ],
        env=env,
        observation_space=observation_space,
        action_space=action_space,
        ref_min_score=0.0,
        ref_max_score=1.0,
        data_format=data_format,
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_combine_creates_output_namespace(data_format):
    space = gym.spaces.Box(0.0, 1.0, (1,))
    sources = [
        _create_space_test_dataset(f"input-{i}-v0", space, space, None, data_format)
        for i in range(2)
    ]
    output_id = "benchmarks/cartpole/combined-v0"

    combine_datasets(sources, output_id)

    assert list_local_namespaces() == ["benchmarks", "benchmarks/cartpole"]
    assert output_id in minari.list_local_datasets()
    combined = minari.load_dataset(output_id)
    assert combined.total_episodes == 2
    assert combined.combined_datasets == [source.id for source in sources]


@pytest.mark.parametrize(
    "output_id", ["no-version", "new/no-version", "new/bad name-v0"]
)
def test_combine_rejects_malformed_output_id(output_id):
    space = gym.spaces.Box(0.0, 1.0, (1,))
    sources = [
        _create_space_test_dataset(f"input-{i}-v0", space, space, None, "hdf5")
        for i in range(2)
    ]

    with pytest.raises((TypeError, ValueError)):
        combine_datasets(sources, output_id)

    assert list_local_namespaces() == []
    assert list(minari.list_local_datasets()) == [source.id for source in sources]


@pytest.mark.parametrize("data_format", ["hdf5", "arrow"])
@pytest.mark.parametrize("env", [None, "CartPole-v1"])
@pytest.mark.parametrize("mismatched_space", ["observation", "action"])
@pytest.mark.parametrize("num_datasets", [2, 3])
def test_combine_rejects_incompatible_spaces(
    data_format, env, mismatched_space, num_datasets, tmp_dataset_dir
):
    """Reject valid datasets whose data would exceed the combined space bounds."""
    datasets = []
    for index in range(num_datasets):
        low = 10 if index == num_datasets - 1 else 0
        observation_low = low if mismatched_space == "observation" else 0
        action_low = low if mismatched_space == "action" else 0
        dataset = _create_space_test_dataset(
            f"input-{index}-v0",
            gym.spaces.Box(observation_low, observation_low + 1, (1,)),
            gym.spaces.Box(action_low, action_low + 1, (1,)),
            env,
            data_format,
        )
        assert dataset.observation_space.contains(dataset[0].observations[0])
        assert dataset.action_space.contains(dataset[0].actions[0])
        datasets.append(dataset)

    with pytest.raises(ValueError, match=f"same {mismatched_space} space"):
        combine_datasets(datasets, new_dataset_id="combined-v0")

    assert not Path(tmp_dataset_dir, "combined-v0").exists()


@pytest.mark.parametrize("data_format", ["hdf5", "arrow"])
@pytest.mark.parametrize("env", [None, "CartPole-v1"])
def test_combine_accepts_matching_spaces(data_format, env):
    """Matching separately constructed spaces remain compatible with optional envs."""
    datasets = [
        _create_space_test_dataset(
            f"input-{index}-v0",
            gym.spaces.Box(0, 1, (1,)),
            gym.spaces.Box(0, 1, (1,)),
            env,
            data_format,
        )
        for index in range(2)
    ]

    combined = combine_datasets(datasets, new_dataset_id="combined-v0")

    assert combined.total_episodes == 2
    assert combined.total_steps == 2
    assert combined.env_spec == datasets[0].env_spec
    for original, episode in zip(datasets, combined, strict=False):
        assert data_equivalence(original[0].observations, episode.observations)
        assert data_equivalence(original[0].actions, episode.actions)
        assert combined.observation_space.contains(episode.observations[0])
        assert combined.action_space.contains(episode.actions[0])


@pytest.mark.parametrize("data_format", ["hdf5", "arrow"])
def test_combine_accepts_matching_nested_spaces(data_format, register_dummy_envs):
    """Preserve nested Dict/Tuple payloads with independently created equal spaces."""
    datasets = []
    for index in range(2):
        env = DataCollector(gym.make("DummyComboEnv-v0"), data_format=data_format)
        datasets.append(
            create_dummy_dataset_with_collecter_env_helper(
                f"nested-{index}-v0", env, num_episodes=1
            )
        )

    combined = combine_datasets(datasets, new_dataset_id="combined-v0")

    assert combined.total_episodes == 2
    for original, episode in zip(datasets, combined, strict=False):
        assert data_equivalence(original[0].observations, episode.observations)
        assert data_equivalence(original[0].actions, episode.actions)


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("selection", ["filtered", "split", "reordered", "empty"])
def test_combine_dataset_views(data_format, selection):
    """Combining views must preserve selected episodes and their order."""
    env = DataCollector(
        gym.make("CartPole-v1", max_episode_steps=5), data_format=data_format
    )
    env.action_space.seed(123)
    source = create_dummy_dataset_with_collecter_env_helper(
        "cartpole/source-v0", env, num_episodes=6
    )
    env.close()

    if selection == "filtered":
        datasets = [source.filter_episodes(lambda episode: episode.id % 2 == 0)]
    elif selection == "split":
        datasets = minari.split_dataset(source, sizes=[2, 3], seed=42)
    elif selection == "reordered":
        datasets = [MinariDataset(source.storage, np.array([4, 1, 3]))]
    else:
        datasets = [source.filter_episodes(lambda episode: False)]

    expected_episodes = [
        episode for dataset in datasets for episode in dataset.iterate_episodes()
    ]
    combined = combine_datasets(datasets, "cartpole/combined-view-v0")

    # Reload to check that the selected data and totals were persisted.
    for result in [combined, minari.load_dataset(combined.spec.dataset_id)]:
        assert result.total_episodes == len(expected_episodes)
        assert result.total_steps == sum(len(episode) for episode in expected_episodes)
        episodes = list(result.iterate_episodes())
        assert len(episodes) == len(expected_episodes)
        for index, (actual, expected) in enumerate(
            zip(episodes, expected_episodes, strict=False)
        ):
            assert actual.id == index
            for field in (
                "observations",
                "actions",
                "rewards",
                "terminations",
                "truncations",
                "infos",
            ):
                assert data_equivalence(
                    getattr(actual, field), getattr(expected, field)
                )

    assert source.total_episodes == 6
    assert source.storage.total_episodes == 6


def _create_eval_test_dataset(
    dataset_id: str, eval_map: str, ref_max_score: float, data_format: str
) -> MinariDataset:
    env = DataCollector(
        gym.make("FrozenLake-v1", map_name="4x4"), data_format=data_format
    )
    env.reset(seed=0)
    env.step(0)
    return env.create_dataset(
        dataset_id,
        eval_env=gym.make("FrozenLake-v1", map_name=eval_map),
        ref_min_score=0.0,
        ref_max_score=ref_max_score,
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
def test_combine_keeps_eval_env_and_reference_scores(data_format):
    datasets = [
        _create_eval_test_dataset(f"lake-{i}-v0", "8x8", 2.0, data_format)
        for i in range(2)
    ]
    # gymnasium 0.29 stored a key that later versions dropped
    spec = datasets[1].storage.metadata["eval_env_spec"]
    old_spec = spec.replace("{", '{"autoreset": false, ', 1)
    datasets[1].storage.update_metadata({"eval_env_spec": old_spec})
    datasets[1] = minari.load_dataset("lake-1-v0")

    combine_datasets(datasets, "lake-combined-v0")

    combined = minari.load_dataset("lake-combined-v0")
    eval_env = combined.recover_environment(eval_env=True)
    assert eval_env.observation_space == gym.spaces.Discrete(64)
    assert minari.get_normalized_score(combined, np.array(1.0)) == 0.5


@pytest.mark.parametrize(
    "eval_map,ref_max_score,kept",
    [
        ("4x4", 1.0, set()),
        ("8x8", 2.0, {"eval_env_spec", "ref_min_score"}),
    ],
)
def test_combine_warns_on_different_evaluation_metadata(eval_map, ref_max_score, kept):
    datasets = [
        _create_eval_test_dataset("lake-0-v0", "8x8", 1.0, "hdf5"),
        _create_eval_test_dataset("lake-1-v0", eval_map, ref_max_score, "hdf5"),
    ]

    with pytest.warns(UserWarning, match="does not store"):
        combined = combine_datasets(datasets, "lake-combined-v0")

    keys = {"eval_env_spec", "ref_min_score", "ref_max_score"}
    assert keys & combined.storage.metadata.keys() == kept


def _create_cartpole_dataset(
    dataset_id: str, max_episode_steps: int, eval_steps: int | None, with_scores=True
) -> MinariDataset:
    env = DataCollector(gym.make("CartPole-v1", max_episode_steps=max_episode_steps))
    env.reset(seed=0)
    env.step(0)
    eval_env = None
    if eval_steps is not None:
        eval_env = gym.make("CartPole-v1", max_episode_steps=eval_steps)
    scores = {"ref_min_score": 0.0, "ref_max_score": 2.0} if with_scores else {}
    return env.create_dataset(dataset_id, eval_env=eval_env, **scores)


@pytest.mark.parametrize(
    "steps",
    [
        [(5, None), (10, None)],
        [(5, 5), (10, None)],
        [(5, None), (10, 5), (10, None)],
    ],
)
def test_combine_drops_scores_of_different_eval_horizons(steps):
    datasets = [
        _create_cartpole_dataset(f"cartpole-{i}-v0", *step)
        for i, step in enumerate(steps)
    ]

    with pytest.warns(UserWarning, match="does not store"):
        combine_datasets(datasets, "cartpole-combined-v0")

    combined = minari.load_dataset("cartpole-combined-v0")
    keys = {"eval_env_spec", "ref_min_score", "ref_max_score"}
    assert not keys & combined.storage.metadata.keys()


@pytest.mark.parametrize(
    "steps",
    [
        [(5, None), (5, None)],
        [(5, None), (5, 5)],
        [(5, 5), (5, None)],
        [(5, None), (10, 5)],
        [(5, None), (10, 5), (5, 5)],
    ],
)
def test_combine_keeps_scores_of_equal_eval_horizons(steps):
    datasets = [
        _create_cartpole_dataset(f"cartpole-{i}-v0", *step)
        for i, step in enumerate(steps)
    ]

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*does not store")
        combine_datasets(datasets, "cartpole-combined-v0")

    combined = minari.load_dataset("cartpole-combined-v0")
    eval_env = combined.recover_environment(eval_env=True)
    assert eval_env.spec is not None
    assert eval_env.spec.max_episode_steps == 5
    assert minari.get_normalized_score(combined, np.array(1.0)) == 0.5


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_combine_reads_eval_env_updated_after_loading(order):
    datasets = [_create_cartpole_dataset(f"cartpole-{i}-v0", 5, 5) for i in range(2)]
    ten_steps = gym.make("CartPole-v1", max_episode_steps=10).spec
    assert ten_steps is not None
    datasets[1].storage.update_metadata({"eval_env_spec": ten_steps.to_json()})

    with pytest.warns(UserWarning, match="does not store"):
        combine_datasets([datasets[i] for i in order], "cartpole-combined-v0")

    combined = minari.load_dataset("cartpole-combined-v0")
    keys = {"eval_env_spec", "ref_min_score", "ref_max_score"}
    assert not keys & combined.storage.metadata.keys()


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_combine_accepts_eval_env_without_vector_entry_point(order):
    datasets = [_create_cartpole_dataset(f"cartpole-{i}-v0", 5, 5) for i in range(2)]
    old_spec = json.loads(datasets[1].storage.metadata["eval_env_spec"])
    assert old_spec["vector_entry_point"] is not None
    old_spec["vector_entry_point"] = None
    datasets[1].storage.update_metadata({"eval_env_spec": json.dumps(old_spec)})
    datasets[1] = minari.load_dataset("cartpole-1-v0")

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*does not store")
        combine_datasets([datasets[i] for i in order], "cartpole-combined-v0")

    combined = minari.load_dataset("cartpole-combined-v0")
    eval_env = combined.recover_environment(eval_env=True)
    assert eval_env.spec is not None
    assert eval_env.spec.max_episode_steps == 5
    assert minari.get_normalized_score(combined, np.array(1.0)) == 0.5


def test_combine_without_evaluation_metadata_does_not_warn():
    datasets = [
        _create_cartpole_dataset(f"cartpole-{steps}-v0", steps, None, with_scores=False)
        for steps in (5, 10)
    ]

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*does not store")
        combine_datasets(datasets, "cartpole-combined-v0")
