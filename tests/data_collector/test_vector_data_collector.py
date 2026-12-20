import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.classic_control import CartPoleEnv
from gymnasium.vector import AutoresetMode

from minari import MinariDataset, StepDataCallback, VectorDataCollector
from minari.dataset._storages import get_storage_keys
from tests.common import (
    DummyEnv,
    check_data_integrity,
    check_load_and_delete_dataset,
    dummy_test_datasets,
)


NUM_ENVS = 3


def _make_vec(env_id, autoreset_mode=AutoresetMode.NEXT_STEP, **kwargs):
    return gym.make_vec(
        env_id,
        num_envs=NUM_ENVS,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": autoreset_mode},
        **kwargs,
    )


def _create_dataset(env, dataset_id):
    return env.create_dataset(
        dataset_id=dataset_id,
        algorithm_name="random_policy",
        author="Farama",
        author_email="farama@farama.org",
        code_permalink=str(__file__),
        description="Test vector data collector.",
    )


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize(
    "autoreset_mode", [AutoresetMode.NEXT_STEP, AutoresetMode.SAME_STEP]
)
def test_vector_data_collector_matches_single_env(autoreset_mode, data_format):
    """Replay every collected episode in a single environment and compare the data."""
    dataset_id = "cartpole/vector-test-v0"
    seed = 42
    num_steps = 150
    env = VectorDataCollector(
        _make_vec("CartPole-v1", autoreset_mode), data_format=data_format
    )
    # The wrapper keeps the batched spaces of the vector environment.
    assert env.observation_space == env.env.observation_space
    assert env.action_space == env.env.action_space
    env.action_space.seed(seed)
    env.reset(seed=seed)
    for _ in range(num_steps):
        env.step(env.action_space.sample())

    dataset = _create_dataset(env, dataset_id)
    env.close()

    assert dataset.observation_space == gym.make("CartPole-v1").observation_space
    assert dataset.action_space == gym.make("CartPole-v1").action_space
    if autoreset_mode == AutoresetMode.SAME_STEP:
        assert dataset.total_steps == num_steps * NUM_ENVS
    check_data_integrity(dataset, list(range(dataset.total_episodes)))

    single_env = dataset.recover_environment()
    assert single_env.spec is not None and single_env.spec.kwargs == {}
    metadata = list(dataset.storage.get_episode_metadata(range(dataset.total_episodes)))
    episode_seeds = [episode_metadata.get("seed") for episode_metadata in metadata]
    assert sorted(s for s in episode_seeds if s is not None) == [42, 43, 44]

    for episode, episode_seed in zip(dataset.iterate_episodes(), episode_seeds):
        obs, _ = single_env.reset(seed=episode_seed)
        if episode_seed is not None:
            np.testing.assert_allclose(obs, episode.observations[0])
        # CartPole is deterministic given its state, so the episode can be replayed
        # from its first observation, including the episodes started by autoreset.
        cartpole = single_env.unwrapped
        assert isinstance(cartpole, CartPoleEnv)
        cartpole.state = episode.observations[0].astype(np.float64)
        for step in range(len(episode)):
            obs, rew, terminated, truncated, _ = single_env.step(episode.actions[step])
            np.testing.assert_allclose(obs, episode.observations[step + 1], atol=1e-5)
            assert rew == episode.rewards[step]
            assert terminated == episode.terminations[step]
        # Only the last step of an episode ends it.
        assert not np.any(episode.terminations[:-1] | episode.truncations[:-1])
        assert episode.terminations[-1] or episode.truncations[-1]
    single_env.close()

    check_load_and_delete_dataset(dataset_id)


@pytest.mark.parametrize("data_format", get_storage_keys())
@pytest.mark.parametrize("dataset_id,env_id", dummy_test_datasets)
def test_vector_data_collector_spaces(
    dataset_id, env_id, data_format, register_dummy_envs
):
    """Collect datasets with nested and image spaces and infos from vector environments."""
    env = VectorDataCollector(
        _make_vec(env_id), record_infos=True, data_format=data_format
    )
    num_steps = 13
    env.reset(seed=0)
    for _ in range(num_steps):
        env.step(env.action_space.sample())

    dataset = _create_dataset(env, dataset_id)
    env.close()

    assert isinstance(dataset, MinariDataset)
    single_env = gym.make(env_id)
    assert dataset.observation_space == single_env.observation_space
    assert dataset.action_space == single_env.action_space
    # With next-step autoreset, the sub-environments are reset every (episode length + 1)
    # steps; the episodes that are still running are stored as truncated.
    assert isinstance(single_env.unwrapped, DummyEnv)
    episode_length = single_env.unwrapped._max_timesteps
    assert dataset.total_episodes == NUM_ENVS * -(-num_steps // (episode_length + 1))
    check_data_integrity(dataset, list(range(dataset.total_episodes)))
    check_load_and_delete_dataset(dataset_id)


def test_record_infos(register_dummy_envs):
    """Each episode stores the infos of its own sub-environment."""
    env = VectorDataCollector(
        _make_vec("DummyBoxEnv-v0", AutoresetMode.SAME_STEP), record_infos=True
    )
    env.reset(seed=0)
    for _ in range(7):
        env.step(env.action_space.sample())
    dataset = _create_dataset(env, "dummy-box/vector-infos-v0")
    env.close()

    # 3 finished episodes of 5 steps, then 3 truncated ones of 2 steps.
    assert dataset.total_episodes == 2 * NUM_ENVS
    for episode in dataset.iterate_episodes():
        assert episode.infos is not None
        np.testing.assert_array_equal(
            episode.infos["timestep"].reshape(-1), np.arange(len(episode) + 1)
        )
    assert [len(episode) for episode in dataset.iterate_episodes()] == [5] * 3 + [2] * 3


def test_reset_truncates_running_episodes(register_dummy_envs):
    """Reset stores the running episodes as truncated, with the per-env seeds and options."""
    env = VectorDataCollector(_make_vec("DummyBoxEnv-v0"))
    env.reset(seed=[10, 20, 30], options={"max_timesteps": 4})
    for _ in range(2):
        env.step(env.action_space.sample())
    env.reset(seed=7)
    env.step(env.action_space.sample())
    dataset = _create_dataset(env, "dummy-box/vector-reset-v0")
    env.close()

    assert dataset.total_episodes == 2 * NUM_ENVS
    assert [len(episode) for episode in dataset.iterate_episodes()] == [2] * 3 + [1] * 3
    for episode in dataset.iterate_episodes():
        assert episode.truncations[-1] and not episode.terminations[-1]
    metadata = list(dataset.storage.get_episode_metadata(range(dataset.total_episodes)))
    assert [episode_metadata["seed"] for episode_metadata in metadata] == [
        10,
        20,
        30,
        7,
        8,
        9,
    ]
    assert metadata[0]["options"] == {"max_timesteps": 4}
    assert "options" not in metadata[3]


def test_autoreset_disabled(register_dummy_envs):
    """With autoreset disabled, finished sub-environments are reset with a mask."""
    env = VectorDataCollector(_make_vec("DummyBoxEnv-v0", AutoresetMode.DISABLED))
    env.reset(seed=0)
    env.step(env.action_space.sample())
    # Restart the first sub-environment only, with a shorter episode.
    reset_mask = np.array([True, False, False])
    env.reset(seed=100, options={"reset_mask": reset_mask, "max_timesteps": 2})
    env.step(env.action_space.sample())
    _, _, terminations, _, _ = env.step(env.action_space.sample())
    assert terminations[0] and not np.any(terminations[1:])
    # Restart the finished sub-environment.
    env.reset(seed=200, options={"reset_mask": reset_mask})
    env.step(env.action_space.sample())
    dataset = _create_dataset(env, "dummy-box/vector-disabled-v0")
    env.close()

    lengths = [len(episode) for episode in dataset.iterate_episodes()]
    assert lengths == [1, 2, 1, 4, 4]
    metadata = list(dataset.storage.get_episode_metadata(range(dataset.total_episodes)))
    seeds = [episode_metadata["seed"] for episode_metadata in metadata]
    assert seeds == [0, 100, 200, 1, 2]
    assert metadata[1]["options"] == {"max_timesteps": 2}
    assert "options" not in metadata[2]


class TruncateAtSecondStepCallback(StepDataCallback):
    """Truncate the episodes at the second step of the environment."""

    def __call__(self, env, **kwargs):
        step_data = super().__call__(env, **kwargs)
        if kwargs.get("action") is not None and step_data["info"]["timestep"][0] == 2:
            step_data["truncated"] = True
        return step_data


def test_step_data_callback_ends_episode(register_dummy_envs):
    """An episode ended by the step data callback is followed by a new one."""
    env = VectorDataCollector(
        _make_vec("DummyBoxEnv-v0"), step_data_callback=TruncateAtSecondStepCallback
    )
    env.reset(seed=0)
    for _ in range(5):
        env.step(env.action_space.sample())
    dataset = _create_dataset(env, "dummy-box/vector-callback-v0")
    env.close()

    episodes = list(dataset.iterate_episodes())
    assert [len(episode) for episode in episodes] == [2] * 3 + [3] * 3
    for first, second in zip(episodes[:3], episodes[3:]):
        assert first.truncations[-1] and second.terminations[-1]
        np.testing.assert_array_equal(first.observations[-1], second.observations[0])


def test_add_to_dataset(register_dummy_envs):
    """Episodes collected after creating the dataset can be appended to it."""
    dataset_id = "dummy-box/vector-append-v0"
    env = VectorDataCollector(_make_vec("DummyBoxEnv-v0"))
    env.reset(seed=0)
    for _ in range(5):
        env.step(env.action_space.sample())
    dataset = _create_dataset(env, dataset_id)
    assert dataset.total_episodes == NUM_ENVS

    env.reset(seed=3)
    for _ in range(5):
        env.step(env.action_space.sample())
    env.add_to_dataset(dataset)
    env.close()

    assert dataset.total_episodes == 2 * NUM_ENVS
    assert dataset.total_steps == 2 * NUM_ENVS * 5
    check_data_integrity(dataset, list(range(dataset.total_episodes)))
    check_load_and_delete_dataset(dataset_id)


def test_vector_entry_point_env():
    """Custom vector environments are supported, without per-episode seeds."""
    env = VectorDataCollector(
        gym.make_vec(
            "CartPole-v1", num_envs=NUM_ENVS, vectorization_mode="vector_entry_point"
        )
    )
    env.reset(seed=0)
    for _ in range(60):
        env.step(env.action_space.sample())
    dataset = _create_dataset(env, "cartpole/vector-entry-point-v0")
    env.close()

    assert dataset.total_episodes >= NUM_ENVS
    check_data_integrity(dataset, list(range(dataset.total_episodes)))
    metadata = list(dataset.storage.get_episode_metadata(range(dataset.total_episodes)))
    assert all("seed" not in episode_metadata for episode_metadata in metadata)
    env_spec = dataset.spec.env_spec
    assert env_spec is not None and env_spec.kwargs == {}
    dataset.recover_environment().close()


def test_step_without_reset(register_dummy_envs):
    """Stepping requires resetting through the collector first."""
    env = VectorDataCollector(_make_vec("DummyBoxEnv-v0"))
    env.env.reset(seed=0)
    with pytest.raises(RuntimeError, match="without being reset"):
        env.step(env.action_space.sample())
    env.close()
