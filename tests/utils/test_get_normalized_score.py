import gymnasium as gym
import numpy as np
import pytest

from minari import create_dataset_from_buffers, get_normalized_score, load_dataset
from minari.data_collector import EpisodeBuffer
from minari.data_collector.data_collector import DataCollector
from tests.common import create_dummy_dataset_with_collecter_env_helper


def test_ref_score():
    env = gym.make("CartPole-v1")
    env = DataCollector(env)
    num_episodes = 10

    ref_min_score, ref_max_score = -1, 100
    dataset = create_dummy_dataset_with_collecter_env_helper(
        "cartpole/test-v0",
        env,
        num_episodes=num_episodes,
        ref_min_score=ref_min_score,
        ref_max_score=ref_max_score,
    )

    scores = np.linspace(ref_min_score, ref_max_score, num=10)
    norm_scores = np.linspace(0, 1, num=10)

    assert np.allclose(get_normalized_score(dataset, scores), norm_scores)

    # Reference scores are anchors, not clipping bounds.
    span = ref_max_score - ref_min_score
    outside = np.array([ref_min_score - span, ref_max_score + span])
    np.testing.assert_allclose(get_normalized_score(dataset, outside), [-1, 2])


def test_missing_reference_scores():
    env = DataCollector(gym.make("CartPole-v1"))
    try:
        dataset = create_dummy_dataset_with_collecter_env_helper(
            "cartpole/test-v0", env, num_episodes=1
        )
        with pytest.raises(ValueError, match="Reference score not provided"):
            get_normalized_score(dataset, np.array([1.0]))
    finally:
        env.close()


def test_ref_score_without_env_spec():
    """Reference scores given by the user are stored when the dataset has no env spec."""
    space = gym.spaces.Box(-1, 1, (1,), np.float32)
    buffer = EpisodeBuffer(
        observations=np.zeros((3, 1), np.float32),
        actions=np.zeros((2, 1), np.float32),
        rewards=[1.0, 2.0],
        terminations=[False, True],
        truncations=[False, False],
    )

    ref_min_score, ref_max_score = -1, 100
    create_dataset_from_buffers(
        "dummy/test-v0",
        [buffer],
        observation_space=space,
        action_space=space,
        ref_min_score=ref_min_score,
        ref_max_score=ref_max_score,
    )
    dataset = load_dataset("dummy/test-v0")
    assert dataset.spec.env_spec is None
    assert dataset.storage.metadata["ref_min_score"] == ref_min_score
    assert dataset.storage.metadata["ref_max_score"] == ref_max_score

    scores = np.linspace(ref_min_score, ref_max_score, num=10)
    norm_scores = np.linspace(0, 1, num=10)

    assert np.allclose(get_normalized_score(dataset, scores), norm_scores)
