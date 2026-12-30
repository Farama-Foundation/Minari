from __future__ import annotations

import copy
import importlib.metadata
import os
import re
import shutil
import warnings
from collections.abc import Callable, Iterable
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.envs.registration import EnvSpec
from gymnasium.wrappers import RecordEpisodeStatistics

from minari.data_collector.episode_buffer import EpisodeBuffer
from minari.dataset._env_spec import EnvSpecError, parse_env_spec, resolve_env_spec
from minari.dataset.minari_dataset import MinariDataset, parse_dataset_id
from minari.dataset.minari_storage import MinariStorage
from minari.namespace import create_namespace, list_local_namespaces
from minari.serialization import deserialize_space
from minari.storage.datasets_root_dir import get_dataset_path


# Use importlib due to circular import when: "from minari import __version__"
__version__ = importlib.metadata.version("minari")


def validate_datasets_to_combine(
    datasets_to_combine: list[MinariDataset],
) -> EnvSpec | None:
    """Check if the given datasets can be combined.

    Tests if the datasets were created with the same environment (`env_spec`) and re-calculates the
    `max_episode_steps` argument.

    Also checks that the datasets obs/act spaces are the same.

    Args:
        datasets_to_combine (List[MinariDataset]): list of MinariDataset to combine

    Returns:
        combined_dataset_env_spec (EnvSpec): the resulting EnvSpec of combining the MinariDatasets

    """
    if any(
        dataset.action_space != datasets_to_combine[0].action_space
        for dataset in datasets_to_combine
    ):
        raise ValueError("The datasets to combine must have the same action space.")
    if any(
        dataset.observation_space != datasets_to_combine[0].observation_space
        for dataset in datasets_to_combine
    ):
        raise ValueError(
            "The datasets to combine must have the same observation space."
        )

    # get first among the dataset's env_spec which is not None
    first_not_none_env_spec = next(
        (
            dataset.spec.env_spec
            for dataset in datasets_to_combine
            if dataset.spec.env_spec is not None
        ),
        None,
    )

    # early return where all datasets have no env_spec
    if first_not_none_env_spec is None:
        return None

    common_env_spec = copy.deepcopy(first_not_none_env_spec)

    # updating the common_env_spec's max_episode_steps & checking equivalence of all env specs
    for dataset in datasets_to_combine:
        assert isinstance(dataset, MinariDataset)
        env_spec = dataset.spec.env_spec
        if env_spec is not None:
            if (
                common_env_spec.max_episode_steps is None
                or env_spec.max_episode_steps is None
            ):
                common_env_spec.max_episode_steps = None
            else:
                common_env_spec.max_episode_steps = max(
                    common_env_spec.max_episode_steps, env_spec.max_episode_steps
                )
            # setting max_episode_steps in object's copy to same value for sake of checking equality
            env_spec_copy = copy.deepcopy(env_spec)
            env_spec_copy.max_episode_steps = common_env_spec.max_episode_steps
            if env_spec_copy != common_env_spec:
                raise ValueError(
                    "The datasets to be combined have different values for `env_spec` attribute."
                )
        else:
            raise ValueError(
                "Cannot combine datasets having env_spec with those having no env_spec."
            )

    return common_env_spec


class RandomPolicy:
    """A random action selection policy to compute `ref_min_score`."""

    def __init__(self, env: gym.Env):
        self.action_space = env.action_space
        self.action_space.seed(123)
        self.observation_space = env.observation_space

    def __call__(self, observation: ObsType) -> ActType:
        assert self.observation_space.contains(observation)
        return self.action_space.sample()


def _get_evaluation_env_spec(metadata: dict[str, Any]) -> EnvSpec | None:
    """Return the spec that `recover_environment(eval_env=True)` uses after a reload."""
    stored_spec = metadata.get("eval_env_spec")
    if stored_spec is None:
        stored_spec = metadata.get("env_spec")
    if stored_spec is None:
        return None
    spec = parse_env_spec(stored_spec)
    try:
        return resolve_env_spec(spec)
    except EnvSpecError:  # not registered here, compare it as stored
        return spec


def _get_common_evaluation_metadata(datasets: list[MinariDataset]) -> dict[str, Any]:
    """Return the evaluation env spec and reference scores that all datasets share."""
    keys = ["eval_env_spec", "ref_min_score", "ref_max_score"]
    metadata = [dataset.storage.metadata for dataset in datasets]
    # the metadata can be newer than the specs that the datasets loaded
    eval_env_specs = [_get_evaluation_env_spec(data) for data in metadata]
    if any(spec != eval_env_specs[0] for spec in eval_env_specs):
        # reference scores only apply to the environment they were measured in
        different = keys
    else:
        different = [
            key
            for key in keys[1:]
            if any(data.get(key) != metadata[0].get(key) for data in metadata)
        ]
    # the first stored value of each key; not all datasets need an `eval_env_spec`
    stored = {
        key: data[key]
        for key in keys
        for data in reversed(metadata)
        if data.get(key) is not None
    }
    dropped = [key for key in different if key in stored]
    if dropped:
        warnings.warn(
            "The datasets to combine have different evaluation environments or "
            f"reference scores. The combined dataset does not store {dropped}.",
            stacklevel=3,
        )
    return {key: value for key, value in stored.items() if key not in different}


def combine_datasets(datasets_to_combine: list[MinariDataset], new_dataset_id: str):
    """Combine a group of MinariDataset in to a single dataset with its own name id.

    The new dataset will contain a metadata attribute `combined_datasets` containing a list
    with the dataset names that were combined to form this new Minari dataset.
    Only the selected episodes of each dataset are copied, in their existing order.
    Image data is JPEG-encoded only if all input datasets enable JPEG encoding.
    If any input disables it, the combined dataset stores raw arrays to avoid
    introducing lossy compression. If all inputs enable it, images are decoded
    and JPEG-encoded again, which adds further compression loss.
    All datasets must have equal observation and action spaces, including when
    no environment spec is stored.
    The evaluation environment spec and the reference scores are kept if they are
    the same in all datasets. Otherwise they are left out with a warning. If the
    evaluation environments differ, the reference scores are left out too.
    A dataset without an evaluation environment is compared by its `env_spec`.

    Args:
        datasets_to_combine (list[MinariDataset]): list of datasets to be combined
        new_dataset_id (str): name id for the newly created dataset

    Returns:
        combined_dataset (MinariDataset): the resulting MinariDataset
    """
    combined_dataset_env_spec = validate_datasets_to_combine(datasets_to_combine)
    evaluation_metadata = _get_common_evaluation_metadata(datasets_to_combine)

    namespace = parse_dataset_id(new_dataset_id)[0]
    if namespace is not None and namespace not in list_local_namespaces():
        create_namespace(namespace)

    new_dataset_path = get_dataset_path(new_dataset_id)
    new_dataset_path.mkdir()
    new_storage = MinariStorage.new(
        new_dataset_path.joinpath("data"),
        env_spec=combined_dataset_env_spec,
        observation_space=datasets_to_combine[0].observation_space,
        action_space=datasets_to_combine[0].action_space,
        data_format=datasets_to_combine[0].storage.FORMAT,
        jpeg_encoding=all(
            dataset.storage.jpeg_encoding for dataset in datasets_to_combine
        ),
    )

    new_storage.update_metadata(
        {
            "dataset_id": new_dataset_id,
            "combined_datasets": [
                dataset.spec.dataset_id for dataset in datasets_to_combine
            ],
            "minari_version": __version__,
            **evaluation_metadata,
        }
    )

    for dataset in datasets_to_combine:
        new_storage.update_from_storage(
            dataset.storage, episode_indices=dataset.episode_indices
        )

    return MinariDataset(new_storage)


def split_dataset(
    dataset: MinariDataset, sizes: list[int], seed: int | None = None
) -> list[MinariDataset]:
    """Split a MinariDataset in multiple datasets.

    Args:
        dataset (MinariDataset): the MinariDataset to split
        sizes (List[int]): non-negative sizes of the resulting datasets
        seed (Optional[int]): random seed

    Returns:
        datasets (List[MinariDataset]): resulting list of datasets

    Raises:
        ValueError: if any size is negative or the sum exceeds the dataset's episode count.
    """
    if any(size < 0 for size in sizes):
        raise ValueError("The split sizes must be non-negative.")
    if sum(sizes) > dataset.total_episodes:
        raise ValueError(
            "Incompatible arguments: the sum of sizes exceeds ",
            f"the number of episodes in the dataset ({dataset.total_episodes})",
        )
    generator = np.random.default_rng(seed=seed)
    indices = generator.permutation(dataset.episode_indices)
    out_datasets = []
    start_idx = 0
    for length in sizes:
        end_idx = start_idx + length
        slice_dataset = MinariDataset(
            dataset.spec.data_path, indices[start_idx:end_idx]
        )
        out_datasets.append(slice_dataset)
        start_idx = end_idx

    return out_datasets


def get_average_reference_score(
    env: gym.Env,
    policy: Callable[[ObsType], ActType],
    num_episodes: int,
) -> float:
    env = RecordEpisodeStatistics(env, num_episodes)
    episode_returns = []
    obs, _ = env.reset(seed=123)
    for _ in range(num_episodes):
        while True:
            action = policy(obs)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                episode_returns.append(info["episode"]["r"])
                obs, _ = env.reset()
                break

    mean_ref_score = np.mean(episode_returns, dtype=np.float32)
    return float(mean_ref_score)


def _generate_dataset_path(dataset_id: str) -> str | os.PathLike:
    """Checks if the dataset already exists locally, then create and return the data storage directory."""
    dataset_path = get_dataset_path(dataset_id)
    if os.path.exists(dataset_path):
        raise ValueError(
            f"A Minari dataset with ID {dataset_id} already exists and it cannot be overridden. Please use a different dataset name or version."
        )

    dataset_path = os.path.join(dataset_path, "data")
    os.makedirs(dataset_path)

    return dataset_path


def _warn_on_unrecreatable_wrappers(
    env_spec: EnvSpec | None,
    recover_call: str,
    alternative: str,
    stacklevel: int = 3,
) -> None:
    """Warn if the spec contains wrappers that `gym.make` may not be able to rebuild.

    Gymnasium records ``kwargs=None`` for wrappers that do not inherit from
    ``gymnasium.utils.RecordConstructorArgs``, and `gym.make` raises on them. The
    exception is a wrapper applied by the environment's own entry point, which
    `gym.make` does not need to rebuild. The spec does not tell the two cases apart.

    Args:
        env_spec (EnvSpec, optional): the spec that will be saved with the dataset.
        recover_call (str): the `MinariDataset` call that may fail, used in the message.
        alternative (str): what the user can do instead of changing the wrappers.
        stacklevel (int): passed to `warnings.warn`. The default points at the caller of the function that calls this helper.
    """
    if env_spec is None:
        return
    names = [w.name for w in env_spec.additional_wrappers if w.kwargs is None]
    if names:
        warnings.warn(
            "These environment wrappers do not inherit from "
            f"`gymnasium.utils.RecordConstructorArgs`: {', '.join(names)}. They will "
            f"be saved in the dataset, and `{recover_call}` may fail. {alternative} "
            "Otherwise, make them inherit from `RecordConstructorArgs` and call "
            "`RecordConstructorArgs.__init__` with their constructor arguments.",
            UserWarning,
            stacklevel=stacklevel,
        )


def _generate_dataset_metadata(
    dataset_id: str,
    env_spec: EnvSpec | None,
    eval_env: str | gym.Env | EnvSpec | None,
    algorithm_name: str | None,
    author: str | set[str] | None,
    author_email: str | set[str] | None,
    code_permalink: str | None,
    ref_min_score: float | None,
    ref_max_score: float | None,
    expert_policy: Callable[[ObsType], ActType] | None,
    num_episodes_average_score: int,
    description: str | None,
    requirements: list | None,
) -> dict[str, Any]:
    """Return the metadata dictionary of the dataset."""
    dataset_metadata: dict[str, Any] = {
        "dataset_id": dataset_id,
    }
    # NoneType warnings
    if code_permalink is None:
        warnings.warn(
            "`code_permalink` is set to None. For reproducibility purposes it is highly recommended to link your dataset to versioned code.",
            UserWarning,
            stacklevel=2,
        )
    else:
        dataset_metadata["code_permalink"] = code_permalink

    if author is None:
        warnings.warn(
            "`author` is set to None. For longevity purposes it is highly recommended to provide an author name.",
            UserWarning,
            stacklevel=2,
        )
    else:
        dataset_metadata["author"] = {author} if isinstance(author, str) else author

    if author_email is None:
        warnings.warn(
            "`author_email` is set to None. For longevity purposes it is highly recommended to provide an author email, or some other obvious contact information.",
            UserWarning,
            stacklevel=2,
        )
    else:
        dataset_metadata["author_email"] = (
            {author_email} if isinstance(author_email, str) else author_email
        )

    if algorithm_name is None:
        warnings.warn(
            "`algorithm_name` is set to None. For reproducibility purpose it's highly recommended to set your algorithm",
            UserWarning,
            stacklevel=2,
        )
    else:
        dataset_metadata["algorithm_name"] = algorithm_name

    if description is None:
        warnings.warn(
            "`description` is set to None. For longevity purposes it is highly recommended to provide a description of the dataset",
            UserWarning,
            stacklevel=2,
        )
    else:
        dataset_metadata["description"] = description

    dataset_metadata["minari_version"] = __version__

    if expert_policy is not None and ref_max_score is not None:
        raise ValueError(
            "Can't pass a value for `expert_policy` and `ref_max_score` at the same time."
        )

    if eval_env is None:
        warnings.warn(
            f"`eval_env` is set to None. If another environment is intended to be used for evaluation please specify corresponding Gymnasium environment (gym.Env | gym.envs.registration.EnvSpec). "
            f"If None the environment used to collect the data (`env={env_spec}`) will be used for this purpose.",
            UserWarning,
            stacklevel=2,
        )
        eval_env_spec = env_spec
    else:
        if isinstance(eval_env, str):
            eval_env_spec = gym.spec(eval_env)
        elif isinstance(eval_env, EnvSpec):
            eval_env_spec = eval_env
        elif isinstance(eval_env, gym.Env):
            eval_env_spec = eval_env.spec
        else:
            raise ValueError(
                "The `eval_env` argument must be of types str|EnvSpec|gym.Env"
            )
        assert eval_env_spec is not None
        _warn_on_unrecreatable_wrappers(
            eval_env_spec,
            recover_call="recover_environment(eval_env=True)",
            alternative="If possible, pass an `eval_env` without them.",
            stacklevel=4,
        )
        dataset_metadata["eval_env_spec"] = eval_env_spec.to_json()

    if env_spec is None:
        warnings.warn(
            "env_spec is None, no environment spec is provided during collection for this dataset",
            UserWarning,
            stacklevel=2,
        )

    if eval_env_spec is not None and (
        expert_policy is not None or ref_max_score is not None
    ):
        env_ref_score = gym.make(eval_env_spec)
        try:
            if ref_min_score is None:
                ref_min_score = get_average_reference_score(
                    env_ref_score,
                    RandomPolicy(env_ref_score),
                    num_episodes_average_score,
                )

            if expert_policy is not None:
                ref_max_score = get_average_reference_score(
                    env_ref_score, expert_policy, num_episodes_average_score
                )
        finally:
            env_ref_score.close()
        dataset_metadata["ref_max_score"] = ref_max_score
        dataset_metadata["ref_min_score"] = ref_min_score
        dataset_metadata["num_episodes_average_score"] = num_episodes_average_score
    elif ref_min_score is not None and ref_max_score is not None:
        # Without an environment the scores cannot be estimated, but the ones
        # given by the user can still be stored.
        dataset_metadata["ref_max_score"] = ref_max_score
        dataset_metadata["ref_min_score"] = ref_min_score

    if requirements is not None:
        dataset_metadata["requirements"] = requirements
    return dataset_metadata


def create_dataset_from_buffers(
    dataset_id: str,
    buffer: list[EpisodeBuffer],
    env: str | gym.Env | EnvSpec | None = None,
    eval_env: str | gym.Env | EnvSpec | None = None,
    algorithm_name: str | None = None,
    author: str | set[str] | None = None,
    author_email: str | set[str] | None = None,
    code_permalink: str | None = None,
    action_space: gym.spaces.Space | None = None,
    observation_space: gym.spaces.Space | None = None,
    ref_min_score: float | None = None,
    ref_max_score: float | None = None,
    expert_policy: Callable[[ObsType], ActType] | None = None,
    num_episodes_average_score: int = 100,
    description: str | None = None,
    data_format: str | None = None,
    requirements: list | None = None,
    *,
    jpeg_encoding: bool = True,
):
    """Create Minari dataset from a list of episode dictionary buffers.

    The ``dataset_id`` parameter corresponds to the name of the dataset, with the syntax as follows:
    ``(namespace/)(env_name/)dataset_name(-v[version])`` where ``env_name`` identifies, if present, the name of the environment used to generate the dataset ``dataset_name`` and ``namespace`` optionally groups datasets together.
    This ``dataset_id`` is used to load the Minari datasets with :meth:`minari.load_dataset`.

    Args:
        dataset_id (str): name id to identify Minari dataset.
        buffer (list[EpisodeBuffer]): list of episode buffer with data.
        env (str | gym.Env | EnvSpec, optional): Gymnasium environment(gym.Env)/environment id(str)/environment spec(EnvSpec) used to collect the buffer data. Defaults to None.
        eval_env (str | gym.Env | EnvSpec, optional): Gymnasium environment(gym.Env)/environment id(str)/environment spec(EnvSpec) to use for evaluation with the dataset. After loading the dataset, the environment can be recovered as follows: `MinariDataset.recover_environment(eval_env=True).
                                                If None, and if the `env` used to collect the buffer data is available, latter will be used for evaluation.
        algorithm_name (str, optional): name of the algorithm used to collect the data. Defaults to None.
        author (str | set, optional): name of the author(s) that generated the dataset. Defaults to None.
        author_email (str | set, optional): email(s) of the author(s) that generated the dataset. Defaults to None.
        code_permalink (str, optional): link to relevant code used to generate the dataset. Defaults to None.
        ref_min_score (float, optional): minimum reference score from the average returns of a random policy. This value is later used to normalize a score with :meth:`minari.get_normalized_score`. If default None the value will be estimated with a default random policy.
                                                    Also note that this attribute will be added to the Minari dataset only if `ref_max_score` or `expert_policy` are assigned a valid value other than None.
        ref_max_score (float, optional): maximum reference score from the average returns of a hypothetical expert policy. This value is used in `MinariDataset.get_normalized_score()`. Default None.
        expert_policy (Callable[[ObsType], ActType], optional): policy to compute `ref_max_score` by averaging the returns over a number of episodes equal to  `num_episodes_average_score`.
                                                                        `ref_max_score` and `expert_policy` can't be passed at the same time. Default to None
        num_episodes_average_score (int): number of episodes to average over the returns to compute `ref_min_score` and `ref_max_score`. Default to 100.
                observation_space:
        action_space (gym.spaces.Space, optional): action space of the environment. If None (default) use the environment action space.
        observation_space (gym.spaces.Space, optional): observation space of the environment. If None (default) use the environment observation space.
        description (str, optional): description of the dataset being created. Defaults to None.
        data_format (str, optional): Data format to store the data in the Minari dataset. If None (defaults), it will use the default format of MinariStorage.
        requirements (list of str, optional): list of requirements in pip-style to load the environment and reproduce the dataset. For example, `mujoco>=3.1.0,<3.2.0`, which indicate the supported version range for mujoco package. Defaults to None.
        jpeg_encoding (bool): If True (default), image-space observations and actions are JPEG-encoded on disk (lossy, smaller). Set to False to store raw arrays (lossless but larger).

    Returns:
        MinariDataset
    """
    dataset_path = _generate_dataset_path(dataset_id)
    try:
        if env is None:
            env_spec = None
            if observation_space is None or action_space is None:
                raise ValueError(
                    "Both observation space and action space must be provided, if env is None"
                )
        else:
            if isinstance(env, EnvSpec):
                env_spec = env
            elif isinstance(env, str):
                env_spec = gym.spec(env)
            elif isinstance(env, gym.Env):
                env_spec = env.spec
            else:
                raise TypeError("Unsupported env type")

            _warn_on_unrecreatable_wrappers(
                env_spec,
                recover_call="recover_environment()",
                alternative="If possible, pass an `env` without them.",
            )

            gym_env: gym.Env = gym.make(env) if isinstance(env, (str, EnvSpec)) else env
            observation_space = observation_space or gym_env.observation_space
            action_space = action_space or gym_env.action_space

        namespace = parse_dataset_id(dataset_id)[0]
        if namespace is not None and namespace not in list_local_namespaces():
            create_namespace(namespace)

        metadata = _generate_dataset_metadata(
            dataset_id,
            env_spec,
            eval_env,
            algorithm_name,
            author,
            author_email,
            code_permalink,
            ref_min_score,
            ref_max_score,
            expert_policy,
            num_episodes_average_score,
            description,
            requirements,
        )
        data_format_kwarg = (
            {"data_format": data_format} if data_format is not None else {}
        )
        storage = MinariStorage.new(
            dataset_path,
            observation_space=observation_space,
            action_space=action_space,
            env_spec=env_spec,
            jpeg_encoding=jpeg_encoding,
            **data_format_kwarg,
        )

        storage.update_metadata(metadata)
        storage.update_episodes(buffer)
        return MinariDataset(storage)
    except BaseException:
        shutil.rmtree(os.path.dirname(dataset_path), ignore_errors=True)
        raise


def get_normalized_score(dataset: MinariDataset, returns: np.ndarray) -> np.ndarray:
    r"""Normalize undiscounted episode returns using the dataset's reference scores.

    For distinct reference scores, the minimum maps to 0 and the maximum to 1.
    Scores are not clipped: a return above the upper reference can score
    more than 1, and one below the lower reference can score less than 0.

    .. math:: normalize\_score = \frac{return - ref\_min\_score}{ref\_max\_score - ref\_min\_score}

    Reference scores are optional metadata. They need not be the smallest
    and largest returns in the dataset. They typically represent the
    average returns of random and expert policies. When creating a dataset,
    you can supply custom scores (see :func:`minari.create_dataset_from_buffers`).

    Check that both scores exist and differ to avoid dividing by zero. For a
    loaded dataset with reference scores of 0 and 100, this example gives
    scores of 0, 0.5 and 1.2:

    .. code-block:: python

        import minari
        import numpy as np

        metadata = dataset.storage.metadata
        low = metadata.get("ref_min_score")
        high = metadata.get("ref_max_score")
        if low is not None and high is not None and low != high:
            scores = minari.get_normalized_score(dataset, np.array([0.0, 50.0, 120.0]))

    This function was originally provided in the `D4RL repository <https://github.com/Farama-Foundation/D4RL/blob/71a9549f2091accff93eeff68f1f3ab2c0e0a288/d4rl/offline_env.py#L71>`_.

    Args:
        dataset (MinariDataset): Dataset providing the reference scores.
        returns (np.ndarray): A single undiscounted episode return or an array of returns.

    Returns:
        Normalized scores with the same shape as the input returns.

    Raises:
        ValueError: If either reference score is missing or set to ``None``.
    """
    ref_min_score = dataset.storage.metadata.get("ref_min_score")
    ref_max_score = dataset.storage.metadata.get("ref_max_score")

    if ref_min_score is None or ref_max_score is None:
        raise ValueError(
            f"Reference score not provided for dataset {dataset.spec.dataset_id}. Can't compute the normalized score."
        )

    return (returns - ref_min_score) / (ref_max_score - ref_min_score)


def get_env_spec_dict(env_spec: EnvSpec) -> dict[str, str]:
    """Create dict of the environment specs, including observation and action space."""
    env: gym.Env | None = None
    try:
        env = new_env = gym.make(resolve_env_spec(env_spec, for_spaces=True))
        action_space_table = new_env.action_space.__repr__().replace("\n", "")
        observation_space_table = new_env.observation_space.__repr__().replace("\n", "")
    except Exception as e:
        warnings.warn(f"Failed to make env {env_spec.id}, {e}", stacklevel=2)
        action_space_table, observation_space_table = None, None
    finally:
        if env is not None:
            env.close()

    md_dict = {"ID": env_spec.id}
    if observation_space_table is not None:
        md_dict["Observation Space"] = f"`{re.sub(' +', ' ', observation_space_table)}`"
    if action_space_table is not None:
        md_dict["Action Space"] = f"`{re.sub(' +', ' ', action_space_table)}`"

    md_dict.update(
        {
            "entry_point": f"`{env_spec.entry_point}`",
            "max_episode_steps": str(env_spec.max_episode_steps),
            "reward_threshold": str(env_spec.reward_threshold),
            "nondeterministic": f"`{env_spec.nondeterministic}`",
            "order_enforce": f"`{env_spec.order_enforce}`",
            "disable_env_checker": f"`{env_spec.disable_env_checker}`",
            "kwargs": f"`{env_spec.kwargs}`",
            "additional_wrappers": f"`{env_spec.additional_wrappers}`",
            "vector_entry_point": f"`{env_spec.vector_entry_point}`",
        }
    )

    return {k: str(v) for k, v in md_dict.items()}


def get_dataset_spec_dict(dataset_spec: dict) -> dict[str, str]:
    """Create dict of the dataset specs, including observation and action space."""
    code_link = dataset_spec.get("code_permalink")
    action_space = dataset_spec.get("action_space")
    obs_space = dataset_spec.get("observation_space")

    md_dict = {
        "Total Steps": str(dataset_spec["total_steps"]),
        "Total Episodes": str(dataset_spec["total_episodes"]),
    }

    if obs_space is not None:
        if isinstance(obs_space, (dict, str)):
            obs_space = deserialize_space(obs_space)
        dataset_observation_space = obs_space.__repr__().replace("\n", "")
        md_dict["Dataset Observation Space"] = f"`{dataset_observation_space}`"

    if action_space is not None:
        if isinstance(action_space, (dict, str)):
            action_space = deserialize_space(action_space)
        dataset_action_space = action_space.__repr__().replace("\n", "")
        md_dict["Dataset Action Space"] = f"`{dataset_action_space}`"

    from minari import supported_dataset_versions

    version = dataset_spec["minari_version"]
    supported = (
        "supported" if version in supported_dataset_versions else "not supported"
    )
    author = dataset_spec.get("author", "Not provided")
    if not isinstance(author, str) and isinstance(author, Iterable):
        author = ", ".join(author)
    email = dataset_spec.get("author_email", "Not provided")
    if not isinstance(email, str) and isinstance(email, Iterable):
        email = ", ".join(email)
    assert isinstance(author, str)
    assert isinstance(email, str)
    md_dict.update(
        {
            "Algorithm": dataset_spec.get("algorithm_name", "Not provided"),
            "Author": author,
            "Email": email,
            "Code Permalink": f"[{code_link}]({code_link})",
            "Minari Version": f"`{version}` ({supported})",
            "Download": f"`minari download {dataset_spec['dataset_id']}`",
        }
    )

    return md_dict
