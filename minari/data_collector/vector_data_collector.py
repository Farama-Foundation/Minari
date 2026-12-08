from __future__ import annotations

import copy
import secrets
import shutil
from typing import Any, List, Optional, Sequence, Type

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import EnvSpec
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv, VectorEnv, VectorWrapper
from gymnasium.vector.utils import iterate

from minari.data_collector.callbacks import EpisodeMetadataCallback, StepDataCallback
from minari.data_collector.data_collector import AUTOSEED_BIT_SIZE, _BaseCollector
from minari.data_collector.episode_buffer import EpisodeBuffer


# Values of `gymnasium.vector.AutoresetMode`, compared as strings since the enum
# is not available in every supported Gymnasium version.
_NEXT_STEP = "NextStep"
_SAME_STEP = "SameStep"
_DISABLED = "Disabled"

# Keys added by vector environments using the same-step autoreset mode.
_FINAL_INFO_KEYS = ("final_obs", "final_info")

# Keyword arguments that `gymnasium.make_vec` adds to the environment spec.
_VECTOR_SPEC_KWARGS = ("num_envs", "vectorization_mode", "vector_kwargs", "wrappers")


class VectorDataCollector(VectorWrapper, _BaseCollector):
    r"""Gymnasium vector environment wrapper that collects step data.

    This wrapper is the vector environment counterpart of :class:`minari.DataCollector`:
    it keeps one episode buffer per sub-environment, splits the batched step data
    and stores each episode in the dataset when it finishes:

    .. code::

        import minari
        import gymnasium as gym

        env = minari.VectorDataCollector(gym.make_vec('EnvID', num_envs=4))

        env.reset(seed=42)

        for _ in range(num_steps):
            action = env.action_space.sample()
            obs, rew, terminated, truncated, info = env.step(action)

        dataset = env.create_dataset(dataset_id="env_name/dataset_name-v(version)", **kwargs)

    Some of the characteristics of this wrapper:

        * The observation and action spaces of the dataset are the single
          (unbatched) spaces of the vector environment.

        * Episodes are stored in the order in which they finish. Episodes that are
          still running when calling ``reset``, ``create_dataset`` or ``add_to_dataset``
          are stored as truncated.

        * The ``next-step`` and ``same-step`` autoreset modes of Gymnasium are supported,
          as well as the ``disabled`` mode, where finished sub-environments are reset with
          ``options={"reset_mask": mask}``. Episodes started by an autoreset have no seed.

        * The ``seed`` recorded for the episode of the ``i``-th sub-environment is ``seed + i``
          if ``seed`` is an integer, which is how :class:`gymnasium.vector.SyncVectorEnv` and
          :class:`gymnasium.vector.AsyncVectorEnv` seed their sub-environments. Episodes
          collected from other vector environments have no seed.

        * The step data callback is called once per sub-environment with its unbatched data
          and with the vector environment as ``env``.
    """

    def __init__(
        self,
        env: VectorEnv,
        step_data_callback: Type[StepDataCallback] = StepDataCallback,
        episode_metadata_callback: Type[
            EpisodeMetadataCallback
        ] = EpisodeMetadataCallback,
        record_infos: bool = False,
        observation_space: Optional[gym.Space] = None,
        action_space: Optional[gym.Space] = None,
        data_format: Optional[str] = None,
        *,
        jpeg_encoding: bool = True,
    ):
        """Initialize the data collector attributes and create the temporary directory for caching.

        Args:
            env (gym.vector.VectorEnv): Gymnasium vector environment
            step_data_callback (type[StepDataCallback], optional): Callback class to edit/update the step data of each sub-environment before storing it to buffer. Defaults to StepDataCallback.
            episode_metadata_callback (type[EpisodeMetadataCallback], optional): Callback class to add custom metadata to episode group in HDF5 file. Defaults to EpisodeMetadataCallback.
            record_infos (bool, optional): If True record the info of each sub-environment at each step. Defaults to False.
            observation_space (gym.Space): Observation space of the dataset. The default value is the single observation space of the vector environment.
            action_space (gym.Space): Action space of the dataset. The default value is the single action space of the vector environment.
            data_format (str, optional): Data format to store the data in the Minari dataset. If None (defaults), it will use the default format of MinariStorage.
            jpeg_encoding (bool): If True (default), image-space observations and actions are JPEG-encoded on disk (lossy, smaller). Set to False to store raw arrays (lossless but larger).
        """
        super().__init__(env)
        autoreset_mode = env.metadata.get("autoreset_mode", _NEXT_STEP)
        self._autoreset_mode = getattr(autoreset_mode, "value", autoreset_mode)
        if self._autoreset_mode not in (_NEXT_STEP, _SAME_STEP, _DISABLED):
            raise ValueError(f"Unsupported autoreset mode: {autoreset_mode}")

        self._init_collector(
            step_data_callback=step_data_callback,
            episode_metadata_callback=episode_metadata_callback,
            record_infos=record_infos,
            observation_space=(
                env.single_observation_space
                if observation_space is None
                else observation_space
            ),
            action_space=(
                env.single_action_space if action_space is None else action_space
            ),
            data_format=data_format,
            jpeg_encoding=jpeg_encoding,
            env_spec=_single_env_spec(env.spec),
        )
        self._buffers: List[Optional[EpisodeBuffer]] = [None] * self.num_envs
        self._autoreset_envs = np.zeros(self.num_envs, dtype=np.bool_)

    def step(self, actions):
        """Gymnasium vector environment step method."""
        obs, rewards, terminations, truncations, infos = self.env.step(actions)

        env_actions = iterate(self.env.action_space, actions)
        env_observations = iterate(self.env.observation_space, obs)
        for i, (action, observation) in enumerate(zip(env_actions, env_observations)):
            observation = copy.deepcopy(observation)
            if self._autoreset_mode == _NEXT_STEP and self._autoreset_envs[i]:
                # The sub-environment was reset instead of stepped.
                self._flush_buffer(i)
                self._start_episode(i, observation, _unbatch_info(infos, i))
                continue

            buffer = self._buffers[i]
            if buffer is None:
                raise RuntimeError(
                    f"Sub-environment {i} was stepped without being reset first."
                )

            env_done = bool(terminations[i] or truncations[i])
            same_step_reset = self._autoreset_mode == _SAME_STEP and env_done
            if same_step_reset:
                step_observation = copy.deepcopy(infos["final_obs"][i])
                step_info = _unbatch_info(infos["final_info"], i)
            else:
                step_observation = observation
                step_info = _unbatch_info(infos, i, exclude=_FINAL_INFO_KEYS)

            step_data = self._step_data_callback(
                env=self.env,
                obs=step_observation,
                info=step_info,
                action=copy.deepcopy(action),
                rew=rewards[i],
                terminated=bool(terminations[i]),
                truncated=bool(truncations[i]),
            )
            self._check_step_data_spaces(step_data)

            if not self._record_infos:
                step_data["info"] = {}
            buffer = buffer.add_step_data(step_data)

            episode_done = step_data["terminated"] or step_data["truncated"]
            if episode_done:
                self._storage.update_episodes([buffer])
                self._buffers[i] = None
            else:
                self._buffers[i] = buffer

            if same_step_reset:
                self._flush_buffer(i)
                self._start_episode(
                    i, observation, _unbatch_info(infos, i, exclude=_FINAL_INFO_KEYS)
                )
            elif episode_done and not env_done:
                # The step data callback ended the episode while the sub-environment
                # keeps running: the next episode starts from the last observation.
                self._buffers[i] = EpisodeBuffer(
                    observations=step_data["observation"],
                    infos=step_data["info"] if self._record_infos else None,
                )

        self._autoreset_envs = np.logical_or(terminations, truncations)
        return obs, rewards, terminations, truncations, infos

    def reset(
        self,
        *,
        seed: int | list[int | None] | None = None,
        options: dict[str, Any] | None = None,
    ):
        """Gymnasium vector environment reset.

        If no seed is set, one will be automatically generated, for reproducibility,
        unless ``minari_autoseed=False`` in the ``options`` dictionary.
        If ``options`` contains a ``reset_mask``, only the masked sub-environments are reset,
        and only their episodes are restarted.

        Args:
            seed (optional int or list): The seed or list of seeds (one per sub-environment) used to
                initialize the PRNG of the sub-environments. If no seed is specified, one will be
                automatically generated (by default).
            options (optional dict): Additional information to specify how the environments are reset.
                Set ``minari_autoseed=False`` to disable automatic seeding.

        Returns:
            observations (ObsType): Batched observations of the initial states.
            infos (dictionary): Batched auxiliary information complementing ``observations``.
        """
        reset_mask = np.ones(self.num_envs, dtype=np.bool_)
        episode_options = options
        if options is not None and "reset_mask" in options:
            reset_mask = options["reset_mask"]
            episode_options = {
                key: value for key, value in options.items() if key != "reset_mask"
            }

        autoseed_enabled = (not options) or options.get("minari_autoseed", True)
        if seed is None and autoseed_enabled:
            # Keep `seed + i` within the uint64 range supported by the storage.
            seed = secrets.randbelow(2**AUTOSEED_BIT_SIZE - self.num_envs + 1)

        # Gymnasium vector environments remove `reset_mask` from the options.
        env_options = dict(options) if options is not None else None
        obs, infos = self.env.reset(
            seed=seed,  # pyright: ignore[reportGeneralTypeIssues]
            options=env_options,
        )
        self._autoreset_envs[reset_mask] = False

        if not isinstance(self.env.unwrapped, (SyncVectorEnv, AsyncVectorEnv)):
            # Other vector environments may not seed each sub-environment.
            seeds = [None] * self.num_envs
        elif seed is None or isinstance(seed, int):
            seeds = [None if seed is None else seed + i for i in range(self.num_envs)]
        else:
            seeds = list(seed)

        for i, observation in enumerate(iterate(self.env.observation_space, obs)):
            if reset_mask[i]:
                self._flush_buffer(i)
                self._start_episode(
                    i,
                    copy.deepcopy(observation),
                    _unbatch_info(infos, i),
                    seed=seeds[i],
                    options=episode_options,
                )
        return obs, infos

    def _start_episode(
        self,
        index: int,
        observation: Any,
        info: dict,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        step_data = self._step_data_callback(env=self.env, obs=observation, info=info)
        self._check_step_data_spaces(step_data, check_action=False)
        self._buffers[index] = EpisodeBuffer(
            seed=seed,
            options=options,
            observations=step_data["observation"],
            infos=step_data["info"] if self._record_infos else None,
        )

    def _flush_buffer(self, index: int):
        buffer = self._buffers[index]
        if buffer is not None and len(buffer) > 0:
            if not buffer.terminations[-1]:
                buffer.truncations[-1] = True
            self._storage.update_episodes([buffer])
        self._buffers[index] = None

    def _flush_to_storage(self):
        for i in range(self.num_envs):
            self._flush_buffer(i)

    def close(self, **kwargs: Any):
        """Close the VectorDataCollector.

        Clear buffers and close temporary directory.
        """
        super().close(**kwargs)
        self._buffers = [None] * self.num_envs
        shutil.rmtree(self._tmp_dir.name)


def _unbatch_info(infos: dict, index: int, exclude: Sequence[str] = ()) -> dict:
    """Get the info of a single sub-environment from the batched vector environment infos.

    Vector environments pair each info ``key`` with a boolean mask ``_key`` telling which
    sub-environments returned it. Top-level keys in ``exclude`` are skipped.
    """
    info = {}
    for key, value in infos.items():
        if key in exclude or (key.startswith("_") and key[1:] in infos):
            continue
        mask = infos.get(f"_{key}")
        if mask is not None and not mask[index]:
            continue
        if isinstance(value, dict):
            info[key] = _unbatch_info(value, index)
        else:
            info[key] = value[index]
    return info


def _single_env_spec(spec: Optional[EnvSpec]) -> Optional[EnvSpec]:
    """Get the spec of a sub-environment from the spec of a vector environment."""
    if spec is None:
        return None
    single_env_spec = copy.deepcopy(spec)
    kwargs = {
        key: value
        for key, value in spec.kwargs.items()
        if key not in _VECTOR_SPEC_KWARGS
    }
    if spec.kwargs.get("vectorization_mode") == "vector_entry_point":
        # `make_vec` passes the time limit to the vector entry point as a keyword argument.
        kwargs.pop("max_episode_steps", None)
    single_env_spec.kwargs = kwargs
    return single_env_spec
