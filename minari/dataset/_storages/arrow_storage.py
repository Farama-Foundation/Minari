from __future__ import annotations

import io
import json
import pathlib
import shutil
from itertools import zip_longest
from typing import Any, Dict, Iterable, Optional, Sequence

import gymnasium as gym
import numpy as np
from PIL import Image


try:
    import pyarrow as pa
    import pyarrow.dataset as ds
except ImportError:
    raise ImportError(
        'pyarrow is not installed. Please install it using `pip install "minari[arrow]"`'
    )

from minari.data_collector.episode_buffer import EpisodeBuffer
from minari.dataset.minari_storage import (
    MinariStorage,
    is_image_space,
    write_json_atomic,
)


_FIXEDLIST_SPACES = (gym.spaces.Box, gym.spaces.MultiDiscrete, gym.spaces.MultiBinary)


class ArrowStorage(MinariStorage):
    FORMAT = "arrow"

    def __init__(
        self,
        data_path: pathlib.Path,
        observation_space: gym.Space,
        action_space: gym.Space,
        jpeg_encoding: bool = True,
    ):
        super().__init__(data_path, observation_space, action_space, jpeg_encoding)

    @classmethod
    def _create(
        cls,
        data_path: pathlib.Path,
        observation_space: gym.Space,
        action_space: gym.Space,
        jpeg_encoding: bool = True,
    ) -> MinariStorage:
        return cls(data_path, observation_space, action_space, jpeg_encoding)

    def update_episode_metadata(
        self, metadatas: Iterable[Dict], episode_indices: Optional[Iterable] = None
    ):
        if episode_indices is None:
            episode_indices = range(self.total_episodes)

        sentinel = object()
        for new_metadata, episode_id in zip_longest(
            metadatas, episode_indices, fillvalue=sentinel
        ):
            if sentinel in (new_metadata, episode_id):
                raise ValueError("Metadatas and episode_indices have different lengths")

            assert isinstance(new_metadata, dict)
            metadata_path = self.data_path.joinpath(str(episode_id), "metadata.json")

            metadata = {}
            if metadata_path.exists():
                with open(metadata_path) as file:
                    metadata = json.load(file)
            metadata.update(new_metadata)
            write_json_atomic(metadata_path, json.dumps(metadata, cls=NumpyEncoder))

        self.update_metadata({"dataset_size": self.get_size()})

    def get_episode_metadata(self, episode_indices: Iterable[int]) -> Iterable[Dict]:
        for episode_id in episode_indices:
            metadata_path = self.data_path.joinpath(str(episode_id), "metadata.json")
            with open(metadata_path) as file:
                yield json.load(file)

    def get_episodes(self, episode_indices: Iterable[int]) -> Iterable[dict]:
        def _read_episode(ep_id):
            # Read the whole episode as one batch: scanner batches have a
            # fixed maximum size and would split long episodes. A single
            # episode is small, so a thread pool costs more than it saves.
            table = pa.dataset.dataset(
                f"{self.data_path}/{ep_id}",
                format=self.FORMAT,
                ignore_prefixes=["_", ".", "metadata.json"],
            ).to_table(use_threads=False)
            batches = table.combine_chunks().to_batches()
            # combine_chunks leaves a binary column split when it holds more
            # than 2 GiB, so the episode would not fit in one batch.
            if len(batches) != 1:
                raise ValueError(
                    f"Episode {ep_id} has a column too large to read as one "
                    f"batch ({len(batches)} batches)."
                )
            return batches[0]

        def _to_dict(id, episode):
            return {
                "id": id,
                "observations": _decode_space(
                    self.observation_space,
                    episode["observations"],
                    jpeg_encoding=self._jpeg_encoding,
                ),
                "actions": _decode_space(
                    self.action_space,
                    episode["actions"][:-1],
                    jpeg_encoding=self._jpeg_encoding,
                ),
                "rewards": np.asarray(episode["rewards"])[:-1],
                "terminations": np.asarray(episode["terminations"])[:-1],
                "truncations": np.asarray(episode["truncations"])[:-1],
                "infos": (
                    _decode_info(episode["infos"])
                    if "infos" in episode.column_names
                    else {}
                ),
            }

        return (_to_dict(ep_id, _read_episode(ep_id)) for ep_id in episode_indices)

    def update_episodes(self, episodes: Iterable[EpisodeBuffer]):
        total_steps = self.total_steps
        total_episodes = self.total_episodes
        new_episode_paths = []
        try:
            for episode_data in episodes:
                episode_id = (
                    episode_data.id if episode_data.id is not None else total_episodes
                )
                episode_metadata: dict = {
                    "id": episode_id,
                    "total_steps": len(episode_data.rewards),
                }
                if episode_data.seed is not None:
                    episode_metadata["seed"] = episode_data.seed
                if episode_data.options is not None:
                    episode_metadata["options"] = episode_data.options
                # Fail before any file is written if the metadata can't be stored:
                # writing the data would replace an existing episode.
                json.dumps(episode_metadata, cls=NumpyEncoder)

                episode_path = self.data_path.joinpath(str(episode_id))
                if episode_id >= total_episodes and episode_path.exists():
                    # These files are not in the totals, so they are left over from a
                    # failed write. The new episode must not inherit their metadata.
                    self._warn_leftover_episode(episode_id, str(episode_path))
                    shutil.rmtree(episode_path)
                if not episode_path.exists():
                    new_episode_paths.append(episode_path)
                total_episodes = max(total_episodes, episode_id + 1)
                observations = _encode_space(
                    self.observation_space,
                    episode_data.observations,
                    jpeg_encoding=self._jpeg_encoding,
                )
                rewards = np.asarray(episode_data.rewards).reshape(-1)
                terminations = np.asarray(episode_data.terminations).reshape(-1)
                truncations = np.asarray(episode_data.truncations).reshape(-1)
                pad = len(observations) - len(rewards)
                actions = _encode_space(
                    self._action_space,
                    episode_data.actions,
                    pad=pad,
                    jpeg_encoding=self._jpeg_encoding,
                )

                episode_batch = {
                    "episode_id": np.full(
                        len(observations), episode_id, dtype=np.int32
                    ),
                    "observations": observations,
                    "actions": actions,
                    "rewards": np.pad(rewards, ((0, pad))),
                    "terminations": np.pad(terminations, ((0, pad))),
                    "truncations": np.pad(truncations, ((0, pad))),
                }
                infos = _encode_info(episode_data.infos) if episode_data.infos else None
                if infos is not None:
                    episode_batch["infos"] = infos
                episode_batch = pa.RecordBatch.from_pydict(episode_batch)

                ds.write_dataset(
                    episode_batch,
                    self.data_path,
                    format=self.FORMAT,
                    partitioning=["episode_id"],
                    existing_data_behavior="overwrite_or_ignore",
                    # Without this, threaded writes can store the chunks of a long
                    # episode out of order.
                    preserve_order=True,
                )

                self.update_episode_metadata([episode_metadata], [episode_id])
                total_steps += len(rewards)

            self.update_metadata(
                {
                    "total_steps": total_steps,
                    "total_episodes": total_episodes,
                    "dataset_size": self.get_size(),
                }
            )
        except BaseException as error:
            if self._totals_were_saved(total_steps, total_episodes, error):
                # The interruption came after the metadata was saved, so the
                # episodes are stored and counted.
                raise
            # The totals do not include these episodes. This also applies to a
            # KeyboardInterrupt.
            not_removed = []
            for episode_path in new_episode_paths:
                try:
                    shutil.rmtree(episode_path)
                except FileNotFoundError:
                    pass
                except Exception as cleanup_error:
                    not_removed.append(f"{episode_path} ({cleanup_error})")
            if not_removed:
                error.add_note(
                    "Minari could not remove the files of the incomplete episodes: "
                    + ", ".join(not_removed)
                )
            raise


class ParquetStorage(ArrowStorage):
    FORMAT = "parquet"

    def __init__(
        self,
        data_path: pathlib.Path,
        observation_space: gym.Space,
        action_space: gym.Space,
        jpeg_encoding: bool = True,
    ):
        super().__init__(data_path, observation_space, action_space, jpeg_encoding)


def _encode_space(
    space: gym.Space, values: Any, pad: int = 0, jpeg_encoding: bool = True
):
    if isinstance(space, gym.spaces.Dict):
        assert isinstance(values, dict), values
        arrays, names = [], []
        for key, value in values.items():
            names.append(key)
            arrays.append(
                _encode_space(space[key], value, pad=pad, jpeg_encoding=jpeg_encoding)
            )
        return pa.StructArray.from_arrays(arrays, names=names)
    if isinstance(space, gym.spaces.Tuple):
        assert isinstance(values, tuple), values
        arrays, names = [], []
        for i, value in enumerate(values):
            names.append(str(i))
            arrays.append(
                _encode_space(space[i], value, pad=pad, jpeg_encoding=jpeg_encoding)
            )
        return pa.StructArray.from_arrays(arrays, names=names)
    elif jpeg_encoding and is_image_space(space):
        jpeg_bytes = []
        for frame in values:
            img = Image.fromarray(frame)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            jpeg_bytes.append(buffer.getvalue())
        return pa.array(jpeg_bytes, type=pa.binary())
    elif isinstance(space, _FIXEDLIST_SPACES):
        values = np.asarray(values)
        assert values.shape[1:] == space.shape
        values = values.reshape(values.shape[0], -1)
        values = np.pad(values, ((0, pad), (0, 0)))
        dtype = pa.list_(pa.from_numpy_dtype(space.dtype), list_size=values.shape[1])
        return pa.FixedSizeListArray.from_arrays(values.reshape(-1), type=dtype)
    elif isinstance(space, gym.spaces.Discrete):
        values = np.asarray(values).reshape(-1, 1)
        values = np.pad(values, ((0, pad), (0, 0)))
        return pa.array(values.squeeze(-1), type=pa.from_numpy_dtype(space.dtype))
    else:
        if not isinstance(values, list):
            values = list(values)
        return pa.array(values + [None] * pad)


def _decode_space(space, values: pa.Array, jpeg_encoding: bool = True):
    if isinstance(space, gym.spaces.Dict):
        return {
            name: _decode_space(
                subspace, values.field(name), jpeg_encoding=jpeg_encoding
            )
            for name, subspace in space.spaces.items()
        }
    elif isinstance(space, gym.spaces.Tuple):
        return tuple(
            [
                _decode_space(
                    subspace, values.field(str(i)), jpeg_encoding=jpeg_encoding
                )
                for i, subspace in enumerate(space.spaces)
            ]
        )

    elif jpeg_encoding and is_image_space(space):
        first_image = io.BytesIO((values[0]).as_py())
        first_image = np.array(Image.open(first_image))
        jpeg_images = np.empty((len(values),) + first_image.shape, dtype=np.uint8)
        jpeg_images[0] = first_image
        for i, jpeg_bytes in enumerate(values[1:], start=1):
            jpeg_bytes = io.BytesIO(jpeg_bytes.as_py())
            jpeg_images[i] = np.array(Image.open(jpeg_bytes))
        return jpeg_images

    elif isinstance(space, _FIXEDLIST_SPACES):
        data = np.stack(values.to_numpy(zero_copy_only=False))
        return data.reshape(-1, *space.shape)
    elif isinstance(space, gym.spaces.Discrete):
        return values.to_numpy()
    else:
        return values.to_pylist()


def _encode_info(info: dict) -> Optional[pa.StructArray]:
    """Encode infos as a struct array, or return None if they contain no values.

    Nested dictionaries without values are left out: they have no length, and
    Parquet can't store a struct without fields.
    """
    arrays, fields = [], []

    for key, values in info.items():
        if isinstance(values, dict):
            array = _encode_info(values)
            if array is None:
                continue
            arrays.append(array)
            fields.append(pa.field(key, array.type))

        elif isinstance(values, tuple):
            array = _encode_info({str(i): v for i, v in enumerate(values)})
            if array is None:
                continue
            arrays.append(array)
            fields.append(pa.field(key, array.type))

        elif isinstance(values, np.ndarray) or (
            isinstance(values, Sequence) and isinstance(values[0], np.ndarray)
        ):
            if isinstance(values, Sequence):
                values = np.stack(values)
            if values.ndim == 1:
                array = pa.array(values)
                if pa.types.is_list(array.type):
                    raise ValueError(
                        f"Info '{key}' is an object array of sequences, which is not "
                        "supported. Use an array with a fixed shape per step instead."
                    )
                arrays.append(array)
                fields.append(pa.field(key, array.type))
            else:
                data_enc = ",".join(str(n) for n in values.shape[1:])
                values = values.reshape(len(values), -1)
                dtype = pa.from_numpy_dtype(values.dtype)
                struct = pa.list_(dtype, list_size=values.shape[1])
                arrays.append(
                    pa.FixedSizeListArray.from_arrays(values.reshape(-1), type=struct)
                )
                fields.append(pa.field(key, struct, metadata={"shape": data_enc}))

        else:
            # Let NumPy find the common type of values padded with NaN. Arrow
            # rejects booleans mixed with NaN and reads large uint64 as negative.
            # Without NaN, leave the values to Arrow: NumPy can round integers.
            try:
                numeric_values = np.asarray(values)
            except ValueError:
                numeric_values = None
            if (
                numeric_values is not None
                and numeric_values.ndim == 1
                and numeric_values.dtype.kind == "f"
                and np.isnan(numeric_values).any()
            ):
                array = pa.array(numeric_values)
            else:
                values = list(values)
                is_bool = [isinstance(value, (bool, np.bool_)) for value in values]
                if (
                    any(is_bool)
                    and not all(is_bool)
                    and numeric_values is not None
                    and numeric_values.dtype.kind in "iuf"
                ):
                    # Arrow rejects booleans mixed with other numbers.
                    values = [int(v) if b else v for v, b in zip(values, is_bool)]
                array = pa.array(values)
            arrays.append(array)
            fields.append(pa.field(key, array.type))

    if not arrays:
        return None
    return pa.StructArray.from_arrays(arrays, fields=fields)


def _decode_info(values: pa.Array):
    nested_dict = {}
    for i, field in enumerate(values.type):
        if pa.types.is_struct(field.type):
            nested_dict[field.name] = _decode_info(values.field(i))
        else:
            value = np.stack(values.field(i).to_numpy(zero_copy_only=False))
            if field.metadata is not None and b"shape" in field.metadata:
                # Older versions stored an empty shape for scalars.
                raw_shape = field.metadata[b"shape"]
                data_shape = (
                    tuple(int(d) for d in raw_shape.split(b",")) if raw_shape else ()
                )
                value = value.reshape(len(value), *data_shape)
            nested_dict[field.name] = value
    return nested_dict


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return super().default(obj)
