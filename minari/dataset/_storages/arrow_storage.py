from __future__ import annotations

import io
import json
import pathlib
from collections.abc import Iterable, Sequence
from itertools import zip_longest
from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image


try:
    import pyarrow as pa
    import pyarrow.dataset as ds
except ImportError:
    raise ImportError(  # noqa: B904
        'pyarrow is not installed. Please install it using `pip install "minari[arrow]"`'
    )

from minari.data_collector.episode_buffer import EpisodeBuffer
from minari.dataset.minari_storage import MinariStorage, is_image_space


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

    def _write_episode_metadata(self, episode_id: str, new_metadata: dict) -> None:
        """Merge one episode's metadata without scanning the entire dataset."""
        metadata_path = self.data_path.joinpath(episode_id, "metadata.json")

        metadata = {}
        if metadata_path.exists():
            with open(metadata_path) as file:
                metadata = json.load(file)
        metadata.update(new_metadata)
        encoded_metadata = json.dumps(metadata, cls=NumpyEncoder)
        with open(metadata_path, "w") as file:
            file.write(encoded_metadata)

    def update_episode_metadata(
        self, metadatas: Iterable[dict], episode_indices: Iterable | None = None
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
            self._write_episode_metadata(str(episode_id), new_metadata)

        self.update_metadata({"dataset_size": self.get_size()})

    def get_episode_metadata(self, episode_indices: Iterable[int]) -> Iterable[dict]:
        for episode_id in episode_indices:
            metadata_path = self.data_path.joinpath(str(episode_id), "metadata.json")
            with open(metadata_path) as file:
                yield json.load(file)

    def _read_episode(self, ep_id: int) -> pa.RecordBatch:
        # Read the whole episode as one batch: scanner batches have a
        # fixed maximum size and would split long episodes. A single
        # episode is small, so a thread pool costs more than it saves.
        table = ds.dataset(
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

    def _decode_episode(self, id: int, episode: pa.RecordBatch) -> dict:
        return {
            "id": id,
            "observations": _decode_space(
                self.observation_space,
                episode["observations"],
                jpeg_encoding=self._read_jpeg_encoding,
            ),
            "actions": _decode_space(
                self.action_space,
                episode["actions"][:-1],
                jpeg_encoding=self._read_jpeg_encoding,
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

    def get_episodes(self, episode_indices: Iterable[int]) -> Iterable[dict]:
        return (
            self._decode_episode(ep_id, self._read_episode(ep_id))
            for ep_id in episode_indices
        )

    def update_episodes(self, episodes: Iterable[EpisodeBuffer]):
        total_steps = self.total_steps
        total_episodes = self.total_episodes
        try:
            for episode_data in episodes:
                episode_id = (
                    episode_data.id if episode_data.id is not None else total_episodes
                )
                metadata_path = self.data_path / str(episode_id) / "metadata.json"
                appending = episode_id < total_episodes and metadata_path.exists()
                observations = _encode_space(
                    self.observation_space,
                    episode_data.observations,
                    jpeg_encoding=self._jpeg_encoding,
                )
                rewards = np.asarray(episode_data.rewards).reshape(-1)
                terminations = np.asarray(episode_data.terminations).reshape(-1)
                truncations = np.asarray(episode_data.truncations).reshape(-1)
                # A stored episode already has its extra observation, so its padding row
                # moves to the end of the appended steps.
                pad = 1 if appending else len(observations) - len(rewards)
                if appending and len(observations) != len(rewards):
                    raise ValueError(
                        f"Appending to episode {episode_id} needs one observation per step, "
                        f"got {len(observations)} observations for {len(rewards)} steps."
                    )
                actions = _encode_space(
                    self._action_space,
                    episode_data.actions,
                    pad=pad,
                    jpeg_encoding=self._jpeg_encoding,
                )

                episode_batch = {
                    "observations": observations,
                    "actions": actions,
                    "rewards": np.pad(rewards, ((0, pad))),
                    "terminations": np.pad(terminations, ((0, pad))),
                    "truncations": np.pad(truncations, ((0, pad))),
                }
                if episode_data.infos:
                    episode_batch["infos"] = _encode_info(episode_data.infos)

                episode_steps = len(rewards)
                if appending:
                    stored = self._read_episode(episode_id)
                    if ("infos" in stored.column_names) != ("infos" in episode_batch):
                        raise ValueError(
                            "Can't append infos: the keys don't match the episode."
                        )
                    episode_steps += len(stored) - 1
                    for name, values in episode_batch.items():
                        stored_values = stored[name]
                        if name not in ("observations", "infos"):
                            stored_values = stored_values[:-1]
                        episode_batch[name] = _concat_arrays(
                            name, stored_values, values
                        )

                episode_batch["episode_id"] = np.full(
                    episode_steps + pad, episode_id, dtype=np.int32
                )
                episode_batch = pa.RecordBatch.from_pydict(episode_batch)
                if appending:
                    # Fail before writing if the new steps can't be read back together
                    # with the stored ones, for example images of another size.
                    first_row = max(len(stored) - 2, 0)
                    self._decode_episode(episode_id, episode_batch.slice(first_row))

                episode_metadata: dict = {
                    "id": episode_id,
                    "total_steps": episode_steps,
                }
                if episode_data.seed is not None:
                    episode_metadata["seed"] = episode_data.seed
                if episode_data.options is not None:
                    episode_metadata["options"] = episode_data.options
                # Fail before writing the steps if the options can't be stored.
                episode_metadata = json.loads(
                    json.dumps(episode_metadata, cls=NumpyEncoder)
                )
                if appending:
                    stored_metadata = next(
                        iter(self.get_episode_metadata([episode_id]))
                    )
                    _keep_reset_metadata(episode_metadata, stored_metadata)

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

                self._write_episode_metadata(str(episode_id), episode_metadata)
                total_steps += len(rewards)
                total_episodes = max(total_episodes, episode_id + 1)
        finally:
            # If an episode is rejected, still count the ones written before it.
            self.update_metadata(
                {
                    "total_steps": total_steps,
                    "total_episodes": total_episodes,
                    "dataset_size": self.get_size(),
                }
            )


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


def _keep_reset_metadata(new: dict, stored: dict):
    """Keep the stored seed and options, and raise a ValueError if the new ones differ."""
    for name in ("seed", "options"):
        if stored.get(name) in (None, {}):
            continue
        if new.pop(name, None) not in (None, {}, stored[name]):
            raise ValueError(f"Can't append: the {name} doesn't match the episode.")


def _check_keys(name: str, first: pa.DataType, second: pa.DataType):
    # Arrow would fill the values of a missing key with nulls.
    if pa.types.is_struct(first) or pa.types.is_struct(second):
        first_fields = {f.name: f.type for f in first} if first.num_fields else {}
        second_fields = {f.name: f.type for f in second} if second.num_fields else {}
        if first_fields.keys() != second_fields.keys():
            raise ValueError(f"Can't append {name}: the keys don't match the episode.")
        for key in first_fields:
            _check_keys(f"{name}/{key}", first_fields[key], second_fields[key])


def _concat_arrays(name: str, first: pa.Array, second: Any) -> pa.Array:
    second = pa.array(second) if isinstance(second, np.ndarray) else second
    _check_keys(name, first.type, second.type)
    # The types can differ, for example float32 and float64 rewards.
    table = pa.concat_tables(
        [pa.table({"values": first}), pa.table({"values": second})],
        promote_options="permissive",
    )
    return table["values"].combine_chunks()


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
            # NumPy can silently broadcast a single row across the frame on read.
            if frame.shape != space.shape:
                raise ValueError(
                    f"Expected JPEG frame shape {space.shape}, got {frame.shape}."
                )
            img = Image.fromarray(frame)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            jpeg_bytes.append(buffer.getvalue())
        # Image actions need a placeholder for the final observation.
        return pa.array(jpeg_bytes + [None] * pad, type=pa.binary())
    elif isinstance(space, _FIXEDLIST_SPACES):
        values = np.asarray(values)
        assert values.shape[1:] == space.shape
        values = values.reshape(values.shape[0], -1)
        values = np.pad(values, ((0, pad), (0, 0)))
        dtype = pa.list_(pa.from_numpy_dtype(space.dtype), list_size=values.shape[1])
        values = values.reshape(-1)
        array = pa.array(values, type=dtype.value_type)
        if values.dtype not in (space.dtype, object):
            # A space can contain values of another dtype, e.g. bool arrays in MultiBinary.
            # Arrow rounds or overflows some values that the dtype can't hold.
            stored_values = array.to_numpy(zero_copy_only=False)
            if not np.array_equal(stored_values, values, equal_nan=True):
                raise ValueError(
                    f"Can't store {values.dtype} values as {space.dtype}, the dtype of "
                    f"{space}, without changing them."
                )
        return pa.FixedSizeListArray.from_arrays(array, type=dtype)
    elif isinstance(space, gym.spaces.Discrete):
        values = np.asarray(values).reshape(-1, 1)
        values = np.pad(values, ((0, pad), (0, 0)))
        return pa.array(values.squeeze(-1), type=pa.from_numpy_dtype(space.dtype))
    else:
        if not isinstance(values, list):
            values = list(values)
        return pa.array(values + [None] * pad)


def _decode_space(space, values: pa.Array, jpeg_encoding: bool | None = True):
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

    if jpeg_encoding is None:
        # JPEG frames are binary values. Raw pixels use fixed-size lists.
        jpeg_encoding = pa.types.is_binary(values.type)

    if jpeg_encoding and is_image_space(space):
        first_image = io.BytesIO((values[0]).as_py())
        first_image = np.array(Image.open(first_image))
        jpeg_images = np.empty((len(values),) + first_image.shape, dtype=np.uint8)
        jpeg_images[0] = first_image
        for i, jpeg_bytes in enumerate(values[1:], start=1):
            jpeg_bytes = io.BytesIO(jpeg_bytes.as_py())
            jpeg_images[i] = np.array(Image.open(jpeg_bytes))
        return jpeg_images

    elif isinstance(space, _FIXEDLIST_SPACES):
        # flatten() respects slices (e.g. the unpadded actions) but skips null rows.
        if (
            isinstance(values, pa.FixedSizeListArray)
            and len(values)
            and not values.null_count
        ):
            data = values.flatten().to_numpy(zero_copy_only=False, writable=True)
        else:
            data = np.stack(values.to_numpy(zero_copy_only=False))
        return data.reshape(-1, *space.shape)
    elif isinstance(space, gym.spaces.Discrete):
        return values.to_numpy()
    else:
        return values.to_pylist()


def _encode_info(info: dict):
    arrays, fields = [], []

    for key, values in info.items():
        if isinstance(values, dict):
            array = _encode_info(values)
            arrays.append(array)
            fields.append(pa.field(key, array.type))

        elif isinstance(values, tuple):
            array = _encode_info({str(i): v for i, v in enumerate(values)})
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
            array = pa.array(list(values))
            arrays.append(array)
            fields.append(pa.field(key, array.type))

    return pa.StructArray.from_arrays(arrays, fields=fields)


def _decode_info(values: pa.Array):
    nested_dict = {}
    for i, field in enumerate(values.type):
        if pa.types.is_struct(field.type):
            nested_dict[field.name] = _decode_info(values.field(i))
        else:
            value = np.stack(values.field(i).to_numpy(zero_copy_only=False))
            if field.metadata is not None and b"shape" in field.metadata:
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
