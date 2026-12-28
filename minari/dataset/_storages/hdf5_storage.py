from __future__ import annotations

import io
import pathlib
from collections import OrderedDict
from collections.abc import Iterable
from itertools import zip_longest
from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image

from minari.data_collector import EpisodeBuffer
from minari.dataset.minari_storage import MinariStorage, is_image_space


try:
    import h5py
except ImportError:
    raise ImportError(  # noqa: B904
        'h5py is not installed. Please install it using `pip install "minari[hdf5]"`'
    )

_MAIN_FILE_NAME = "main_data.hdf5"


class HDF5Storage(MinariStorage):
    FORMAT = "hdf5"

    def __init__(
        self,
        data_path: pathlib.Path,
        observation_space: gym.Space,
        action_space: gym.Space,
        jpeg_encoding: bool = True,
    ):
        super().__init__(data_path, observation_space, action_space, jpeg_encoding)
        file_path = self.data_path.joinpath(_MAIN_FILE_NAME)
        if not file_path.exists():
            raise ValueError(f"No data found in data path {self.data_path}")
        self._file_path = file_path

    @classmethod
    def _create(
        cls,
        data_path: pathlib.Path,
        observation_space: gym.Space,
        action_space: gym.Space,
        jpeg_encoding: bool = True,
    ) -> MinariStorage:
        data_path.joinpath(_MAIN_FILE_NAME).touch(exist_ok=False)
        obj = cls(data_path, observation_space, action_space, jpeg_encoding)
        return obj

    def update_episode_metadata(
        self, metadatas: Iterable[dict], episode_indices: Iterable | None = None
    ):
        if episode_indices is None:
            episode_indices = range(self.total_episodes)

        sentinel = object()
        with h5py.File(self._file_path, "a") as file:
            for metadata, episode_id in zip_longest(
                metadatas, episode_indices, fillvalue=sentinel
            ):
                if sentinel in (metadata, episode_id):
                    raise ValueError(
                        "Metadatas and episode_indices have different lengths"
                    )

                assert isinstance(metadata, dict)
                ep_group = file[f"episode_{episode_id}"]
                ep_group.attrs.update(metadata)

        self.update_metadata({"dataset_size": self.get_size()})

    def get_episode_metadata(self, episode_indices: Iterable[int]) -> Iterable[dict]:
        with h5py.File(self._file_path, "r") as file:
            for ep_idx in episode_indices:
                ep_group = file[f"episode_{ep_idx}"]
                assert isinstance(ep_group, h5py.Group)
                metadata: dict = dict(ep_group.attrs)
                metadata = unflatten_dict(metadata)
                if metadata.get("seed") is not None:
                    metadata["seed"] = int(metadata["seed"])

                yield metadata

    def _decode_space(
        self,
        hdf_ref: h5py.Group | h5py.Dataset | h5py.Datatype,
        space: gym.spaces.Space,
    ) -> dict | tuple | list | np.ndarray:
        assert not isinstance(hdf_ref, h5py.Datatype)

        if isinstance(space, gym.spaces.Tuple):
            assert isinstance(hdf_ref, h5py.Group)
            result = []
            for i in range(len(hdf_ref.keys())):
                result.append(
                    self._decode_space(hdf_ref[f"_index_{i}"], space.spaces[i])
                )
            return tuple(result)
        elif isinstance(space, gym.spaces.Dict):
            assert isinstance(hdf_ref, h5py.Group)
            stored_keys = set(hdf_ref.keys())
            space_keys = set(space.spaces.keys())
            if stored_keys != space_keys:
                raise ValueError(
                    f"The fields stored at {hdf_ref.name} do not match the Dict space: "
                    f"missing {sorted(space_keys - stored_keys)}, "
                    f"unexpected {sorted(stored_keys - space_keys)}"
                )
            result = {}
            for key, subspace in space.spaces.items():
                result[key] = self._decode_space(hdf_ref[key], subspace)
            return result
        elif isinstance(space, gym.spaces.Text):
            assert isinstance(hdf_ref, h5py.Dataset)
            result = (string.decode("utf-8") for string in hdf_ref[()])
            return list(result)

        assert isinstance(hdf_ref, h5py.Dataset)
        jpeg_encoding = self._read_jpeg_encoding
        if jpeg_encoding is None:
            # JPEG frames are variable-length byte vectors or a byte matrix
            # when all lengths match. Raw frames retain both spatial axes.
            jpeg_encoding = (
                hdf_ref.ndim == 1 and h5py.check_vlen_dtype(hdf_ref.dtype) == np.uint8
            ) or (hdf_ref.ndim == 2 and hdf_ref.dtype == np.uint8)

        if jpeg_encoding and is_image_space(space):
            jpeg_bytes_list = hdf_ref[()]
            first_image = np.array(
                Image.open(io.BytesIO(jpeg_bytes_list[0])), dtype=np.uint8
            )
            jpeg_images = np.empty(
                (len(jpeg_bytes_list),) + first_image.shape, dtype=np.uint8
            )
            jpeg_images[0] = first_image
            for i, jpeg_bytes in enumerate(jpeg_bytes_list[1:], start=1):
                image = Image.open(io.BytesIO(jpeg_bytes))
                jpeg_images[i] = np.array(image, dtype=np.uint8)
            return jpeg_images
        return hdf_ref[()]

    def get_episodes(self, episode_indices: Iterable[int]) -> Iterable[dict]:
        with h5py.File(self._file_path, "r") as file:
            for ep_idx in episode_indices:
                ep_group = file[f"episode_{ep_idx}"]
                assert isinstance(ep_group, h5py.Group)
                infos = {}
                if "infos" in ep_group:
                    info_group = ep_group["infos"]
                    assert isinstance(info_group, h5py.Group)
                    infos = _decode_info(info_group)

                ep_dict = {
                    "id": ep_idx,
                    "observations": self._decode_space(
                        ep_group["observations"], self.observation_space
                    ),
                    "actions": self._decode_space(
                        ep_group["actions"], self.action_space
                    ),
                    "infos": infos,
                }
                for key in {"rewards", "terminations", "truncations"}:
                    group_value = ep_group[key]
                    assert isinstance(group_value, h5py.Dataset)
                    ep_dict[key] = group_value[:]

                yield ep_dict

    def update_episodes(self, episodes: Iterable[EpisodeBuffer]):
        written_steps = 0
        written_episodes = self.total_episodes
        try:
            with h5py.File(self._file_path, "a", track_order=True) as file:
                for eps_buff in episodes:
                    total_episodes = len(file.keys())
                    episode_id = (
                        eps_buff.id if eps_buff.id is not None else total_episodes
                    )
                    assert episode_id <= total_episodes, (
                        "Invalid episode id; ids must be sequential."
                    )
                    if episode_id < total_episodes:
                        stored = file[f"episode_{episode_id}"]
                        assert isinstance(stored, h5py.Group)
                        self._append_episode(eps_buff, stored)
                    else:
                        try:
                            episode_group = file.create_group(f"episode_{episode_id}")
                            self._write_episode(eps_buff, episode_group)
                            episode_group.attrs["id"] = episode_id
                        except Exception:
                            # Don't leave a new episode half written.
                            del file[f"episode_{episode_id}"]
                            raise
                    written_steps += len(eps_buff.rewards)
                    written_episodes = len(file.keys())
        finally:
            # If an episode is rejected, still count the ones written before it.
            self.update_metadata(
                {
                    "total_steps": self.total_steps + written_steps,
                    "total_episodes": written_episodes,
                    "dataset_size": self.get_size(),
                }
            )

    def _write_episode(self, eps_buff: EpisodeBuffer, episode_group: h5py.Group):
        if eps_buff.seed is not None:
            episode_group.attrs["seed"] = eps_buff.seed
        if eps_buff.options is not None:
            episode_group.attrs.update(flatten_dict(eps_buff.options, "options"))
        episode_group.attrs["total_steps"] = len(eps_buff.rewards)

        dict_buffer = {
            "observations": eps_buff.observations,
            "actions": eps_buff.actions,
            "rewards": eps_buff.rewards,
            "terminations": eps_buff.terminations,
            "truncations": eps_buff.truncations,
            "infos": eps_buff.infos,
        }
        _add_episode_to_group(dict_buffer, episode_group, spaces=self._image_spaces())

    def _append_episode(self, eps_buff: EpisodeBuffer, stored: h5py.Group):
        # Write the new steps to a file in memory first. If they can't be encoded or
        # don't fit the stored episode, this raises before the episode is changed.
        with h5py.File(io.BytesIO(), "w") as staged:
            self._write_episode(eps_buff, staged)
            _check_reset_metadata(staged, stored)

            num_steps = len(eps_buff.rewards)
            keys = ["observations", "actions", "rewards", "terminations", "truncations"]
            # Empty infos can be missing or an empty group.
            if len(staged.get("infos", ())) or len(stored.get("infos", ())):
                keys.append("infos")
            for key in keys:
                _check_append(key, staged.get(key), stored.get(key), num_steps)

            _append_group(staged, stored)
            for name, value in staged.attrs.items():
                if name == "total_steps":
                    value = int(stored.attrs[name]) + num_steps
                stored.attrs[name] = value

    def _image_spaces(self) -> dict[str, gym.Space] | None:
        if not self._jpeg_encoding:
            return None
        return {"observations": self.observation_space, "actions": self._action_space}


def _get_from_h5py(group: h5py.Group, name: str) -> h5py.Group:
    if name in group:
        subgroup = group.get(name)
        assert isinstance(subgroup, h5py.Group)
    else:
        subgroup = group.create_group(name)

    return subgroup


def _check_reset_metadata(staged: h5py.Group, stored: h5py.Group):
    """Raise a ValueError if the seed or options differ from the stored ones."""
    for name in ("seed", "options"):
        new, old = (
            {k: v for k, v in group.attrs.items() if k.split("/")[0] == name}
            for group in (staged, stored)
        )
        if (
            new
            and old
            and (
                new.keys() != old.keys()
                or not all(np.array_equal(new[k], old[k]) for k in new)
            )
        ):
            raise ValueError(f"Can't append: the {name} doesn't match the episode.")


def _append_group(staged: h5py.Group, stored: h5py.Group):
    """Append the datasets of `staged`, which passed `_check_append`, to `stored`."""
    for key, new in staged.items():
        if isinstance(new, h5py.Group):
            if len(new) > 0:
                _append_group(new, stored[key])
            continue

        old = stored[key]
        if _is_jpeg_dataset(old):
            # JPEG frames have a fixed size, so replace instead of resize.
            frames = [*old[()], *new[()]]
            del stored[key]
            _create_jpeg_dataset(stored, key, frames)
            continue

        dtype = _get_append_dtype(new, old)
        values = new[()].astype(dtype)
        if dtype != old.dtype:
            # For example, integer rewards followed by float rewards.
            values = np.concatenate([old[()].astype(dtype), values])
            maxshape = old.maxshape
            del stored[key]
            stored.create_dataset(key, data=values, chunks=True, maxshape=maxshape)
        else:
            old.resize((len(old) + len(values), *old.shape[1:]))
            old[len(old) - len(values) :] = values


def _is_jpeg_dataset(dataset: h5py.Dataset) -> bool:
    # All the other datasets can be resized.
    return dataset.ndim > 0 and dataset.maxshape[0] is not None


def _create_jpeg_dataset(group: h5py.Group, key: str, frames: list[np.ndarray]):
    dt = None
    if any(f.shape != frames[0].shape for f in frames):
        dt = h5py.vlen_dtype(np.uint8)
    group.create_dataset(key, data=frames, dtype=dt, chunks=True)


def _check_append(name: str, new: Any, old: Any, num_steps: int):
    """Raise a ValueError if the staged `new` can't be appended to the stored `old`."""
    if isinstance(new, h5py.Group) and isinstance(old, h5py.Group):
        if new.keys() != old.keys():
            raise ValueError(f"Can't append {name}: the keys don't match the episode.")
        for key in new:
            _check_append(f"{name}/{key}", new[key], old[key], num_steps)
        return

    if not isinstance(new, h5py.Dataset) or not isinstance(old, h5py.Dataset):
        raise ValueError(f"Can't append {name}: the keys don't match the episode.")
    if new.ndim == 0 or old.ndim == 0 or len(new) != num_steps:
        raise ValueError(f"Can't append {name}: expected one value per step.")

    if _is_jpeg_dataset(new) or _is_jpeg_dataset(old):
        matches = _is_jpeg_dataset(new) and _is_jpeg_dataset(old)
        if matches:
            formats = {_get_frame_format(frame) for frame in [old[0], *new[()]]}
            matches = len(formats) == 1
    else:
        matches = (
            new.shape[1:] == old.shape[1:] and _get_append_dtype(new, old) is not None
        )
    if not matches:
        raise ValueError(
            f"Can't append {name}: the shape or type doesn't match the episode."
        )


def _get_frame_format(frame: np.ndarray) -> tuple[Any, str]:
    image = Image.open(io.BytesIO(frame))
    return image.size, image.mode


def _get_append_dtype(new: h5py.Dataset, old: h5py.Dataset) -> np.dtype | None:
    """Get a dtype that holds the values of both exactly, if there is one."""
    if new.dtype.kind in "OS" or old.dtype.kind in "OS":
        if new.dtype.kind == old.dtype.kind == "S":
            return np.promote_types(new.dtype, old.dtype)
        same = h5py.check_string_dtype(new.dtype) == h5py.check_string_dtype(old.dtype)
        return old.dtype if same else None
    if _can_hold(old.dtype, new[()]):
        return old.dtype
    dtype = np.promote_types(new.dtype, old.dtype)
    if _can_hold(dtype, new[()]) and _can_hold(dtype, old[()]):
        return dtype
    return None


def _can_hold(dtype: np.dtype, values: np.ndarray) -> bool:
    """Check if `values` can be stored as `dtype` without changing them."""
    if values.dtype.kind in "iu" and dtype.kind in "iufc" and values.size > 0:
        if dtype.kind in "fc":
            # Larger integers are rounded.
            high = 2 ** (np.finfo(dtype).nmant + 1)
            low = -high
        else:
            low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        return low <= int(values.min()) and int(values.max()) <= high
    if values.dtype.kind == "f" and dtype.kind == "f":
        with np.errstate(over="ignore"):
            return np.array_equal(values.astype(dtype), values, equal_nan=True)
    return np.can_cast(values.dtype, dtype)


def _add_episode_to_group(
    episode_buffer: dict,
    episode_group: h5py.Group,
    spaces: dict[str, gym.Space] | None = None,
):
    # TODO: simplify
    for key, data in episode_buffer.items():
        if data is None:
            continue
        space = spaces.get(key) if spaces is not None else None
        if isinstance(data, dict):
            subspaces: dict[str, gym.Space] | None = None
            if space is not None:
                assert isinstance(space, gym.spaces.Dict)
                subspaces = dict(space.spaces)
            episode_group_to_clear = _get_from_h5py(episode_group, key)
            _add_episode_to_group(data, episode_group_to_clear, subspaces)
        elif isinstance(data, tuple):
            dict_data = {f"_index_{i}": subdata for i, subdata in enumerate(data)}
            subspaces = None
            if space is not None:
                assert isinstance(space, gym.spaces.Tuple)
                subspaces = {
                    f"_index_{i}": subspace for i, subspace in enumerate(space.spaces)
                }
            episode_group_to_clear = _get_from_h5py(episode_group, key)
            _add_episode_to_group(dict_data, episode_group_to_clear, subspaces)
        elif isinstance(data, list) and all(
            isinstance(entry, OrderedDict) for entry in data
        ):  # list of OrderedDict
            dict_data = {key: [entry[key] for entry in data] for key in data[0].keys()}
            episode_group_to_clear = _get_from_h5py(episode_group, key)
            _add_episode_to_group(dict_data, episode_group_to_clear)
        # leaf data
        elif isinstance(space, gym.Space) and is_image_space(space):
            _create_jpeg_dataset(episode_group, key, [encode_frame(f) for f in data])
        elif not isinstance(data, Iterable):
            episode_group.create_dataset(key, data=data)
        else:
            dtype = None
            if all(isinstance(elem, str) for elem in data):
                dtype = h5py.string_dtype(encoding="utf-8")
            dshape = getattr(next(iter(data), None), "shape", ())

            episode_group.create_dataset(
                key, data=data, dtype=dtype, chunks=True, maxshape=(None, *dshape)
            )


def encode_frame(frame: np.ndarray) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG")
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8).flatten()


def _decode_info(info_group: h5py.Group) -> dict:
    result = {}
    for key, value in info_group.items():
        if isinstance(value, h5py.Group):
            result[key] = _decode_info(value)
        elif isinstance(value, h5py.Dataset):
            # str is stored as UTF-8; bytes are stored as ASCII and must stay bytes
            string_info = h5py.check_string_dtype(value.dtype)
            if string_info is not None and string_info.encoding == "utf-8":
                result[key] = value.asstr()[()]
            else:
                result[key] = value[()]
        else:
            raise ValueError(
                "Infos are in an unsupported format; see Minari documentation for supported formats."
            )
    return result


def flatten_dict(d: dict, parent_key: str) -> dict:
    flatten_d = {}
    for k, v in d.items():
        new_key = f"{parent_key}/{k}"
        if isinstance(v, dict):
            flatten_d.update(flatten_dict(v, new_key))
        else:
            flatten_d[new_key] = v
    return flatten_d


def unflatten_dict(d: dict) -> dict:
    result = {}
    for k, v in d.items():
        keys = k.split("/")
        current = result
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[keys[-1]] = v
    return result
