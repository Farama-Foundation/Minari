from __future__ import annotations

import io
import pathlib
from collections import OrderedDict
from itertools import zip_longest
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
from PIL import Image

from minari.data_collector import EpisodeBuffer
from minari.dataset.minari_storage import MinariStorage, is_image_space


try:
    import h5py
except ImportError:
    raise ImportError(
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
        self, metadatas: Iterable[Dict], episode_indices: Optional[Iterable] = None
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

    def get_episode_metadata(self, episode_indices: Iterable[int]) -> Iterable[Dict]:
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
        hdf_ref: Union[h5py.Group, h5py.Dataset, h5py.Datatype],
        space: gym.spaces.Space,
    ) -> Union[Dict, Tuple, List, np.ndarray]:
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
            result = {}
            for key in hdf_ref.keys():
                result[key] = self._decode_space(hdf_ref[key], space.spaces[key])
            return result
        elif isinstance(space, gym.spaces.Text):
            assert isinstance(hdf_ref, h5py.Dataset)
            result = map(lambda string: string.decode("utf-8"), hdf_ref[()])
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
                infos = None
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
                    assert (
                        episode_id <= total_episodes
                    ), "Invalid episode id; ids must be sequential."
                    dict_buffer = {
                        "observations": eps_buff.observations,
                        "actions": eps_buff.actions,
                        "rewards": eps_buff.rewards,
                        "terminations": eps_buff.terminations,
                        "truncations": eps_buff.truncations,
                        "infos": eps_buff.infos,
                    }
                    spaces_map = None
                    if self._jpeg_encoding:
                        spaces_map = {
                            "observations": self.observation_space,
                            "actions": self._action_space,
                        }
                    episode_group = _get_from_h5py(file, f"episode_{episode_id}")
                    if episode_id < total_episodes:
                        # Check everything first, so a rejected append changes nothing.
                        num_steps = len(eps_buff.rewards)
                        for key, value in dict_buffer.items():
                            stored = episode_group.get(key)
                            if key == "infos" and not value and not len(stored or ()):
                                continue  # Empty infos can be missing or an empty group.
                            space = spaces_map.get(key) if spaces_map else None
                            _check_append(key, value, stored, num_steps, space)
                        if eps_buff.seed is not None:
                            assert "seed" not in episode_group.attrs.keys()
                        if eps_buff.options is not None:
                            assert "options" not in episode_group.attrs.keys()

                    try:
                        episode_group.attrs["id"] = episode_id
                        if eps_buff.seed is not None:
                            episode_group.attrs["seed"] = eps_buff.seed
                        if eps_buff.options is not None:
                            flatten_option = flatten_dict(eps_buff.options, "options")
                            episode_group.attrs.update(flatten_option)

                        episode_steps = len(eps_buff.rewards)
                        episode_group.attrs["total_steps"] = (
                            int(episode_group.attrs.get("total_steps", 0))
                            + episode_steps
                        )
                        _add_episode_to_group(
                            dict_buffer, episode_group, spaces=spaces_map
                        )
                    except Exception:
                        # Don't leave a new episode half written.
                        if episode_id == total_episodes:
                            del file[f"episode_{episode_id}"]
                        raise
                    written_steps += episode_steps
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


def _get_from_h5py(group: h5py.Group, name: str) -> h5py.Group:
    if name in group:
        subgroup = group.get(name)
        assert isinstance(subgroup, h5py.Group)
    else:
        subgroup = group.create_group(name)

    return subgroup


def _check_append(name: str, data: Any, stored: Any, num_steps: int, space: Any = None):
    """Raise a ValueError if `data` can't be appended to `stored`.

    `space` is only needed for values that can be stored as JPEG images.
    """
    subspaces: Dict[str, gym.Space] = {}
    if isinstance(space, gym.spaces.Dict):
        subspaces = dict(space.spaces)
    elif isinstance(space, gym.spaces.Tuple):
        subspaces = {f"_index_{i}": sub for i, sub in enumerate(space.spaces)}

    if isinstance(data, tuple):
        data = {f"_index_{i}": value for i, value in enumerate(data)}
    elif isinstance(data, list) and data and isinstance(data[0], OrderedDict):
        data = {key: [entry[key] for entry in data] for key in data[0]}

    if isinstance(data, dict) or isinstance(stored, h5py.Group):
        if isinstance(data, dict):
            # None values are not stored.
            data = {key: value for key, value in data.items() if value is not None}
        if (
            not isinstance(data, dict)
            or not isinstance(stored, h5py.Group)
            or data.keys() != stored.keys()
        ):
            raise ValueError(f"Can't append {name}: the keys don't match the episode.")
        for key, value in data.items():
            _check_append(
                f"{name}/{key}", value, stored[key], num_steps, subspaces.get(key)
            )
        return

    values = np.asarray(data)
    if values.ndim == 0 or len(values) != num_steps:
        raise ValueError(f"Can't append {name}: expected one value per step.")
    if space is not None and is_image_space(space):
        # The stored frames are encoded, so compare with the space instead.
        same_type = values.dtype == space.dtype
        step_shape = space.shape
    else:
        same_type = _get_append_dtype(stored, values) is not None
        step_shape = stored.shape[1:]
    if not same_type or values.shape[1:] != step_shape:
        raise ValueError(
            f"Can't append {name}: the shape or type doesn't match the episode."
        )


def _get_append_dtype(stored: h5py.Dataset, values: np.ndarray) -> Optional[np.dtype]:
    """Get a dtype that holds the stored and the new values exactly, if there is one."""
    if stored.dtype.kind == "O":  # Strings of any length
        is_text = all(isinstance(value, str) for value in values.flat)
        return stored.dtype if is_text else None
    if values.dtype.kind in "OU" or (stored.dtype.kind == "S") != (
        values.dtype.kind == "S"
    ):
        return None
    if _can_hold(stored.dtype, values):
        return stored.dtype
    dtype = np.result_type(stored.dtype, values.dtype)
    if _can_hold(dtype, values) and _can_hold(dtype, stored[()]):
        return dtype
    return None


def _can_hold(dtype: np.dtype, values: np.ndarray) -> bool:
    """Check if `values` can be stored as `dtype` without changing them."""
    if values.dtype.kind in "iu" and dtype.kind in "iuf" and values.size > 0:
        if dtype.kind == "f":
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
    episode_buffer: Dict,
    episode_group: h5py.Group,
    spaces: Optional[Dict[str, gym.Space]] = None,
):
    # TODO: simplify
    for key, data in episode_buffer.items():
        if data is None:
            continue
        space = spaces.get(key) if spaces is not None else None
        if isinstance(data, dict):
            subspaces: Optional[Dict[str, gym.Space]] = None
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
        elif isinstance(data, List) and all(
            isinstance(entry, OrderedDict) for entry in data
        ):  # list of OrderedDict
            dict_data = {key: [entry[key] for entry in data] for key in data[0].keys()}
            episode_group_to_clear = _get_from_h5py(episode_group, key)
            _add_episode_to_group(dict_data, episode_group_to_clear)
        # leaf data
        elif isinstance(space, gym.Space) and is_image_space(space):
            frames = [encode_frame(f) for f in data]
            if key in episode_group:
                stored = episode_group[key]
                assert isinstance(stored, h5py.Dataset)
                # JPEG datasets have a fixed size, so replace instead of resize.
                frames = [*stored[()], *frames]
                del episode_group[key]
            dt = None
            if any(f.shape != frames[0].shape for f in frames):
                dt = h5py.vlen_dtype(np.uint8)
            episode_group.create_dataset(key, data=frames, dtype=dt, chunks=True)
        elif key in episode_group:
            dataset = episode_group[key]
            assert isinstance(dataset, h5py.Dataset)
            dtype = _get_append_dtype(dataset, np.asarray(data))
            if dtype is not None and dtype != dataset.dtype:
                # For example, integer rewards followed by float rewards.
                values = np.concatenate([dataset[()], data]).astype(dtype)
                maxshape = dataset.maxshape
                del episode_group[key]
                episode_group.create_dataset(
                    key, data=values, chunks=True, maxshape=maxshape
                )
            else:
                dataset.resize((dataset.shape[0] + len(data), *dataset.shape[1:]))
                dataset[-len(data) :] = data
        elif not isinstance(data, Iterable):
            episode_group.create_dataset(key, data=data)
        else:
            dtype = None
            if all(map(lambda elem: isinstance(elem, str), data)):
                dtype = h5py.string_dtype(encoding="utf-8")
            dshape = getattr(next(iter(data), None), "shape", ())

            episode_group.create_dataset(
                key, data=data, dtype=dtype, chunks=True, maxshape=(None, *dshape)
            )


def encode_frame(frame: np.ndarray) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG")
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8).flatten()


def _decode_info(info_group: h5py.Group) -> Dict:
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


def flatten_dict(d: Dict, parent_key: str) -> Dict:
    flatten_d = {}
    for k, v in d.items():
        new_key = f"{parent_key}/{k}"
        if isinstance(v, dict):
            flatten_d.update(flatten_dict(v, new_key))
        else:
            flatten_d[new_key] = v
    return flatten_d


def unflatten_dict(d: Dict) -> Dict:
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
