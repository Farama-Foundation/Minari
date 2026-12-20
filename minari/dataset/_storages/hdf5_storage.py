from __future__ import annotations

import io
import pathlib
from collections import OrderedDict
from itertools import zip_longest
from typing import Dict, Iterable, List, Optional, Tuple, Union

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
    CAN_STORE_NONE = False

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
        elif self._jpeg_encoding and is_image_space(space):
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
        else:
            assert isinstance(hdf_ref, h5py.Dataset)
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
        total_steps = self.total_steps
        total_episodes = self.total_episodes
        new_episodes = []
        try:
            with h5py.File(self._file_path, "a", track_order=True) as file:
                for eps_buff in episodes:
                    episode_id = (
                        eps_buff.id if eps_buff.id is not None else total_episodes
                    )
                    assert (
                        episode_id <= total_episodes
                    ), "Invalid episode id; ids must be sequential."
                    episode_name = f"episode_{episode_id}"
                    if episode_id >= total_episodes and episode_name in file:
                        # This group is not in the totals, so it is left over from a
                        # failed write or a crash. The new episode must not be
                        # appended to it.
                        self._warn_leftover_episode(
                            episode_id, f"group '{episode_name}' of {self._file_path}"
                        )
                        del file[episode_name]
                    if episode_name not in file:
                        new_episodes.append(episode_name)
                    total_episodes = max(total_episodes, episode_id + 1)
                    self._write_episode(file, episode_name, episode_id, eps_buff)
                    total_steps += len(eps_buff.rewards)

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
            # Episodes that are not in the totals would be counted later, and the
            # next episode with the same id would be appended to them. This also
            # applies to a KeyboardInterrupt.
            try:
                self._remove_episodes(new_episodes)
            except Exception as cleanup_error:
                error.add_note(
                    f"Minari could not remove the incomplete episodes {new_episodes} "
                    f"from {self._file_path}: {cleanup_error}"
                )
            raise

    def _remove_episodes(self, episode_names: List[str]):
        if not episode_names:
            return
        with h5py.File(self._file_path, "a", track_order=True) as file:
            for episode_name in episode_names:
                if episode_name in file:
                    del file[episode_name]

    def _write_episode(
        self,
        file: h5py.File,
        episode_name: str,
        episode_id: int,
        eps_buff: EpisodeBuffer,
    ):
        episode_group = _get_from_h5py(file, episode_name)
        episode_group.attrs["id"] = episode_id
        if eps_buff.seed is not None:
            assert "seed" not in episode_group.attrs.keys()
            episode_group.attrs["seed"] = eps_buff.seed
        if eps_buff.options is not None:
            assert "options" not in episode_group.attrs.keys()
            flatten_option = flatten_dict(eps_buff.options, "options")
            episode_group.attrs.update(flatten_option)

        episode_steps = len(eps_buff.rewards)
        episode_group.attrs["total_steps"] = episode_steps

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
        _add_episode_to_group(dict_buffer, episode_group, spaces=spaces_map)


def _get_from_h5py(group: h5py.Group, name: str) -> h5py.Group:
    if name in group:
        subgroup = group.get(name)
        assert isinstance(subgroup, h5py.Group)
    else:
        subgroup = group.create_group(name)

    return subgroup


def _add_episode_to_group(
    episode_buffer: Dict,
    episode_group: h5py.Group,
    spaces: Optional[Dict[str, gym.Space]] = None,
):
    # TODO: simplify
    for key, data in episode_buffer.items():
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
            data = [encode_frame(f) for f in data]
            dt = None
            if any(f.shape != data[0].shape for f in data):
                dt = h5py.vlen_dtype(np.uint8)
            episode_group.create_dataset(key, data=data, dtype=dt, chunks=True)
        elif key in episode_group:
            dataset = episode_group[key]
            assert isinstance(dataset, h5py.Dataset)
            dataset.resize((dataset.shape[0] + len(data), *dataset.shape[1:]))
            dataset[-len(data) :] = data
        elif not isinstance(data, Iterable):
            if data is not None:
                episode_group.create_dataset(key, data=data)
        else:
            dtype = None
            if all(map(lambda elem: isinstance(elem, str), data)):
                dtype = h5py.string_dtype(encoding="utf-8")
            dshape = ()
            if hasattr(data[0], "shape"):
                dshape = data[0].shape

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
