import os
from typing import Callable, Dict, Optional, Tuple, Type

from minari.storage.remotes.cloud_storage import CloudStorage


DEFAULT_REMOTE = "hf://farama-minari"


def get_gcps() -> Type[CloudStorage]:
    from .gcp import GCPStorage

    return GCPStorage


def get_hfs() -> Type[CloudStorage]:
    from .huggingface import HuggingFaceStorage

    return HuggingFaceStorage


_registry: Dict[str, Callable[[], Type[CloudStorage]]] = {
    "gcp": get_gcps,
    "hf": get_hfs,
}


def split_remote_path(dataset_id: str) -> Tuple[Optional[str], str]:
    """Split ``hf://user/namespace/name-v0`` into ``hf://user`` and ``namespace/name-v0``.

    The remote is None if ``dataset_id`` is a plain dataset id.
    """
    if "://" not in dataset_id:
        return None, dataset_id
    remote_type, path = dataset_id.split("://", maxsplit=1)
    remote_name, dataset_id = path.split("/", maxsplit=1)
    return f"{remote_type}://{remote_name}", dataset_id


def get_cloud_storage(
    remote_path: Optional[str] = None, token: Optional[str] = None
) -> CloudStorage:
    if remote_path is None:
        remote_path = os.getenv("MINARI_REMOTE", DEFAULT_REMOTE)
    cloud_type, name = remote_path.split("://", maxsplit=1)
    return _registry[cloud_type]()(name, token)
