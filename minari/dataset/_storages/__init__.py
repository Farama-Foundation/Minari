from collections.abc import Callable

from minari.dataset.minari_storage import MinariStorage


def get_arrow_storage() -> type[MinariStorage]:
    from .arrow_storage import ArrowStorage

    return ArrowStorage


def get_hdf5_storage() -> type[MinariStorage]:
    from .hdf5_storage import HDF5Storage

    return HDF5Storage


def get_parquet_storage() -> type[MinariStorage]:
    from .arrow_storage import ParquetStorage

    return ParquetStorage


_registry: dict[str, Callable[[], type[MinariStorage]]] = {
    "arrow": get_arrow_storage,
    "hdf5": get_hdf5_storage,
    "parquet": get_parquet_storage,
}


def get_minari_storage(storage_type: str) -> type[MinariStorage]:
    storage = _registry[storage_type]()
    assert storage_type == storage.FORMAT, (
        f"Storage type mismatch: {storage.FORMAT} != {storage_type}"
    )
    return storage


def get_storage_keys() -> list[str]:
    return list(_registry.keys())
