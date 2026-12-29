import json
import shutil
import warnings
from collections.abc import Iterable
from pathlib import Path

import gymnasium as gym
import pytest
from huggingface_hub.errors import HfHubHTTPError

import minari
from minari import DataCollector, MinariDataset
from minari.dataset.minari_storage import MinariStorage
from minari.namespace import download_namespace_metadata
from minari.storage import hosting
from minari.storage.datasets_root_dir import get_dataset_path
from tests.common import (
    check_data_integrity,
    create_dummy_dataset_with_collecter_env_helper,
    get_latest_compatible_dataset_id,
    skip_if_error,
)


env_names = ["pen", "door", "hammer", "relocate"]


@pytest.mark.parametrize(
    "dataset_id",
    [
        get_latest_compatible_dataset_id(
            namespace=f"D4RL/{env_name}", dataset_name="human"
        )
        for env_name in env_names
    ],
)
@skip_if_error(HfHubHTTPError)
def test_download_dataset_from_farama_server(dataset_id: str):
    """Test downloading Minari datasets from remote server.

    Use 'human' adroit test since they are not excessively heavy.

    Args:
        dataset_id (str): name of the remote Minari dataset.
    """
    remote_datasets = minari.list_remote_datasets()
    assert dataset_id in remote_datasets

    minari.download_dataset(dataset_id, force_download=True)
    local_datasets = minari.list_local_datasets()
    assert dataset_id in local_datasets

    file_path = get_dataset_path(dataset_id)

    with pytest.warns(
        UserWarning,
        match=f"Skipping Download. Dataset {dataset_id} found locally at {file_path}, Use force_download=True to download the dataset again.\n",
    ):
        download_dataset_output = minari.download_dataset(dataset_id)

    assert download_dataset_output is None

    dataset = minari.load_dataset(dataset_id)
    assert isinstance(dataset, MinariDataset)

    check_data_integrity(dataset, list(dataset.episode_indices))

    minari.delete_dataset(dataset_id)
    local_datasets = minari.list_local_datasets()
    assert dataset_id not in local_datasets


@pytest.mark.parametrize(
    "dataset_id",
    [
        get_latest_compatible_dataset_id(
            namespace=f"D4RL/{env_name}", dataset_name="human"
        )
        for env_name in env_names
    ],
)
@skip_if_error(HfHubHTTPError)
def test_load_dataset_with_download(dataset_id: str):
    """Test load dataset with and without download."""
    with pytest.raises(FileNotFoundError):
        dataset = minari.load_dataset(dataset_id)

    dataset = minari.load_dataset(dataset_id, download=True)
    assert isinstance(dataset, MinariDataset)

    minari.delete_dataset(dataset_id)


@skip_if_error(HfHubHTTPError)
def test_download_error_messages(monkeypatch):
    # 1. Check if there are any remote versions of the dataset at all
    with pytest.raises(ValueError, match="Couldn't find any version for dataset"):
        minari.download_dataset("non-existent-dataset-v0")

    with pytest.raises(ValueError, match="Couldn't find any version for dataset"):
        minari.download_dataset("non-existent-dataset-v0", force_download=True)

    # 2. Check if there are any remote compatible versions with the local installed Minari version
    with monkeypatch.context() as mp:
        mp.setattr("minari.supported_dataset_versions", set())

        with pytest.raises(
            ValueError, match="Couldn't find any compatible version of dataset"
        ):
            minari.download_dataset("D4RL/door/human-v2")

        with pytest.warns(match="Couldn't find any compatible version of dataset"):
            minari.download_dataset("D4RL/door/human-v2", force_download=True)
        minari.delete_dataset("D4RL/door/human-v2")

    # 3. Check that the dataset version exists
    with pytest.raises(
        ValueError, match=r"doesn't exist in the remote Farama server\."
    ):
        minari.download_dataset("D4RL/door/human-v999")

    with pytest.raises(
        ValueError, match=r"doesn't exist in the remote Farama server\."
    ):
        minari.download_dataset("D4RL/door/human-v999", force_download=True)

    # 4. Check that the dataset version is compatible with the local installed Minari version
    def patch_get_remote_dataset(compatible_v: list[int], not_compatible_v: list[int]):
        compatible_metadata = {"minari_version": minari.__version__}
        not_compatible_metadata = {"minari_version": "not-compatible-version"}

        def patched_list_remote(*args, **kwargs):
            ds_list = {
                f"D4RL/door/human-v{v}": compatible_metadata for v in compatible_v
            }
            ds_list.update(
                {
                    f"D4RL/door/human-v{v}": not_compatible_metadata
                    for v in not_compatible_v
                }
            )
            return ds_list

        return patched_list_remote

    # Pretend that D4RL/door/human-v1 is compatible but D4RL/door/human-v2 is not
    with monkeypatch.context() as mp:
        mp.setattr(
            "minari.storage.hosting.list_remote_datasets",
            patch_get_remote_dataset([1], [2]),
        )

        with pytest.raises(
            ValueError,
            match="D4RL/door/human-v2, is not compatible with your local installed version of Minari",
        ):
            minari.download_dataset("D4RL/door/human-v2")

        with pytest.warns(
            match="will be FORCE download but you can download the latest compatible version of this dataset:"
        ):
            minari.download_dataset("D4RL/door/human-v2", force_download=True)
        minari.delete_dataset("D4RL/door/human-v2")

    # 5. Warning to recommend downloading the latest compatible version of the dataset
    # Pretend that D4RL/door/human-v3 exists and try to download D4RL/door/human-v2
    with monkeypatch.context() as mp:
        mp.setattr(
            "minari.storage.hosting.list_remote_datasets",
            patch_get_remote_dataset([2, 3], []),
        )

        with pytest.warns(
            match="We recommend you install a higher dataset version available and compatible"
        ):
            minari.download_dataset("D4RL/door/human-v2")
        minari.delete_dataset("D4RL/door/human-v2")

    # Skip datasets that exist locally
    latest_door_human_id = get_latest_compatible_dataset_id(
        namespace="D4RL/door", dataset_name="human"
    )
    minari.download_dataset(latest_door_human_id)

    with pytest.warns(
        match=f"Skipping Download. Dataset {latest_door_human_id} found locally at"
    ):
        minari.download_dataset(latest_door_human_id)

    minari.download_dataset(latest_door_human_id, force_download=True)
    minari.delete_dataset(latest_door_human_id)


class _LocalDirCloudStorage:
    """Fake remote serving datasets from a local directory, so no network is used."""

    def __init__(self, remote_dir: Path):
        self.remote_dir = remote_dir
        self.downloads: list[str] = []

    def list_datasets(self, prefix: str | None = None) -> Iterable[str]:
        for metadata_path in self.remote_dir.glob("**/data/metadata.json"):
            dataset_id = metadata_path.parent.parent.relative_to(self.remote_dir)
            dataset_id = dataset_id.as_posix()
            if prefix is None or dataset_id.startswith(prefix):
                yield dataset_id

    def get_dataset_metadata(self, dataset_id: str) -> dict:
        return MinariStorage.read_raw_metadata(self.remote_dir / dataset_id / "data")

    def download_dataset(self, dataset_id: str, path: Path) -> None:
        self.downloads.append(dataset_id)
        shutil.copytree(
            self.remote_dir / dataset_id, path / dataset_id, dirs_exist_ok=True
        )


@pytest.fixture
def partially_downloaded_dataset(monkeypatch, tmp_path):
    """Create a dataset, publish it on a fake remote and break the local copy."""
    dataset_id = "cartpole-partial-v0"
    num_episodes = 3
    env = DataCollector(gym.make("CartPole-v1"), data_format="hdf5")
    create_dummy_dataset_with_collecter_env_helper(
        dataset_id, env, num_episodes=num_episodes
    )
    env.close()

    remote_dir = tmp_path / "remote"
    shutil.copytree(get_dataset_path(dataset_id), remote_dir / dataset_id)
    remote = _LocalDirCloudStorage(remote_dir)
    monkeypatch.setattr(hosting, "get_cloud_storage", lambda **_: remote)

    return dataset_id, num_episodes, remote


@pytest.mark.parametrize(
    "missing_files",
    [["main_data.hdf5"], ["metadata.json"], ["main_data.hdf5", "metadata.json"]],
)
def test_load_dataset_recovers_from_partial_download(
    partially_downloaded_dataset, missing_files
):
    """`load_dataset(download=True)` downloads again an incomplete local dataset."""
    dataset_id, num_episodes, remote = partially_downloaded_dataset
    data_path = get_dataset_path(dataset_id) / "data"
    for file_name in missing_files:
        (data_path / file_name).unlink()

    with pytest.warns(UserWarning, match="could not be loaded"):
        dataset = minari.load_dataset(dataset_id, download=True)

    assert remote.downloads == [dataset_id]
    assert isinstance(dataset, MinariDataset)
    assert dataset.total_episodes == num_episodes


def test_load_dataset_incomplete_error_message(partially_downloaded_dataset):
    """Without download, the error explains how to recover an incomplete dataset."""
    dataset_id, _, remote = partially_downloaded_dataset
    (get_dataset_path(dataset_id) / "data" / "main_data.hdf5").unlink()

    with pytest.raises(ValueError, match="force_download=True") as exc_info:
        minari.load_dataset(dataset_id)

    assert "minari.delete_dataset" in str(exc_info.value)
    assert remote.downloads == []


def _set_minari_version(data_path: Path, version: str):
    metadata_path = data_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["minari_version"] = version
    metadata_path.write_text(json.dumps(metadata))


def test_load_dataset_recovers_from_truncated_metadata(partially_downloaded_dataset):
    """An unreadable `metadata.json` is treated as an incomplete download."""
    dataset_id, num_episodes, remote = partially_downloaded_dataset
    metadata_path = get_dataset_path(dataset_id) / "data" / "metadata.json"
    metadata_path.write_text(metadata_path.read_text()[:10])

    with pytest.warns(UserWarning, match="could not be loaded"):
        dataset = minari.load_dataset(dataset_id, download=True)

    assert remote.downloads == [dataset_id]
    assert dataset.total_episodes == num_episodes


@pytest.mark.parametrize("download", [True, False])
def test_load_dataset_unsupported_version_is_not_downloaded_again(
    partially_downloaded_dataset, download
):
    """A complete dataset with an unsupported Minari version raises the version error as is."""
    dataset_id, _, remote = partially_downloaded_dataset
    _set_minari_version(get_dataset_path(dataset_id) / "data", "0.1.0")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            ValueError, match="does not support the dataset"
        ) as exc_info:
            minari.load_dataset(dataset_id, download=download)

    assert "incomplete or corrupted" not in str(exc_info.value)
    assert remote.downloads == []


@pytest.mark.parametrize("remote_state", ["missing", "incompatible"])
def test_load_dataset_keeps_broken_copy_when_download_fails(
    partially_downloaded_dataset, remote_state
):
    """If the dataset cannot be downloaded again, the local copy is restored as it was."""
    dataset_id, _, remote = partially_downloaded_dataset
    remote_dataset_path = remote.remote_dir / dataset_id
    if remote_state == "missing":
        shutil.rmtree(remote_dataset_path)
    else:
        _set_minari_version(remote_dataset_path / "data", "0.1.0")

    dataset_path = get_dataset_path(dataset_id)
    (dataset_path / "data" / "main_data.hdf5").unlink()
    files_before = sorted(p.relative_to(dataset_path) for p in dataset_path.rglob("*"))

    with pytest.warns(UserWarning, match="could not be loaded"):
        with pytest.raises(ValueError, match="Couldn't find any"):
            minari.load_dataset(dataset_id, download=True)

    assert remote.downloads == []
    files_after = sorted(p.relative_to(dataset_path) for p in dataset_path.rglob("*"))
    assert files_after == files_before
    assert [p.name for p in dataset_path.parent.iterdir()] == [dataset_path.name]


class _NamespacedCloudStorage(_LocalDirCloudStorage):
    def list_namespaces(self) -> Iterable[str]:
        for path in self.remote_dir.glob("**/namespace_metadata.json"):
            yield path.parent.relative_to(self.remote_dir).as_posix()

    def download_namespace_metadata(self, namespace: str, path: Path) -> None:
        file_name = "namespace_metadata.json"
        shutil.copy(self.remote_dir / namespace / file_name, path / namespace)


@pytest.fixture
def fake_remotes(monkeypatch, tmp_path):
    """Serve `hf://user` and the default remote `hf://default` from local directories."""
    remotes = {}
    for name in ["hf://user", "hf://default"]:
        remote_dir = tmp_path / name.split("://")[1]
        remote_dir.mkdir()
        remotes[name] = _NamespacedCloudStorage(remote_dir)

    def get_cloud_storage(remote_path=None, token=None):
        return remotes[remote_path or "hf://default"]

    monkeypatch.setenv("MINARI_REMOTE", "hf://default")
    monkeypatch.setattr(hosting, "get_cloud_storage", get_cloud_storage)
    monkeypatch.setattr("minari.namespace.get_cloud_storage", get_cloud_storage)
    return remotes


def _publish(remote, dataset_id: str, hosted_id: str | None = None, **metadata):
    """Create a dataset and move it to the remote, under `hosted_id` if given."""
    env = DataCollector(gym.make("CartPole-v1"), data_format="hdf5")
    create_dummy_dataset_with_collecter_env_helper(dataset_id, env, num_episodes=2)
    env.close()

    hosted_path = remote.remote_dir / (hosted_id or dataset_id)
    shutil.copytree(get_dataset_path(dataset_id), hosted_path)
    minari.delete_dataset(dataset_id)
    metadata_path = hosted_path / "data" / "metadata.json"
    metadata_path.write_text(
        json.dumps({**json.loads(metadata_path.read_text()), **metadata})
    )
    for parent in hosted_path.relative_to(remote.remote_dir).parents:
        if parent != Path("."):
            (remote.remote_dir / parent / "namespace_metadata.json").write_text("{}")


def test_load_dataset_from_remote_path(fake_remotes):
    _publish(fake_remotes["hf://user"], "ns/cartpole-v0")
    remote_dataset_id = "hf://user/ns/cartpole-v0"

    with pytest.raises(FileNotFoundError, match="Use download=True"):
        minari.load_dataset(remote_dataset_id)

    assert minari.load_dataset(remote_dataset_id, download=True).total_episodes == 2
    # Now it is found locally, with or without the remote
    assert minari.load_dataset(remote_dataset_id).id == "ns/cartpole-v0"
    assert minari.load_dataset("ns/cartpole-v0").id == "ns/cartpole-v0"

    # A broken copy is downloaded again from the same remote
    (get_dataset_path("ns/cartpole-v0") / "data" / "main_data.hdf5").unlink()
    with pytest.raises(ValueError, match=f"download_dataset\\('{remote_dataset_id}'"):
        minari.load_dataset(remote_dataset_id)
    with pytest.warns(UserWarning, match="could not be loaded"):
        minari.load_dataset(remote_dataset_id, download=True)

    assert fake_remotes["hf://user"].downloads == ["ns/cartpole-v0"] * 2
    assert fake_remotes["hf://default"].downloads == []


def test_download_dataset_hosted_under_another_id(fake_remotes):
    """The namespace of a dataset can be different from the one it was created in."""
    hosted_id = "group/maze/expert-v1"
    _publish(fake_remotes["hf://user"], "maze/expert-v1", hosted_id)

    dataset = minari.load_dataset(f"hf://user/{hosted_id}", download=True)

    assert dataset.id == hosted_id
    assert list(minari.list_local_datasets()) == [hosted_id]


@pytest.mark.parametrize(
    "part_remotes, expected_remote",
    [
        (["hf://user"], "hf://user"),
        (["hf://default"], "hf://default"),
        (["hf://user", "hf://default"], "hf://user"),
    ],
)
def test_download_combined_dataset_from_remote_path(
    fake_remotes, part_remotes, expected_remote
):
    """Sub-datasets come from the remote of the combined dataset, or else the default one."""
    _publish(fake_remotes["hf://user"], "ns/all-v0", combined_datasets=["ns/part-v0"])
    for name in part_remotes:
        _publish(fake_remotes[name], "ns/part-v0")

    minari.download_dataset("hf://user/ns/all-v0")

    assert set(minari.list_local_datasets()) == {"ns/all-v0", "ns/part-v0"}
    for name, remote in fake_remotes.items():
        assert ("ns/part-v0" in remote.downloads) == (name == expected_remote)


def test_missing_namespace_error_names_the_remote(fake_remotes):
    with pytest.raises(ValueError, match="doesn't exist in the remote 'hf://user'"):
        download_namespace_metadata("ns", remote_path="hf://user")
    with pytest.raises(ValueError, match="doesn't exist in the remote 'hf://default'"):
        download_namespace_metadata("ns")


def test_upload_combined_dataset(fake_remotes, monkeypatch):
    """Hosted sub-datasets are not replaced, and missing namespaces are created."""
    remote = fake_remotes["hf://default"]
    uploads, namespaces = [], []
    monkeypatch.setattr(remote, "upload_dataset", uploads.append, raising=False)
    monkeypatch.setattr(remote, "upload_namespace", namespaces.append, raising=False)

    _publish(remote, "ns/hosted-v0")
    datasets = []
    for dataset_id in ["ns/hosted-v0", "other/local-v0"]:
        env = DataCollector(gym.make("CartPole-v1"), data_format="hdf5")
        datasets.append(
            create_dummy_dataset_with_collecter_env_helper(
                dataset_id, env, num_episodes=2
            )
        )
        env.close()
    minari.combine_datasets(datasets, "ns/all-v0")

    minari.upload_dataset("ns/all-v0", token="token")

    assert uploads == ["ns/all-v0", "other/local-v0"]
    assert namespaces == ["other"]
