import json
from dataclasses import replace
from unittest.mock import patch

import gymnasium as gym
import pytest

import minari
from minari.dataset.minari_storage import METADATA_FILE_NAME, MinariStorage
from minari.storage.datasets_root_dir import get_dataset_path
from minari.utils import get_env_spec_dict


DATASET_ID = "env-spec-v0"


@pytest.fixture
def metadata_path():
    path = get_dataset_path(DATASET_ID) / "data"
    path.parent.mkdir()
    storage = MinariStorage.new(path, env_spec=gym.spec("CartPole-v1"))
    storage.update_metadata(
        {"dataset_id": DATASET_ID, "minari_version": minari.__version__}
    )
    return path / METADATA_FILE_NAME


@pytest.mark.parametrize("missing", ["observation_space", "action_space"])
@pytest.mark.parametrize("download", [False, True])
def test_load_rejects_changed_entry_point(metadata_path, missing, download):
    metadata = json.loads(metadata_path.read_text())
    del metadata[missing]
    spec = json.loads(metadata["env_spec"])
    spec["entry_point"] = gym.spec("Pendulum-v1").entry_point
    metadata["env_spec"] = json.dumps(spec)
    metadata_path.write_text(json.dumps(metadata))

    with (
        patch("gymnasium.make") as make,
        patch("minari.storage.hosting.download_dataset") as fetch,
    ):
        with pytest.raises(ValueError, match="entry point"):
            minari.load_dataset(DATASET_ID, download=download)
        make.assert_not_called()
        fetch.assert_not_called()


@pytest.mark.parametrize("eval_env", [False, True])
@pytest.mark.parametrize(
    "changes, error",
    [
        ({"entry_point": "other:Env"}, "entry point"),
        ({"vector_entry_point": "other:VectorEnv"}, "vector entry point"),
        (
            {
                "additional_wrappers": [
                    {
                        "name": "OtherWrapper",
                        "entry_point": "other:Wrapper",
                        "kwargs": {},
                    }
                ]
            },
            "OtherWrapper",
        ),
        ({"id": "other:CartPole-v1"}, "not registered"),
    ],
)
def test_recovery_checks_selected_spec(metadata_path, eval_env, changes, error):
    metadata = json.loads(metadata_path.read_text())
    spec = json.loads(metadata["env_spec"])
    spec.update(changes)
    metadata["eval_env_spec" if eval_env else "env_spec"] = json.dumps(spec)
    metadata_path.write_text(json.dumps(metadata))

    with patch("gymnasium.make") as make:
        dataset = minari.load_dataset(DATASET_ID)
        with pytest.raises(ValueError, match=error):
            dataset.recover_environment(eval_env=eval_env)
        make.assert_not_called()


def test_display_skips_invalid_env():
    spec = replace(gym.spec("CartPole-v1"), entry_point="other:Env")
    with (
        patch("gymnasium.make") as make,
        pytest.warns(UserWarning, match="entry point"),
    ):
        info = get_env_spec_dict(spec)
    make.assert_not_called()
    assert info["ID"] == spec.id
    assert "Observation Space" not in info and "Action Space" not in info


def test_saved_kwargs_only_used_for_explicit_recovery(metadata_path):
    metadata = json.loads(metadata_path.read_text())
    spec = replace(
        gym.spec("CartPole-v1"),
        kwargs={"render_mode": "rgb_array"},
        max_episode_steps=17,
    )
    metadata["env_spec"] = spec.to_json()
    metadata_path.write_text(json.dumps(metadata))
    dataset = minari.load_dataset(DATASET_ID)
    with dataset.recover_environment(eval_env=True) as env:
        assert env.render_mode == "rgb_array"
        assert env.spec is not None
        assert env.spec.max_episode_steps == 17
    with dataset.recover_environment(render_mode=None) as env:
        assert env.render_mode is None

    del metadata["action_space"]
    metadata_path.write_text(json.dumps(metadata))
    with patch("gymnasium.make") as make:
        with pytest.raises(ValueError, match="kwargs"):
            minari.load_dataset(DATASET_ID)
        with pytest.warns(UserWarning, match="kwargs"):
            get_env_spec_dict(spec)
        make.assert_not_called()


def test_registered_wrapper(monkeypatch, metadata_path):
    wrapper = gym.wrappers.FlattenObservation.wrapper_spec()
    spec = replace(gym.spec("CartPole-v1"), additional_wrappers=(wrapper,))
    monkeypatch.setitem(gym.registry, spec.id, spec)
    metadata = json.loads(metadata_path.read_text())
    metadata["env_spec"] = spec.to_json()
    metadata_path.write_text(json.dumps(metadata))
    with minari.load_dataset(DATASET_ID).recover_environment() as env:
        assert isinstance(env, gym.wrappers.FlattenObservation)

    changed = replace(wrapper, kwargs={"extra": True})
    metadata["env_spec"] = replace(spec, additional_wrappers=(changed,)).to_json()
    metadata_path.write_text(json.dumps(metadata))
    with patch("gymnasium.make") as make:
        with pytest.raises(ValueError, match="FlattenObservation"):
            minari.load_dataset(DATASET_ID).recover_environment()
        make.assert_not_called()
