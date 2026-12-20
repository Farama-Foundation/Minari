import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def gif_tools(monkeypatch):
    pytest.importorskip("absl")
    pytest.importorskip("imageio")
    pytest.importorskip("requests")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "docs" / "_scripts")
    )
    return importlib.import_module("gen_dataset_md")


# One reset frame and three steps: the second episode has no seed.
@pytest.mark.parametrize("max_frames, expected_frames", [(2, 2), (8, 4)])
def test_generate_gif_renders_up_to_frame_limit(
    gif_tools, monkeypatch, tmp_path, max_frames, expected_frames
):
    class ReplayEnv:
        closed = False
        steps = 0

        def reset(self, *, seed, options):
            assert seed == 0
            assert options == {"reset_option": True}

        def step(self, action):
            assert isinstance(action, tuple)
            assert action == (self.steps, self.steps + 1)
            self.steps += 1
            return None, 0, self.steps == 3, self.steps >= 2, {}

        def render(self):
            return np.full((480, 400, 3), self.steps * 50, dtype=np.uint8)

        def close(self):
            self.closed = True

    class Episode:
        actions = (np.arange(4), np.arange(1, 5))

        def __len__(self):
            return len(self.actions[0])

    env = ReplayEnv()
    dataset = SimpleNamespace(
        recover_environment=lambda render_mode: env,
        iterate_episodes=lambda: iter([Episode(), Episode()]),
        episode_indices=[0, 1],
        storage=SimpleNamespace(
            get_episode_metadata=lambda indices: [
                {"seed": 0, "options": {"reset_option": True}},
                {"options": {"reset_option": True}},
            ]
        ),
    )
    monkeypatch.setattr(
        gif_tools.minari, "load_dataset", lambda *args, **kwargs: dataset
    )

    gif_path = gif_tools.generate_gif.generate_gif(
        "example/replay-v0", tmp_path, num_frames=max_frames
    )

    assert env.closed
    assert Path(gif_path) == tmp_path / "example" / "replay-v0.gif"
    assert [file.name for file in Path(gif_path).parent.iterdir()] == ["replay-v0.gif"]
    frames = list(gif_tools.generate_gif.iio.imiter(gif_path))
    assert len(frames) == expected_frames
    assert frames[0].shape == (240, 200, 3)


def test_failed_write_leaves_no_gif(gif_tools, monkeypatch, tmp_path):
    def fail_midway(file, *args, **kwargs):
        Path(file).write_bytes(b"GIF89a")
        raise OSError("disk full")

    env = SimpleNamespace(
        reset=lambda **kwargs: None,
        render=lambda: np.zeros((8, 8, 3), dtype=np.uint8),
        close=lambda: None,
    )
    dataset = SimpleNamespace(
        recover_environment=lambda render_mode: env,
        iterate_episodes=lambda: iter([[]]),
        episode_indices=[0],
        storage=SimpleNamespace(get_episode_metadata=lambda indices: [{"seed": 0}]),
    )
    monkeypatch.setattr(
        gif_tools.minari, "load_dataset", lambda *args, **kwargs: dataset
    )
    monkeypatch.setattr(gif_tools.generate_gif.iio, "imwrite", fail_midway)

    with pytest.raises(OSError, match="disk full"):
        gif_tools.generate_gif.generate_gif("replay-v0", tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("is_gif", [False, True])
def test_cached_gif_requires_image_bytes(gif_tools, monkeypatch, tmp_path, is_gif):
    if is_gif:
        body = gif_tools.generate_gif.iio.imwrite(
            "<bytes>", np.zeros((8, 8, 3), dtype=np.uint8), extension=".gif"
        )
    else:
        body = b"<html></html>"

    def get(url, timeout):
        assert url.startswith("https://raw.githubusercontent.com/")
        assert url.endswith("/example/replay-v0.gif")
        assert timeout > 0
        return SimpleNamespace(ok=True, status_code=200, content=body)

    monkeypatch.setattr(gif_tools.requests, "get", get)
    monkeypatch.setattr(gif_tools, "DATASET_FOLDER", tmp_path)
    gif_path = tmp_path / "example" / "replay-v0.gif"

    if is_gif:
        assert gif_tools._get_cached_gif("example/replay-v0")
    else:
        with pytest.warns(UserWarning, match="Ignoring the cached gif"):
            assert not gif_tools._get_cached_gif("example/replay-v0")
    assert gif_path.is_file() is is_gif
    if is_gif:
        assert gif_path.read_bytes() == body
