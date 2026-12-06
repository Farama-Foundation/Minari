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
            return None, 0, self.steps == 3, False, {}

        def render(self):
            return np.full((8, 8, 3), self.steps * 50, dtype=np.uint8)

        def close(self):
            self.closed = True

    class Episode:
        actions = (np.arange(4), np.arange(1, 5))

        def __len__(self):
            return len(self.actions[0])

    env = ReplayEnv()
    dataset = SimpleNamespace(
        recover_environment=lambda render_mode: env,
        iterate_episodes=lambda: iter([Episode()]),
        episode_indices=[0],
        storage=SimpleNamespace(
            get_episode_metadata=lambda indices: [
                {"seed": 0, "options": {"reset_option": True}}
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
    assert len(list(gif_tools.generate_gif.iio.imiter(gif_path))) == expected_frames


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
        return SimpleNamespace(ok=True, content=body)

    monkeypatch.setattr(gif_tools.requests, "get", get)
    gif_path = tmp_path / "example" / "replay-v0.gif"

    assert gif_tools._get_cached_gif("example/replay-v0", gif_path) is is_gif
    assert gif_path.is_file() is is_gif
    if is_gif:
        assert gif_path.read_bytes() == body
