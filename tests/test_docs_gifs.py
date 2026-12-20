import importlib
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.registration import EnvSpec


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
    class ReplayEnv(gym.Env):
        spec = EnvSpec("Replay-v0")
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
        spec=SimpleNamespace(kwargs={}),
        unwrapped=None,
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


@pytest.mark.parametrize(
    "env_id, kwargs, camera",
    [
        ("Hopper-v5", {}, {"camera_name": "track"}),
        ("Hopper-v5", {"camera_id": 0}, {"camera_id": 0}),
        (
            "Hopper-v5",
            {"default_camera_config": {"distance": 9.0}},
            {"default_camera_config": {"distance": 9.0}},
        ),
        ("InvertedPendulum-v5", {}, {}),  # MuJoCo, without a "track" camera
        ("CartPole-v1", {}, {}),
    ],
)
def test_camera_follows_agent(gif_tools, env_id, kwargs, camera):
    if env_id != "CartPole-v1":
        pytest.importorskip("mujoco")
    dataset = SimpleNamespace(
        recover_environment=lambda **extra: gym.make(env_id, **kwargs, **extra)
    )

    env = gif_tools.generate_gif._recover_environment(dataset)

    assert env.spec.kwargs == {"render_mode": "rgb_array", **camera}
    env.close()


@pytest.fixture
def gif_cache(gif_tools, monkeypatch, tmp_path):
    """Serve the given (status, body) responses in order, and record the paths."""
    responses, paths = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            status, body = responses.pop(0)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(
        gif_tools, "GIF_CACHE_URL", f"http://127.0.0.1:{server.server_port}/datasets"
    )
    monkeypatch.setattr(
        gif_tools, "GIF_CACHE_RETRY", gif_tools.GIF_CACHE_RETRY.new(backoff_factor=0)
    )
    monkeypatch.setattr(gif_tools, "DATASET_FOLDER", tmp_path)
    yield responses, paths
    server.shutdown()
    thread.join()
    server.server_close()


GIF = b"GIF89a-content"


@pytest.mark.parametrize(
    "responses, expected, warning",
    [
        ([(200, GIF)], True, None),
        ([(429, b""), (503, b""), (200, GIF)], True, None),
        ([(404, b"")], False, None),
        ([(200, b"<html></html>")], False, "Ignoring the cached gif"),
        ([(503, b"")] * 4, None, "Failed to check the cached gif"),
        ([(403, b"")], None, "Failed to check the cached gif"),
    ],
)
def test_get_cached_gif(
    gif_tools, gif_cache, recwarn, tmp_path, responses, expected, warning
):
    pending, paths = gif_cache
    pending.extend(responses)

    assert gif_tools._get_cached_gif("example/replay-v0") is expected

    assert paths == ["/datasets/example/replay-v0.gif"] * len(responses)
    messages = [str(w.message) for w in recwarn if w.category is UserWarning]
    assert len(messages) == (warning is not None)
    assert all(warning in message for message in messages)
    gif_path = tmp_path / "example" / "replay-v0.gif"
    assert gif_path.is_file() is (expected is True)
    if expected:
        assert gif_path.read_bytes() == GIF


@pytest.mark.parametrize("max_new_gifs, expected_new", [(0, 0), (1, 1), (9, 2)])
def test_new_gifs_are_limited_to_missing_ones(
    gif_tools, monkeypatch, tmp_path, capsys, max_new_gifs, expected_new
):
    class SerialPool:
        def __init__(self, processes):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def starmap(self, func, args, chunksize):
            return [func(*arg) for arg in args]

    cache = {
        "cached-v0": True,
        "unchecked-v0": None,
        "missing-a-v0": False,
        "missing-b-v0": False,
        "no-env-v0": False,
    }
    remote_datasets = {id: {"env_spec": "{}"} for id in cache}
    remote_datasets["no-env-v0"] = {}
    new_gifs = {}

    def generate_page(dataset_id, metadata, new_gif):
        new_gifs[dataset_id] = new_gif
        return cache[dataset_id] is True

    monkeypatch.setattr(gif_tools, "DATASET_FOLDER", tmp_path)
    monkeypatch.setattr(
        gif_tools.minari, "list_remote_datasets", lambda latest_version: remote_datasets
    )
    monkeypatch.setattr(gif_tools, "_get_cached_gif", cache.get)
    monkeypatch.setattr(gif_tools, "Pool", SerialPool)
    monkeypatch.setattr(gif_tools, "_generate_dataset_page", generate_page)

    gif_tools.main(max_new_gifs)

    assert new_gifs.keys() == cache.keys()
    selected = {id for id, is_new in new_gifs.items() if is_new}
    assert len(selected) == expected_new
    assert selected <= {"missing-a-v0", "missing-b-v0"}
    output = capsys.readouterr().out
    assert (
        "4 of 5 datasets have no GIF preview: "
        f"{expected_new} failed to generate, "
        f"{2 - expected_new} were left for later builds, "
        "1 could not be checked in the cache, 1 have no environment."
    ) in output
    assert "Unchecked GIFs: unchecked-v0" in output


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_sphinx_links_and_publishes_gifs(tmp_path, builder):
    pytest.importorskip("myst_parser")
    pytest.importorskip("sphinx_gallery")
    build_main = pytest.importorskip("sphinx.cmd.build").build_main
    docs_conf = Path(__file__).resolve().parents[1] / "docs" / "conf.py"
    src, out = tmp_path / "src", tmp_path / "out"
    (src / "datasets" / "example").mkdir(parents=True)
    # Use the hooks of the real configuration, without its theme and extensions.
    (src / "conf.py").write_text(
        "import runpy\n"
        "extensions = ['myst_parser']\n"
        f"setup = runpy.run_path({str(docs_conf)!r})['setup']\n"
    )
    (src / "404.md").write_text("# Not found\n")
    (src / "index.md").write_text(
        "# Index\n\n```{toctree}\n404\ndatasets/top-v0\ndatasets/example/nested-v0\n```\n"
    )
    for dataset_id in ("top-v0", "example/nested-v0"):
        (src / "datasets" / f"{dataset_id}.gif").write_bytes(GIF)
        (src / "datasets" / f"{dataset_id}.md").write_text(
            f"# Dataset\n\n```{{image}} /datasets/{dataset_id}.gif\n```\n"
        )

    assert build_main(["-q", "-b", builder, str(src), str(out)]) == 0

    for dataset_id in ("top-v0", "example/nested-v0"):
        page = out / "datasets" / f"{dataset_id}.html"
        if builder == "dirhtml":
            page = out / "datasets" / dataset_id / "index.html"
        published = out / "datasets" / f"{dataset_id}.gif"
        assert published.read_bytes() == GIF
        match = re.search(r'<img[^>]*src="([^"]+)"', page.read_text(encoding="utf-8"))
        assert match is not None
        assert (page.parent / match[1]).resolve() == published.resolve()
    assert not (out / "_images").exists()
