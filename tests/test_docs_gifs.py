import importlib
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

import minari
from minari import DataCollector


@pytest.fixture
def gif_tools(monkeypatch):
    pytest.importorskip("absl")
    pytest.importorskip("imageio")
    pytest.importorskip("requests")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "docs" / "_scripts")
    )
    return importlib.import_module("gen_dataset_md")


class ReplayEnv(gym.Env):
    """Renders its state as a gray level, which depends on the seed and the actions."""

    action_space = spaces.Dict(
        {"a": spaces.Discrete(9), "b": spaces.Tuple((spaces.Discrete(9),))}
    )
    metadata = {"render_modes": ["rgb_array"]}
    # Added to the state at each step, to simulate another version of the simulator.
    drift = 0.0

    def __init__(self, render_mode=None, image_observation=False):
        self.render_mode = render_mode
        self.image_observation = image_observation
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Tuple((spaces.Box(0, 255, (1,), np.float64),)),
                "text": spaces.Text(10),
            }
        )
        if image_observation:
            self.observation_space = spaces.Box(0, 255, (32, 40, 3), np.uint8)

    def _observation(self):
        if self.image_observation:
            image = np.zeros((32, 40, 3), np.uint8)
            # A sharp edge, which JPEG doesn't store exactly.
            image[:, : int(self.state) % 40] = (250, 30, 60)
            return image
        return {"state": (np.array([self.state]),), "text": str(round(self.state))}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.state = float(self.np_random.integers(50)) + (options or {}).get("add", 0)
        return self._observation(), {}

    def step(self, action: dict):
        self.steps += 1
        self.state += 10 + action["a"] + 2 * action["b"][0] + self.drift
        return self._observation(), 0.0, self.steps == 4, False, {}

    def render(self):
        return np.full((480, 400, 3), round(self.state), np.uint8)


@pytest.fixture
def record(monkeypatch, tmp_path):
    """Record one episode per seed, and return the states of all of them."""
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path / "datasets"))
    env_id = "DocsGifReplay-v0"
    gym.register(env_id, entry_point=f"{__name__}:ReplayEnv")

    def _record(seeds, data_format="hdf5", **kwargs):
        states = []
        env = DataCollector(gym.make(env_id, **kwargs), data_format=data_format)
        replay_env = env.unwrapped
        assert isinstance(replay_env, ReplayEnv)
        for seed in seeds:
            env.reset(seed=seed, options={"add": 5})
            states.append(replay_env.state)
            for i in range(4):
                env.step({"a": i, "b": (i + 1,)})
                states.append(replay_env.state)
        env.create_dataset("example/replay-v0")
        env.close()
        return states

    yield _record
    gym.registry.pop(env_id)


@pytest.mark.parametrize("data_format", ["hdf5", "arrow"])
@pytest.mark.parametrize("image_observation", [False, True])
# Each episode has a reset frame and four steps.
@pytest.mark.parametrize("max_frames, expected_frames", [(7, 7), (99, 10)])
def test_generate_gif_replays_recording(
    gif_tools,
    record,
    tmp_path,
    data_format,
    image_observation,
    max_frames,
    expected_frames,
):
    states = record([0, 1], data_format, image_observation=image_observation)

    gif_path = gif_tools.generate_gif.generate_gif(
        "example/replay-v0", tmp_path, num_frames=max_frames, fps=4
    )

    assert Path(gif_path) == tmp_path / "example" / "replay-v0.gif"
    assert [file.name for file in Path(gif_path).parent.iterdir()] == ["replay-v0.gif"]
    iio = gif_tools.generate_gif.iio
    frames = list(iio.imiter(gif_path))
    assert frames[0].shape == (240, 200, 3)
    assert [frame[0, 0, 0] for frame in frames] == states[:expected_frames]
    assert iio.immeta(gif_path)["duration"] == 250


@pytest.fixture
def remove_seed(monkeypatch):
    """Hide the seed of an episode, as DataCollector always stores one."""

    def _remove_seed(episode_id):
        storage_type = type(minari.load_dataset("example/replay-v0").storage)
        get_episode_metadata = storage_type.get_episode_metadata

        def without_seed(self, episode_indices):
            for metadata in get_episode_metadata(self, episode_indices):
                if metadata["id"] == episode_id:
                    del metadata["seed"]
                yield metadata

        monkeypatch.setattr(storage_type, "get_episode_metadata", without_seed)

    return _remove_seed


def test_replay_stops_at_unseeded_episode(gif_tools, record, remove_seed, tmp_path):
    states = record([0, 1, 2])
    remove_seed(1)
    path = gif_tools.generate_gif.generate_gif("example/replay-v0", tmp_path)
    frames = gif_tools.generate_gif.iio.imiter(path)
    assert [frame[0, 0, 0] for frame in frames] == states[:5]


def test_unseeded_dataset_is_rejected(gif_tools, record, remove_seed, tmp_path):
    record([0, 1])
    remove_seed(0)
    with pytest.raises(ValueError, match="unknown seed"):
        gif_tools.generate_gif.generate_gif("example/replay-v0", tmp_path)


@pytest.mark.parametrize(
    "image_observation, drift, matching_frames",
    [
        (False, 0.01, 5),  # Never exceeds the tolerance.
        (False, 0.03, 4),  # Exceeds the tolerance at the last step.
        (False, 9.0, 1),
        (True, 0.0, 5),
        (True, 9.0, 1),
    ],
)
def test_gif_ends_where_replay_diverges(
    gif_tools,
    record,
    monkeypatch,
    tmp_path,
    capsys,
    image_observation,
    drift,
    matching_frames,
):
    states = record([0], image_observation=image_observation)
    monkeypatch.setattr(ReplayEnv, "drift", drift)
    # The states of this environment are large compared to the drift.
    monkeypatch.setattr(gif_tools.generate_gif, "REPLAY_RTOL", 0)

    def generate(fps):
        return gif_tools.generate_gif.generate_gif(
            "example/replay-v0", tmp_path, fps=fps
        )

    iio = gif_tools.generate_gif.iio
    if matching_frames == 5:
        # Without a divergence, a GIF can be shorter than a second.
        assert len(list(iio.imiter(generate(fps=30)))) == 5
        return

    with pytest.raises(gif_tools.generate_gif.ReplayDivergedError):
        generate(fps=matching_frames + 1)
    assert not (tmp_path / "example").exists()

    frames = iio.imread(generate(fps=matching_frames), index=None)
    assert [frame[0, 0, 0] for frame in frames] == states[:matching_frames]
    assert f"differs from the recording at step {matching_frames} of 4" in (
        capsys.readouterr().err
    )


def test_failed_write_leaves_no_gif(gif_tools, record, monkeypatch, tmp_path):
    def fail_midway(file, *args, **kwargs):
        Path(file).write_bytes(b"GIF89a")
        raise OSError("disk full")

    record([0])
    monkeypatch.setattr(gif_tools.generate_gif.iio, "imwrite", fail_midway)

    with pytest.raises(OSError, match="disk full"):
        gif_tools.generate_gif.generate_gif("example/replay-v0", tmp_path)
    assert list((tmp_path / "example").iterdir()) == []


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
    monkeypatch.setattr(gif_tools.generate_gif, "GIF_VERSION", b"minari-gif-version:1;")
    yield responses, paths
    server.shutdown()
    thread.join()
    server.server_close()


GIF = b"GIF89a-minari-gif-version:1;-content"
OUTDATED_GIF = b"GIF89a-minari-gif-version:0;-content"


@pytest.mark.parametrize(
    "responses, expected, warning",
    [
        ([(200, GIF)], True, None),
        ([(429, b""), (503, b""), (200, GIF)], True, None),
        ([(404, b"")], False, None),
        ([(200, OUTDATED_GIF)], False, None),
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


@pytest.mark.parametrize("content", [GIF, OUTDATED_GIF, None])
def test_checked_out_gif(gif_tools, monkeypatch, tmp_path, content):
    cache = tmp_path / "cache"
    output = tmp_path / "output"
    filename = "example/nested/replay-v0.gif"
    monkeypatch.setenv("MINARI_GIF_CACHE_DIR", str(cache))
    monkeypatch.setattr(gif_tools, "DATASET_FOLDER", output)
    monkeypatch.setattr(gif_tools.generate_gif, "GIF_VERSION", b"minari-gif-version:1;")
    monkeypatch.delattr(gif_tools.requests, "Session")

    with pytest.raises(RuntimeError, match="Missing GIF cache directory"):
        gif_tools._get_cached_gif("example/nested/replay-v0")

    (cache / filename).parent.mkdir(parents=True)
    if content is not None:
        (cache / filename).write_bytes(content)

    assert gif_tools._get_cached_gif("example/nested/replay-v0") is (content == GIF)
    if content == GIF:
        assert (output / filename).read_bytes() == GIF
    else:
        assert not (output / filename).exists()


def test_generated_gif_is_a_valid_cache_entry(gif_tools, gif_cache, record, tmp_path):
    record([0])
    path = gif_tools.generate_gif.generate_gif("example/replay-v0", tmp_path / "new")
    gif_cache[0].append((200, Path(path).read_bytes()))
    assert gif_tools._get_cached_gif("example/replay-v0") is True


def test_generate_gif_command(gif_tools, monkeypatch, tmp_path):
    """Run the command line of generate_gif.py, as the documentation build does."""
    script = gif_tools.generate_gif
    calls = []

    def run(command, env, timeout):
        python, path, *args = command
        assert (python, path) == ("venv-python", script.__file__)
        assert timeout == gif_tools.GIF_TIMEOUT_SECONDS
        datasets_path = Path(env["MINARI_DATASETS_PATH"])
        assert datasets_path.is_dir() and datasets_path != tmp_path / "local"
        calls.append(datasets_path)
        flag_values = script.flags.FlagValues()
        flag_values.append_flag_values(script.FLAGS)
        flag_values([path, *args])
        monkeypatch.setattr(script, "FLAGS", flag_values)
        script.main([path])

    def generate_gif(dataset_id, path, num_frames, fps, *, download):
        assert (dataset_id, path) == ("example/replay-v0", str(tmp_path))
        assert download

    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path / "local"))
    monkeypatch.setattr(gif_tools, "DATASET_FOLDER", tmp_path)
    monkeypatch.setattr(gif_tools.subprocess, "check_call", run)
    monkeypatch.setattr(script, "generate_gif", generate_gif)

    assert gif_tools._generate_gif("example/replay-v0", "venv-python") is True
    assert len(calls) == 1 and not calls[0].exists()


def test_failed_gif_command_is_not_fatal(gif_tools, monkeypatch):
    def fail(command, **kwargs):
        raise gif_tools.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(gif_tools.subprocess, "check_call", fail)
    with pytest.warns(UserWarning, match="Failed to generate gif for replay-v0"):
        assert gif_tools._generate_gif("replay-v0", "venv-python") is False


class SerialPool:
    def __init__(self, processes):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def starmap(self, func, args, chunksize):
        return [func(*arg) for arg in args]


@pytest.fixture
def run_main(gif_tools, monkeypatch, tmp_path):
    """Run main with the given cache statuses, and return the datasets to generate."""

    def _run_main(cache, max_new_gifs, no_env=()):
        remote_datasets = {
            id: {} if id in no_env else {"env_spec": "{}"} for id in cache
        }
        pages = {}

        def generate_page(dataset_id, metadata, new_gif):
            pages[dataset_id] = new_gif
            return cache[dataset_id] is True

        monkeypatch.setenv("TQDM_DISABLE", "1")  # Restored if main raises.
        monkeypatch.setattr(gif_tools, "DATASET_FOLDER", tmp_path)
        monkeypatch.setattr(
            gif_tools.minari,
            "list_remote_datasets",
            lambda latest_version: remote_datasets,
        )
        monkeypatch.setattr(gif_tools, "_get_cached_gif", cache.get)
        monkeypatch.setattr(gif_tools, "Pool", SerialPool)
        monkeypatch.setattr(gif_tools, "_generate_dataset_page", generate_page)
        try:
            gif_tools.main(max_new_gifs)
        except RuntimeError:
            assert not pages
            raise
        assert pages.keys() == cache.keys()
        return {id for id, new_gif in pages.items() if new_gif}

    return _run_main


@pytest.mark.parametrize("max_new_gifs, expected_new", [(0, 0), (1, 1), (9, 2)])
def test_new_gifs_are_limited_to_missing_ones(
    run_main, capsys, max_new_gifs, expected_new
):
    cache: dict[str, bool | None] = {f"cached-{i}-v0": True for i in range(6)}
    cache.update(
        {
            "unchecked-v0": None,
            "missing-a-v0": False,
            "missing-b-v0": False,
            "no-env-v0": False,
        }
    )

    selected = run_main(cache, max_new_gifs, no_env=["no-env-v0"])

    assert len(selected) == expected_new
    assert selected <= {"missing-a-v0", "missing-b-v0"}
    output = capsys.readouterr().out
    assert (
        "4 of 10 datasets have no GIF preview: "
        f"{expected_new} failed to generate, "
        f"{2 - expected_new} were left for later builds, "
        "1 could not be checked in the cache, 1 have no environment."
    ) in output
    assert "Unchecked GIFs: unchecked-v0" in output


def test_cache_outage_stops_the_build(run_main):
    # One failure in ten is accepted, see the test above.
    cache: dict[str, bool | None] = {f"cached-{i}-v0": True for i in range(8)}
    cache.update({"unchecked-a-v0": None, "unchecked-b-v0": None})
    with pytest.raises(RuntimeError, match="GIF cache for 2 of 10 datasets"):
        run_main(cache, 9)


@pytest.fixture
def generate_page(gif_tools, monkeypatch, tmp_path):
    """Generate the page of a dataset without installing its requirements."""

    def _generate_page(dataset_id, folder, new_gif, generated=False):
        def generate_gif(id, python_path):
            assert new_gif and id == dataset_id
            if generated:
                gif_path = folder / f"{id}.gif"
                gif_path.parent.mkdir(parents=True, exist_ok=True)
                gif_path.write_bytes(GIF)
            return generated

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(gif_tools, "DATASET_FOLDER", folder)
        monkeypatch.setattr(
            gif_tools.venv, "create", lambda name, with_pip: Path(name).mkdir()
        )
        monkeypatch.setattr(
            gif_tools.subprocess, "check_call", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(gif_tools, "_generate_gif", generate_gif)
        monkeypatch.setattr(gif_tools, "get_dataset_spec_dict", lambda metadata: {})
        has_gif = gif_tools._generate_dataset_page(dataset_id, {}, new_gif)
        return has_gif, (folder / f"{dataset_id}.md").read_text(encoding="utf-8")

    return _generate_page


@pytest.mark.parametrize("dataset_id", ["top-v0", "example/nested-v0"])
@pytest.mark.parametrize(
    "cached, new_gif, generated, expected",
    [
        (True, False, False, True),
        (False, False, False, False),
        (False, True, True, True),
        (False, True, False, False),
    ],
)
def test_page_embeds_available_gif(
    generate_page, tmp_path, dataset_id, cached, new_gif, generated, expected
):
    folder = tmp_path / "pages"
    if cached:
        gif_path = folder / f"{dataset_id}.gif"
        gif_path.parent.mkdir(parents=True)
        gif_path.write_bytes(GIF)

    has_gif, page = generate_page(dataset_id, folder, new_gif, generated)

    assert has_gif is expected
    assert (f"```{{image}} /datasets/{dataset_id}.gif\n" in page) is expected
    assert ("{image}" in page) is expected


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_sphinx_links_and_publishes_gifs(generate_page, tmp_path, builder):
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
        generate_page(dataset_id, src / "datasets", new_gif=True, generated=True)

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
