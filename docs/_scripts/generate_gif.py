import io
import os
import sys
from itertools import islice
from pathlib import Path

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
from absl import app, flags
from PIL import Image

import minari
from minari.dataset.minari_storage import is_image_space


# Dataset pages show the GIFs at this width.
GIF_WIDTH = 200
# Stored in each GIF. Change the number when GIFs published by earlier versions of this
# script must be replaced: the documentation build then treats them as missing.
GIF_VERSION = b"minari-gif-version:1;"
# Replays that reproduce a recording stay well within these tolerances, and the others
# drift further and further away after exceeding them.
REPLAY_ATOL = 0.1
REPLAY_RTOL = 0.05
# Out of 255. JPEG codecs can differ slightly between platforms.
REPLAY_JPEG_ATOL = 16

FLAGS = flags.FLAGS
flags.DEFINE_string("dataset_id", None, "Dataset ID")
flags.DEFINE_string("path", None, "Path to save the gif")
flags.DEFINE_integer("num_frames", 512, "Maximum GIF frames", lower_bound=1)
flags.DEFINE_integer("fps", 32, "Frames per second in the GIF", lower_bound=1)
flags.DEFINE_bool("download", False, "Download the dataset if needed")
flags.mark_flags_as_required(["dataset_id", "path"])


def _space_at(values, index):
    if isinstance(values, dict):
        return {k: _space_at(v, index) for k, v in values.items()}
    elif isinstance(values, tuple):
        return tuple(_space_at(v, index) for v in values)
    else:
        return values[index]


class ReplayDivergedError(RuntimeError):
    """The replay of an episode no longer matches its recording."""


def _matches_recording(space, recorded, replayed, jpeg_encoding):
    """Return whether an observation is the recorded one, up to small differences."""
    if isinstance(space, gym.spaces.Dict):
        return all(
            key in replayed
            and _matches_recording(
                subspace, recorded[key], replayed[key], jpeg_encoding
            )
            for key, subspace in space.spaces.items()
        )
    if isinstance(space, gym.spaces.Tuple):
        return len(recorded) == len(replayed) and all(
            _matches_recording(*values, jpeg_encoding)
            for values in zip(space.spaces, recorded, replayed, strict=False)
        )
    if isinstance(space, gym.spaces.Text):
        return recorded == replayed

    atol, rtol = REPLAY_ATOL, REPLAY_RTOL
    if jpeg_encoding and is_image_space(space):
        # The recorded image went through a lossy compression, so apply it here too.
        buffer = io.BytesIO()
        Image.fromarray(replayed).save(buffer, format="JPEG")
        replayed = Image.open(buffer)
        atol, rtol = REPLAY_JPEG_ATOL, 0
    recorded = np.asarray(recorded, dtype=np.float64)
    replayed = np.asarray(replayed, dtype=np.float64)
    return recorded.shape == replayed.shape and np.allclose(
        replayed, recorded, rtol=rtol, atol=atol, equal_nan=True
    )


def _recover_environment(dataset):
    """Recover the environment, with a camera that follows the agent if it has one.

    Gymnasium's MuJoCo environments render from a static camera by default, which
    the agent can walk away from, even if the model has a "track" camera.
    """
    env = dataset.recover_environment(render_mode="rgb_array")
    if {"camera_id", "camera_name", "default_camera_config"} & set(env.spec.kwargs):
        return env
    try:
        env.unwrapped.model.camera("track")
    except (AttributeError, KeyError):
        # Not a MuJoCo environment, or its model has no such camera.
        return env
    env.close()
    return dataset.recover_environment(render_mode="rgb_array", camera_name="track")


def _render(env):
    """Render a frame, shrunk to GIF_WIDTH if it is wider."""
    frame = Image.fromarray(env.render())
    if frame.width > GIF_WIDTH:
        height = max(1, round(frame.height * GIF_WIDTH / frame.width))
        frame = frame.resize((GIF_WIDTH, height), Image.Resampling.LANCZOS)
    return np.asarray(frame)


def _replay(dataset, env):
    """Yield a frame for each recorded observation that the environment reproduces.

    Stops at the first episode without a stored seed, as its initial state is unknown.
    Raises ReplayDivergedError at the first observation that differs from the recording.
    """
    metadatas = dataset.storage.get_episode_metadata(dataset.episode_indices)
    for i, (episode, metadata) in enumerate(
        zip(dataset.iterate_episodes(), metadatas, strict=False)
    ):
        seed = metadata.get("seed")
        if seed is None:
            if i == 0:
                raise ValueError("Cannot reproduce episodes with unknown seed.")
            return

        observation, _ = env.reset(seed=seed, options=metadata.get("options"))
        terminated = False
        for step_id in range(len(episode) + 1):
            if step_id > 0:
                action = _space_at(episode.actions, step_id - 1)
                observation, _, terminated, _, _ = env.step(action)
            if not _matches_recording(
                dataset.observation_space,
                _space_at(episode.observations, step_id),
                observation,
                dataset.storage.jpeg_encoding,
            ):
                raise ReplayDivergedError(
                    f"The replay of episode {episode.id} differs from the recording "
                    f"at step {step_id} of {len(episode)}"
                )
            yield _render(env)
            # Recordings can be longer than the environment's time limit, so
            # truncation doesn't end the replay.
            if terminated:
                break


def generate_gif(dataset_id, path, num_frames=512, fps=32, *, download=False):
    """Replay recorded episodes in their original environment, up to num_frames.

    The GIF ends where the replay stops matching the recording. If that leaves less than
    a second to show, ReplayDivergedError is raised instead.
    """
    if num_frames < 1 or fps < 1:
        raise ValueError("num_frames and fps must be positive.")

    dataset = minari.load_dataset(dataset_id, download=download)
    env = _recover_environment(dataset)
    images = []

    try:
        # extend() keeps the frames yielded before a ReplayDivergedError
        images.extend(islice(_replay(dataset, env), num_frames))
    except ReplayDivergedError as e:
        if len(images) < fps:
            raise
        print(f"{dataset_id}: {e}. Keeping {len(images)} frames.", file=sys.stderr)
    finally:
        env.close()

    if not images:
        raise ValueError("The dataset has no episodes to render.")

    gif_file = Path(path) / f"{dataset_id}.gif"
    gif_file.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted write must not leave a partial GIF to be published and cached.
    partial_file = gif_file.with_name(f"{gif_file.name}.part")
    try:
        iio.imwrite(
            partial_file,
            images,
            extension=".gif",
            duration=round(1000 / fps),
            loop=0,
            comment=GIF_VERSION,
        )
        os.replace(partial_file, gif_file)
    finally:
        partial_file.unlink(missing_ok=True)
    return str(gif_file)


def main(argv):
    del argv
    generate_gif(
        FLAGS.dataset_id,
        FLAGS.path,
        FLAGS.num_frames,
        FLAGS.fps,
        download=FLAGS.download,
    )


if __name__ == "__main__":
    app.run(main)
