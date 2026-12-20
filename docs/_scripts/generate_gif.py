import os
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from absl import app, flags
from PIL import Image

import minari


# Dataset pages show the GIFs at this width.
GIF_WIDTH = 200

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


def generate_gif(dataset_id, path, num_frames=512, fps=32, *, download=False):
    """Replay recorded episodes in their original environment, up to num_frames.

    Stops at the first episode without a stored seed, as its initial state is unknown.
    """
    if num_frames < 1 or fps < 1:
        raise ValueError("num_frames and fps must be positive.")

    dataset = minari.load_dataset(dataset_id, download=download)
    env = _recover_environment(dataset)
    images = []

    try:
        metadatas = dataset.storage.get_episode_metadata(dataset.episode_indices)
        for episode, episode_metadata in zip(dataset.iterate_episodes(), metadatas):
            seed = episode_metadata.get("seed")
            if seed is None:
                if images:
                    break
                raise ValueError("Cannot reproduce episodes with unknown seed.")

            env.reset(seed=seed, options=episode_metadata.get("options"))
            images.append(_render(env))
            for step_id in range(min(len(episode), num_frames - len(images))):
                action = _space_at(episode.actions, step_id)
                _, _, terminated, _, _ = env.step(action)
                images.append(_render(env))
                # Recordings can be longer than the environment's time limit, so
                # truncation doesn't end the replay.
                if terminated:
                    break
            if len(images) == num_frames:
                break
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
            partial_file, images, extension=".gif", duration=round(1000 / fps), loop=0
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
