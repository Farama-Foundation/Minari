from pathlib import Path

import imageio.v3 as iio
from absl import app, flags

import minari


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


def generate_gif(dataset_id, path, num_frames=512, fps=32, *, download=False):
    """Render up to num_frames of recorded actions in their original environment."""
    if num_frames < 1 or fps < 1:
        raise ValueError("num_frames and fps must be positive.")

    dataset = minari.load_dataset(dataset_id, download=download)
    env = dataset.recover_environment(render_mode="rgb_array")
    images = []

    try:
        metadatas = dataset.storage.get_episode_metadata(dataset.episode_indices)
        for episode, episode_metadata in zip(dataset.iterate_episodes(), metadatas):
            seed = episode_metadata.get("seed")
            if not images and seed is None:
                raise ValueError("Cannot reproduce episodes with unknown seed.")

            env.reset(seed=seed, options=episode_metadata.get("options"))
            images.append(env.render())
            for step_id in range(min(len(episode), num_frames - len(images))):
                action = _space_at(episode.actions, step_id)
                _, _, terminated, truncated, _ = env.step(action)
                images.append(env.render())
                if terminated or truncated:
                    break
            if len(images) == num_frames:
                break
    finally:
        env.close()

    if not images:
        raise ValueError("The dataset has no episodes to render.")

    gif_file = Path(path) / f"{dataset_id}.gif"
    gif_file.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(gif_file, images, duration=round(1000 / fps), loop=0)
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
