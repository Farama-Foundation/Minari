# Minari documentation

This folder contains the documentation for Minari.

For more information about how to contribute to the documentation go to our [CONTRIBUTING.md](https://github.com/Farama-Foundation/Celshast/blob/main/CONTRIBUTING.md)

## Build the Documentation

Install the required packages and Minari:

```
git clone https://github.com/Farama-Foundation/Minari.git --single-branch
cd Minari
pip install -e .
pip install -r docs/requirements.txt
```

To build the documentation once:

```
cd docs
make dirhtml
```

To rebuild the documentation automatically every time a change is made:

```
cd docs
sphinx-autobuild -b dirhtml . _build
```

## Preview a dataset with an animated GIF

Dataset pages show a replay of the recorded episodes. The GIF generator recovers the
environment and uses the stored reset seeds, reset options, and actions. It stops at the
first episode without a stored seed, because that episode can't be reproduced.

The generator compares each replayed observation with the recorded one. The GIF ends where
they start to differ, for example because of another version of the simulator. If less than
one second is left, the generator fails and the dataset page has no GIF.

Run these commands from the root of the repository. To preview a small dataset generated
by a deterministic FrozenLake policy:

```console
pip install -e ".[create,hdf5,hf]"
pip install "gymnasium[toy-text]" absl-py imageio
python docs/_scripts/demo_dataset_gif.py docs/_build/demo-gifs
```

The example creates a temporary dataset, replays its successful episode, and writes
`docs/_build/demo-gifs/frozenlake-preview-v0.gif`.

To preview a remote dataset, install its environment requirements and run the replay tool
directly. `--download` downloads the dataset if you don't have it locally:

```console
pip install "gymnasium-robotics>=1.2.4"
python docs/_scripts/generate_gif.py --dataset_id=D4RL/pointmaze/umaze-v2 --path=docs/_build/demo-gifs --download
```

The documentation build reuses the GIFs that are already published, and generates at most
50 missing ones. To change this limit, pass `--max-new-gifs` to
`docs/_scripts/gen_dataset_md.py`. After a change that makes the published GIFs outdated,
increase `GIF_VERSION` in `docs/_scripts/generate_gif.py`. The next builds then replace them,
up to the limit in each build. Until a GIF is replaced, its dataset page has no preview.
