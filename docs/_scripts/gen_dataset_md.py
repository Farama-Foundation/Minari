from __future__ import annotations

import argparse
import logging
import os
import pathlib
import random
import re
import shutil
import subprocess
import tempfile
import venv
import warnings
from collections import OrderedDict, defaultdict
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import generate_env_table
import generate_gif
import requests
from md_utils import dict_to_table
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

import minari
from minari.dataset.minari_dataset import gen_dataset_id, parse_dataset_id
from minari.namespace import download_namespace_metadata, get_namespace_metadata
from minari.utils import get_dataset_spec_dict


DATASET_FOLDER = pathlib.Path(__file__).parent.parent.joinpath("datasets")
NAMESPACE_CONTENTS = defaultdict(OrderedDict)
GIF_CACHE_URL = (
    "https://raw.githubusercontent.com/Farama-Foundation/Minari/gh-pages/main/datasets"
)
# Ignore Retry-After, which could stall the build for longer than a preview is worth.
GIF_CACHE_RETRY = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504),
    respect_retry_after_header=False,
)
# GIFs are only cached once the whole build is deployed, so each build generates a
# limited number of them to be sure to finish.
MAX_NEW_GIFS = 50
GIF_TIMEOUT_SECONDS = 30 * 60
# Above this share of failed cache checks, stop instead of deploying pages without the
# previews that they already had.
MAX_UNCHECKED_GIFS = 0.1

NO_ENV_MSG = """
```{eval-rst}

.. warning::
This dataset doesn't contain an `env_spec`, neither an `eval_env_spec` attribute. Any call to :func:`minari.MinariDataset.recover_environment` will throw an error.

```
"""
NO_TRAIN_ENV_MSG = """
```{eval-rst}

.. warning::
This dataset doesn't contain an `env_spec` attribute. Calling :func:`minari.MinariDataset.recover_environment` with `eval_env=False` will throw an error.

```
"""
NO_EVAL_ENV_MSG = """
```{{eval-rst}}

.. note::
This dataset doesn't contain an `eval_env_spec` attribute which means that the specs of the environment used for evaluation are the same as the specs of the environment used for creating the dataset. The following calls will return the same environment:

.. code-block::

        import minari

        dataset = minari.load_dataset('{}')
        env  = dataset.recover_environment()
        eval_env = dataset.recover_environment(eval_env=True)

        assert env.spec == eval_env.spec
```
"""
PRE_TRAIN_ENV_MSG = """
```{{eval-rst}}

.. note::
The following table rows correspond to the Gymnasium environment specifications used to generate the dataset.
To read more about what each parameter means you can have a look at the Gymnasium documentation https://gymnasium.farama.org/api/registry/#gymnasium.envs.registration.EnvSpec

This environment can be recovered from the Minari dataset as follows:

.. code-block::

        import minari

        dataset = minari.load_dataset('{}')
        env  = dataset.recover_environment()
```
"""
PRE_EVAL_ENV_MSG = """
```{{eval-rst}}

.. note::
This environment can be recovered from the Minari dataset as follows:

.. code-block::

        import minari

        dataset = minari.load_dataset('{}')
        eval_env  = dataset.recover_environment(eval_env=True)
```
"""


def main(max_new_gifs: int = MAX_NEW_GIFS):
    os.environ["TQDM_DISABLE"] = "1"
    DATASET_FOLDER.mkdir(parents=True, exist_ok=True)

    def short_desc(desc: str) -> str:
        match = re.search(
            r"\.(?!\s*(?:Mr|Mrs|Dr|Ms|Prof|Sr|Jr)\b)(?:\s*[A-Z]|\n)", desc
        )
        return (desc[: match.start() + 1] if match else desc).split("\n", 1)[0]

    remote_datasets = minari.list_remote_datasets(latest_version=True)
    for i, (dataset_id, metadata) in enumerate(remote_datasets.items()):
        namespace, dataset_name, version = parse_dataset_id(dataset_id)
        if namespace is not None:
            DATASET_FOLDER.joinpath(namespace).mkdir(parents=True, exist_ok=True)
            ns = namespace.split("/")
            download_namespace_metadata(ns[0])
            for i in range(1, len(ns)):
                parent = "/".join(ns[:i])
                sub_namespace = "/".join(ns[: i + 1])
                download_namespace_metadata(sub_namespace)
                sub_namespace_metadata = get_namespace_metadata(sub_namespace)
                NAMESPACE_CONTENTS[parent][sub_namespace] = {
                    "short_description": short_desc(
                        sub_namespace_metadata.get("description", "")
                    ),
                    "file": ns[i],
                    "toctree": f"{ns[i]}/index",
                    "display_name": sub_namespace_metadata.get(
                        "display_name", ns[i][0].upper() + ns[i][1:]
                    ),
                }

            versioned_name = gen_dataset_id(None, dataset_name, version)
            NAMESPACE_CONTENTS[namespace][dataset_id] = {
                "short_description": short_desc(metadata.get("description", "")),
                "file": versioned_name,
                "toctree": versioned_name,
                "display_name": versioned_name,
            }

    for namespace, content in NAMESPACE_CONTENTS.items():
        _generate_namespace_page(namespace, content)

    with ThreadPool(processes=16) as pool:
        cached = pool.map(_get_cached_gif, remote_datasets)
    # A GIF that couldn't be checked may be published already, so don't replace it.
    unchecked_gifs = [
        id
        for id, status in zip(remote_datasets, cached, strict=False)
        if status is None
    ]
    if len(unchecked_gifs) > MAX_UNCHECKED_GIFS * len(remote_datasets):
        raise RuntimeError(
            f"Could not check the GIF cache for {len(unchecked_gifs)} of "
            f"{len(remote_datasets)} datasets. Retry when {GIF_CACHE_URL} is available."
        )
    uncached = [
        id
        for id, status in zip(remote_datasets, cached, strict=False)
        if status is False
    ]
    missing_gifs = [
        id for id in uncached if remote_datasets[id].get("env_spec") is not None
    ]
    # Sample, so that datasets that always fail can't use up the limit of every build.
    new_gifs = set(
        random.sample(missing_gifs, min(max(max_new_gifs, 0), len(missing_gifs)))
    )

    with Pool(processes=16) as pool:
        has_gif = pool.starmap(
            _generate_dataset_page,
            [
                (dataset_id, metadata, dataset_id in new_gifs)
                for dataset_id, metadata in remote_datasets.items()
            ],
            chunksize=1,
        )

    failed = sorted(
        id
        for id, ok in zip(remote_datasets, has_gif, strict=False)
        if not ok and id in new_gifs
    )
    print(
        f"{has_gif.count(False)} of {len(has_gif)} datasets have no GIF preview: "
        f"{len(failed)} failed to generate, "
        f"{len(missing_gifs) - len(new_gifs)} were left for later builds, "
        f"{len(unchecked_gifs)} could not be checked in the cache, "
        f"{len(uncached) - len(missing_gifs)} have no environment."
    )
    if unchecked_gifs:
        print(f"Unchecked GIFs: {', '.join(sorted(unchecked_gifs))}")
    if failed:
        print(f"Failed GIFs: {', '.join(failed)}")

    del os.environ["TQDM_DISABLE"]


def _get_cached_gif(dataset_id: str) -> bool | None:
    """Fetch a published GIF and return whether there is one, or None if unknown.

    GIFs of another GIF_VERSION don't count, so that they are generated again.
    """
    # CI checks out the published previews together to avoid hundreds of HTTP requests.
    cache_dir = os.environ.get("MINARI_GIF_CACHE_DIR")
    if cache_dir:
        root = pathlib.Path(cache_dir)
        if not root.is_dir():
            raise RuntimeError(f"Missing GIF cache directory: {root}")
        try:
            content = (root / f"{dataset_id}.gif").read_bytes()
        except FileNotFoundError:
            return False
    else:
        try:
            with requests.Session() as session:
                session.mount(GIF_CACHE_URL, HTTPAdapter(max_retries=GIF_CACHE_RETRY))
                response = session.get(f"{GIF_CACHE_URL}/{dataset_id}.gif", timeout=10)
            if response.status_code == 404:
                return False
            response.raise_for_status()
        except requests.RequestException as e:
            warnings.warn(
                f"Failed to check the cached gif for {dataset_id}: {e}", stacklevel=2
            )
            return None
        content = response.content

    if not content.startswith((b"GIF87a", b"GIF89a")):
        warnings.warn(
            f"Ignoring the cached gif for {dataset_id}: "
            f"content starts with {content[:16]!r}",
            stacklevel=2,
        )
        return False
    if generate_gif.GIF_VERSION not in content:
        return False
    gif_path = DATASET_FOLDER / f"{dataset_id}.gif"
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.write_bytes(content)
    return True


def _generate_gif(dataset_id: str, python_path: pathlib.Path) -> bool:
    try:
        with tempfile.TemporaryDirectory() as datasets_path:
            subprocess.check_call(
                [
                    python_path,
                    generate_gif.__file__,
                    f"--dataset_id={dataset_id}",
                    f"--path={DATASET_FOLDER}",
                    "--download",
                ],
                env={**os.environ, "MINARI_DATASETS_PATH": datasets_path},
                timeout=GIF_TIMEOUT_SECONDS,
            )
        return True
    except Exception as e:
        warnings.warn(f"Failed to generate gif for {dataset_id}: {e}", stacklevel=2)
        return False


def _generate_dataset_page(dataset_id: str, metadata: dict, new_gif: bool) -> bool:
    """Write the page of a dataset and return whether it has a GIF."""
    _, dataset_name, version = parse_dataset_id(dataset_id)
    versioned_name = gen_dataset_id(None, dataset_name, version)

    venv_name = f"venv_{dataset_id.replace('/', '_')}"
    venv.create(venv_name, with_pip=True)
    if os.name == "nt":
        python_path = pathlib.Path(venv_name, "Scripts", "python.exe")
    else:
        python_path = pathlib.Path(venv_name, "bin", "python")
    requirements = [
        "minari[arrow,gcs,hdf5,hf] @ git+https://github.com/Farama-Foundation/Minari.git",
        "imageio",
        "absl-py",
    ]
    requirements.extend(metadata.get("requirements", []))
    req_args = [python_path, "-m", "pip", "install", *requirements]
    subprocess.check_call(req_args, stdout=subprocess.DEVNULL)
    logging.info(f"Installed requirements for {dataset_id}")

    env_spec = metadata.get("env_spec")
    eval_env_spec = metadata.get("eval_env_spec")
    gif_path = DATASET_FOLDER / f"{dataset_id}.gif"
    if new_gif:
        has_gif = _generate_gif(dataset_id, python_path)
    else:
        has_gif = gif_path.is_file()

    env_docs = """"""

    if env_spec is None and eval_env_spec is None:
        env_docs += NO_ENV_MSG

    else:
        env_docs += "\n## Environment Specs\n"
        if env_spec is None:
            env_docs += NO_TRAIN_ENV_MSG
        else:
            env_docs += PRE_TRAIN_ENV_MSG.format(dataset_id)
            env_docs += "\n"

            train_spec_file = f"train_spec_{dataset_id.replace('/', '_')}.md"
            subprocess.check_call(
                [
                    python_path,
                    generate_env_table.__file__,
                    f"--env_spec={env_spec}",
                    f"--file_name={train_spec_file}",
                ]
            )

            env_docs += pathlib.Path(train_spec_file).read_text()
            env_docs += "\n"

        env_docs += """\n## Evaluation Environment Specs\n"""
        if eval_env_spec is None:
            env_docs += NO_EVAL_ENV_MSG.format(dataset_id)
        else:
            env_docs += PRE_EVAL_ENV_MSG.format(dataset_id)
            env_docs += "\n"

            eval_spec_file = f"eval_spec_{dataset_id.replace('/', '_')}.md"
            subprocess.check_call(
                [
                    python_path,
                    generate_env_table.__file__,
                    f"--env_spec={eval_env_spec}",
                    f"--file_name={eval_spec_file}",
                ]
            )

            env_docs += pathlib.Path(eval_spec_file).read_text()
            env_docs += "\n"

    content = "---\nautogenerated:\n"
    content += f"title: {dataset_name.title()}\n"
    content += "---\n\n"
    content += f"# {dataset_name.title()}"
    content += "\n\n"

    if has_gif:
        content += f"```{{image}} /datasets/{dataset_id}.gif\n"
        content += f":alt: Replay of recorded episodes in {versioned_name}\n"
        content += ":width: 200px\n:align: center\n```"
        content += "\n\n"
    if "description" in metadata:
        content += "## Description"
        content += "\n\n"
        content += metadata["description"]
        content += "\n\n"

    content += "## Dataset Specs"
    content += "\n\n"
    content += dict_to_table(get_dataset_spec_dict(metadata))
    content += "\n\n"
    content += env_docs

    dataset_md_path = DATASET_FOLDER.joinpath(dataset_id + ".md")
    dataset_md_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_md_path.write_text(content, encoding="utf-8")

    logging.info(f"Generated dataset page for {dataset_id}")
    shutil.rmtree(venv_name)
    return has_gif


def _generate_namespace_page(namespace: str, namespace_content):
    namespace_path = DATASET_FOLDER.joinpath(namespace)
    namespace_metadata = get_namespace_metadata(namespace)
    title = namespace_metadata.get("display_name", namespace[0].upper() + namespace[1:])

    file_content = "---\nfirstpage:\nlastpage:\n---\n\n"
    file_content += f"# {title}\n\n"
    if "description" in namespace_metadata:
        file_content += f"{namespace_metadata['description']}\n\n"

    file_content += "## Content\n"
    file_content += "|     ID     | Description |\n"
    file_content += "| ---------- | ----------- |\n"
    for c in sorted(namespace_content.values(), key=lambda x: x["display_name"]):
        file_content += f'| <a href="{c["file"]}" title="{c["display_name"]}">{c["display_name"]}</a> | {c["short_description"]} |\n'

    file_content += "\n```{toctree}\n:hidden:\n"
    for c in namespace_content.values():
        file_content += f"{c['toctree']}\n"
    file_content += "```\n"

    namespace_file = namespace_path.joinpath("index.md")
    with open(namespace_file, "w", encoding="utf-8") as f:
        f.write(file_content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-new-gifs",
        type=int,
        default=MAX_NEW_GIFS,
        help="Maximum number of missing GIFs to generate in this build",
    )
    main(parser.parse_args().max_new_gifs)
