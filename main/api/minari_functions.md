# Minari

## Load Minari Dataset

### minari.load_dataset(dataset_id: str, download: bool = False)

Retrieve Minari dataset from local database.

* **Parameters:**
  * **dataset_id** (*str*) – name id of Minari dataset. It can also be a complete remote path, e.g. hf://farama-minari/D4RL/door/human-v2;
    the remote is only used to download the dataset, a local dataset with the same id is loaded whatever remote it comes from.
  * **download** (*bool*) – if True download the dataset if it is not found locally, or download it again
    if the local copy cannot be loaded, e.g. when files are missing or the metadata is unreadable
    after an interrupted download. Damaged data files are only detected when episodes are read.
    Default to False.
* **Returns:**
  **MinariDataset**

## Create Minari Dataset

### minari.create_dataset_from_buffers(dataset_id: str, buffer: list[[EpisodeBuffer](data_collector/episode_buffer.md#minari.data_collector.EpisodeBuffer)], env: str | Env | EnvSpec | None = None, eval_env: str | Env | EnvSpec | None = None, algorithm_name: str | None = None, author: str | set[str] | None = None, author_email: str | set[str] | None = None, code_permalink: str | None = None, action_space: Space | None = None, observation_space: Space | None = None, ref_min_score: float | None = None, ref_max_score: float | None = None, expert_policy: Callable[[ObsType], ActType] | None = None, num_episodes_average_score: int = 100, description: str | None = None, data_format: str | None = None, requirements: list | None = None, , jpeg_encoding: bool = True)

Create Minari dataset from a list of episode dictionary buffers.

The `dataset_id` parameter corresponds to the name of the dataset, with the syntax as follows:
`(namespace/)(env_name/)dataset_name(-v[version])` where `env_name` identifies, if present, the name of the environment used to generate the dataset `dataset_name` and `namespace` optionally groups datasets together.
This `dataset_id` is used to load the Minari datasets with [`minari.load_dataset()`](#minari.load_dataset).

* **Parameters:**
  * **dataset_id** (*str*) – name id to identify Minari dataset.
  * **buffer** (*list* *[*[*EpisodeBuffer*](data_collector/episode_buffer.md#minari.data_collector.EpisodeBuffer) *]*) – list of episode buffer with data.
  * **env** (*str* *|* *gym.Env* *|* *EnvSpec* *,* *optional*) – Gymnasium environment(gym.Env)/environment id(str)/environment spec(EnvSpec) used to collect the buffer data. Defaults to None.
  * **eval_env** (*str* *|* *gym.Env* *|* *EnvSpec* *,* *optional*) – Gymnasium environment(gym.Env)/environment id(str)/environment spec(EnvSpec) to use for evaluation with the dataset. After loading the dataset, the environment can be recovered as follows: MinariDataset.recover_environment(eval_env=True).
    If None, and if the \`env used to collect the buffer data is available, latter will be used for evaluation.
  * **algorithm_name** (*str* *,* *optional*) – name of the algorithm used to collect the data. Defaults to None.
  * **author** (*str* *|* *set* *,* *optional*) – name of the author(s) that generated the dataset. Defaults to None.
  * **author_email** (*str* *|* *set* *,* *optional*) – email(s) of the author(s) that generated the dataset. Defaults to None.
  * **code_permalink** (*str* *,* *optional*) – link to relevant code used to generate the dataset. Defaults to None.
  * **ref_min_score** (*float* *,* *optional*) – minimum reference score from the average returns of a random policy. This value is later used to normalize a score with [`minari.get_normalized_score()`](#minari.get_normalized_score). If default None the value will be estimated with a default random policy.
    Also note that this attribute will be added to the Minari dataset only if ref_max_score or expert_policy are assigned a valid value other than None.
  * **ref_max_score** (*float* *,* *optional*) – maximum reference score from the average returns of a hypothetical expert policy. This value is used in MinariDataset.get_normalized_score(). Default None.
  * **expert_policy** (*Callable* *[* *[**ObsType* *]* *,* *ActType* *]* *,* *optional*) – policy to compute ref_max_score by averaging the returns over a number of episodes equal to  num_episodes_average_score.
    ref_max_score and expert_policy can’t be passed at the same time. Default to None
  * **num_episodes_average_score** (*int*) – number of episodes to average over the returns to compute ref_min_score and ref_max_score. Default to 100.
    observation_space:
  * **action_space** (*gym.spaces.Space* *,* *optional*) – action space of the environment. If None (default) use the environment action space.
  * **observation_space** (*gym.spaces.Space* *,* *optional*) – observation space of the environment. If None (default) use the environment observation space.
  * **description** (*str* *,* *optional*) – description of the dataset being created. Defaults to None.
  * **data_format** (*str* *,* *optional*) – Data format to store the data in the Minari dataset. If None (defaults), it will use the default format of MinariStorage.
  * **requirements** (*list* *of* *str* *,* *optional*) – list of requirements in pip-style to load the environment and reproduce the dataset. For example, mujoco>=3.1.0,<3.2.0, which indicate the supported version range for mujoco package. Defaults to None.
  * **jpeg_encoding** (*bool*) – If True (default), image-space observations and actions are JPEG-encoded on disk (lossy, smaller). Set to False to store raw arrays (lossless but larger).
* **Returns:**
  **MinariDataset**

## Split Minari Dataset

### minari.split_dataset(dataset: [MinariDataset](minari_dataset/minari_dataset.md#minari.MinariDataset), sizes: list[int], seed: int | None = None) → list[[MinariDataset](minari_dataset/minari_dataset.md#minari.MinariDataset)]

Split a MinariDataset in multiple datasets.

* **Parameters:**
  * **dataset** ([*MinariDataset*](minari_dataset/minari_dataset.md#minari.MinariDataset)) – the MinariDataset to split
  * **sizes** (*List* *[**int* *]*) – non-negative sizes of the resulting datasets
  * **seed** (*Optional* *[**int* *]*) – random seed
* **Returns:**
  **datasets** (*List[MinariDataset]*) – resulting list of datasets
* **Raises:**
  **ValueError** – if any size is negative or the sum exceeds the dataset’s episode count.

## Download Minari Dataset

### minari.download_dataset(dataset_id: str, force_download: bool = False)

Download dataset from remote Farama server.

An error will be raised if the dataset version is not compatible with the local installed version of Minari.
This error can be skipped and the download continued with the force_download argument. Also, with force_download,
any local datasets that match the id of the downloading dataset will be overridden.

* **Parameters:**
  * **dataset_id** (*str*) – name id of the Minari dataset. It can also be a complete remote path, e.g. hf://farama-minari/D4RL/door/human-v2.
  * **force_download** (*bool*) – boolean flag for force downloading the dataset. Default Value = False

## List Minari Datasets

### minari.list_local_datasets(latest_version: bool = False, compatible_minari_version: bool = False, prefix: str | None = None) → dict[str, dict[str, str | int | bool]]

Get the ids and metadata of all the Minari datasets in the local database.

* **Parameters:**
  * **latest_version** (*bool*) – if True only the latest version of the datasets are returned i.e. from [‘D4RL/door/human-v0’, ‘D4RL/door/human-v1\`], only the metadata for v1 is returned. Default to False.
  * **compatible_minari_version** (*bool*) – if True only the datasets compatible with the current Minari version are returned. Default to False.
  * **prefix** – Optional namespace to search for datasets.
* **Returns:**
  **Dict[str, Dict[str, str]]** – keys the names of the Minari datasets and values the metadata

### minari.list_remote_datasets(remote_path: str | None = None, prefix: str | None = None, latest_version: bool = False, compatible_minari_version: bool = False) → dict[str, dict[str, str]]

Get the names and metadata of all the Minari datasets in the remote Farama server.

* **Parameters:**
  * **remote_path** (*str*) – path to the remote storage. If not specified, the Farama default storage will be used.
    You can also define this in the environment variable MINARI_REMOTE.
  * **prefix** (*str*) – prefix to filter the datasets. Default to None.
  * **latest_version** (*bool*) – if True only the latest version of the datasets are returned i.e. from [‘D4RL/door/human-v0’, ‘D4RL/door/human-v1\`], only the metadata for v1 is returned. Default to False.
  * **compatible_minari_version** (*bool*) – if True only the datasets compatible with the current Minari version are returned. Default to False.
* **Returns:**
  **Dict[str, Dict[str, str]]** – keys the names of the Minari datasets and values the metadata

## Delete Minari Datasets

### minari.delete_dataset(dataset_id: str)

Delete a Minari dataset from the local Minari database.

* **Parameters:**
  **dataset_id** (*str*) – name id of the Minari dataset

## Combine Minari Datasets

### minari.combine_datasets(datasets_to_combine: list[[MinariDataset](minari_dataset/minari_dataset.md#minari.MinariDataset)], new_dataset_id: str)

Combine a group of MinariDataset in to a single dataset with its own name id.

The new dataset will contain a metadata attribute combined_datasets containing a list
with the dataset names that were combined to form this new Minari dataset.
Only the selected episodes of each dataset are copied, in their existing order.
Image data is JPEG-encoded only if all input datasets enable JPEG encoding.
If any input disables it, the combined dataset stores raw arrays to avoid
introducing lossy compression. If all inputs enable it, images are decoded
and JPEG-encoded again, which adds further compression loss.
All datasets must have equal observation and action spaces, including when
no environment spec is stored.

* **Parameters:**
  * **datasets_to_combine** (*list* *[*[*MinariDataset*](minari_dataset/minari_dataset.md#minari.MinariDataset) *]*) – list of datasets to be combined
  * **new_dataset_id** (*str*) – name id for the newly created dataset
* **Returns:**
  **combined_dataset** (*MinariDataset*) – the resulting MinariDataset

## Normalize Score

### minari.get_normalized_score(dataset: [MinariDataset](minari_dataset/minari_dataset.md#minari.MinariDataset), returns: ndarray) → ndarray

Normalize undiscounted episode returns using the dataset’s reference scores.

For distinct reference scores, the minimum maps to 0 and the maximum to 1.
Scores are not clipped: a return above the upper reference can score
more than 1, and one below the lower reference can score less than 0.

$$
normalize\_score = \frac{return - ref\_min\_score}{ref\_max\_score - ref\_min\_score}

$$

Reference scores are optional metadata. They need not be the smallest
and largest returns in the dataset. They typically represent the
average returns of random and expert policies. When creating a dataset,
you can supply custom scores (see [`minari.create_dataset_from_buffers()`](#minari.create_dataset_from_buffers)).

Check that both scores exist and differ to avoid dividing by zero. For a
loaded dataset with reference scores of 0 and 100, this example gives
scores of 0, 0.5 and 1.2:

```python
import minari
import numpy as np

metadata = dataset.storage.metadata
low = metadata.get("ref_min_score")
high = metadata.get("ref_max_score")
if low is not None and high is not None and low != high:
    scores = minari.get_normalized_score(dataset, np.array([0.0, 50.0, 120.0]))
```

This function was originally provided in the [D4RL repository](https://github.com/Farama-Foundation/D4RL/blob/71a9549f2091accff93eeff68f1f3ab2c0e0a288/d4rl/offline_env.py#L71).

* **Parameters:**
  * **dataset** ([*MinariDataset*](minari_dataset/minari_dataset.md#minari.MinariDataset)) – Dataset providing the reference scores.
  * **returns** (*np.ndarray*) – A single undiscounted episode return or an array of returns.
* **Returns:**
  **Normalized scores with the same shape as the input returns.**
* **Raises:**
  **ValueError** – If either reference score is missing or set to `None`.
