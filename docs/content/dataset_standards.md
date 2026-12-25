---
layout: "contents"
title: Dataset Standards
---

# Dataset Standards

## Minari Dataset Directory

Minari stores the offline datasets under a common root directory. The root directory path for the local datasets is set by default to `~/.minari/datasets/`. However, this path can be modified by setting the environment variable `MINARI_DATASETS_PATH`.

The default remote datasets are hosted under the [`farama-minari` organization on Hugging Face Hub](https://huggingface.co/farama-minari).

Minari dataset directories are named after the datasets `id`. The datasets `id` must follow the syntax `(namespace/)(env_name/)dataset_name(-v(version))`, where:

- `namespace`: an optional string that allows grouping of several datasets under a common subdirectory. If no namespace is specified, the dataset is stored in the top level directory and the dataset `id` takes the form `(env_name/)dataset_name(-v(version))`, with no leading forward slash. Namespaces can be arbitrarily nested.
- `env_name`: an optional string that describes the environment from which the dataset was created. For example, if a dataset comes from the [`AdroitHandDoor`](https://robotics.farama.org/envs/adroit_hand/adroit_door/) environment `env_name` can be equal to `door`. The `env_name` is a namespace group we encourage to use when the dataset is generated from an environment.
- `dataset_name`: a string describing the content of the dataset. For example, if the dataset for the `AdroitHandDoor` environment was generated from human input we can give the value `human` to `dataset_name`.
- `version`: integer value that represent the number of versions for `door-human-v(version)` dataset, starting from `0`.

In the end, the `id` of the dataset for the initial version of the `AdroitHandDoor` environment example, with no namespace, will be `door/human-v0`. If the dataset was created with a namespace, for example `D4RL`, the dataset `id` would instead be `D4RL/door/human-v0`.

Minari dataset directories are stored in the root directory (`~/.minari/datasets/` by default) or in a subdirectory corresponding to the namespace of the dataset if a namespace is specified.


```{eval-rst}
Each Minari dataset directory contains another directory named `data` where the data files are stored. We currently support two files format: Arrow and HDF5. You can choose the file format when you create the dataset (see :class:`minari.DataCollector` and :func:`minari.create_dataset_from_buffers`).
```

## Dataset Metadata
Datasets can have metadata attached to them, as well as metadata for each episode. The dataset metadata can be specified by the user during dataset creation. On the other hand, the metadata for each episode can be added by the user by overriding the `EpisodeMetadataCallback` function in the `DataCollector` wrapper.

When creating a Minari dataset the default global metadata will be the following:

| Attribute               | Type       | Description |
| ----------------------- | ---------- | ----------- |
| `dataset_id`            | `str`      | Identifier of the Minari dataset. |
| `total_episodes`        | `int` | Number of episodes in the Minari dataset. |
| `total_steps`           | `int` | Number of steps in the Minari dataset. |
| `action_space`          | `gymnasium.Space`      | Gymnasium action space describing actions in dataset. |
| `observation_space`     | `gymnasium.Space`      | Gymnasium observation space describing observations in dataset. |
| `env_spec`              | `str`      | JSON string of the Gymnasium environment spec.|
| `code_permalink`        | `str`      | Link to a repository with the code used to generate the dataset.|
| `author`                | `set of str`      | Name of the authors that created the dataset. |
| `author_email`          | `set of str`      | Email of the authors that created the dataset.|
| `algorithm_name`        | `str`      | Name of the expert policy used to create the dataset. |
| `minari_version`        | `str`      | Version of Minari that generated the dataset. |
| `requirements`          | `list of str`      | List of requirements in pip-style to load the environment. |


where only `dataset_id`, `total_episodes`, and `total_steps` are mandatory (with the latter two computed automatically).

For each episode group the default metadata attributes are:

| Metric | Type         | Description                                |
| ------ | ------------ | ------------------------------------------ |
| `rewards_max`  | `float` | Maximum reward value in the episode.       |
| `rewards_min`  | `float` | Minimum reward value in the episode.       |
| `rewards_mean` | `float` | Mean value of the episode rewards.         |
| `rewards_std`  | `float` | Standard deviation of the episode rewards. |
| `rewards_sum`  | `float` | Total undiscounted return of the episode.  |

## Namespace metadata

Namespaces can have metadata associated to them, to describe the group of datasets that they contain. Arbitrary JSON-serializable metadata is supported, and is stored in the file `namespace_metadata.json` in the appropriate namespace directory.


## Observation and Action Spaces
The Minari storage format supports the following observation and action spaces:

### Supported Spaces

| Space                                                                                 | Description                                                                                              |
| ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| [Box](https://gymnasium.farama.org/api/spaces/fundamental/#gymnasium.spaces.Box)           |An n-dimensional continuous space. The `upper` and `lower` arguments can be used to define bounded spaces.|
| [Discrete](https://gymnasium.farama.org/api/spaces/fundamental/#gymnasium.spaces.Discrete) |Describes a discrete space where `{0, 1, ..., n-1}` are the possible values our observation can take. An optional argument can be used to shift the values to `{a, a+1, ..., a+n-1}`.|
| [MultiDiscrete](https://gymnasium.farama.org/api/spaces/fundamental/#gymnasium.spaces.MultiDiscrete) |Represents the cartesian product of arbitrary Discrete spaces.|
| [MultiBinary](https://gymnasium.farama.org/api/spaces/fundamental/#gymnasium.spaces.MultiBinary) |A binary space. The elements are binary array.|
| [Tuple](https://gymnasium.farama.org/api/spaces/composite/#gymnasium.spaces.Tuple)       |Represents a tuple of spaces.                                                                             |
| [Dict](https://gymnasium.farama.org/api/spaces/composite/#gymnasium.spaces.Dict)         |Represents a dictionary of spaces.                                                                        |
| [Text](https://gymnasium.farama.org/api/spaces/fundamental/#gymnasium.spaces.Text)         |The elements of this space are bounded strings from a charset. Note: at the moment, we don't guarantee support for all surrogate pairs.                                                                        |                                                                       |

Spaces are serialized to a JSON format when saving to disk. This serialization supports all space types supported by Minari, and aims to be both human, and machine readable.

## EpisodeData Structure

A Minari dataset is encapsulated in the `MinariDataset` class which allows for iterating and sampling through episodes which are defined as `EpisodeData` data class. Take the following example where we load the `D4RL/door/human-v2` dataset and randomly sample 10 episodes:

```python
import minari
dataset = minari.load_dataset("D4RL/door/human-v2", download=True)
sampled_episodes = dataset.sample_episodes(10)
```

The `sampled_episodes` variable will be a list of 10 `EpisodeData` elements, each containing episode data. An `EpisodeData` element is a data class consisting of the following fields:

| Field             | Type                                 | Description                                                   |
| ----------------- | ------------------------------------ | ------------------------------------------------------------- |
| `id`              | `int`                           | ID of the episode.                                            |
| `observations`    | `np.ndarray`, `list`, `tuple`, `dict` | Stacked observations for each step including initial observation.    |
| `actions`         | `np.ndarray`, `list`, `tuple`, `dict` | Stacked actions for each step.                                       |
| `rewards`         | `np.ndarray`                         | Rewards for each step.                                        |
| `terminations`    | `np.ndarray`                         | Terminations for each step.                                   |
| `truncations`     | `np.ndarray`                         | Truncations for each step.                                    |
| `infos`           | `dict`                               | A dictionary containing additional information returned by the environment             |

As mentioned in the `Supported Spaces` section, many different observation and action spaces are supported so the data type for these fields are dependent on the environment being used.

With `DataCollector(env, record_infos=True)`, the environment must return an info dictionary from `reset` and every `step`. Keys for numeric scalars or arrays can appear and disappear in this dictionary or its nested dictionaries. For example, `RecordEpisodeStatistics` adds the `episode` key only on the last step.

Minari stores one entry per observation, fills missing values with `NaN`, and warns with the names of the padded keys. By default, Python shows a warning only once, so Minari does not repeat it for later episodes with the same missing keys. Floating-point values keep their dtype. In an episode where they need padding, integers and booleans become `float64`, so integers with an absolute value above 2^53 (such as nanosecond timestamps or large IDs) lose precision. The dtype of a key can therefore differ between episodes of the same dataset. A key that changes between booleans and other numbers is stored as a number, with a warning. `NaN` is truthy, so a padded boolean such as `success` reads as `True` in a condition: check it with `np.isnan` or `== 1`. Minari does not record which values were padded, so a `NaN` returned by the environment can't be told apart from a missing value. A dictionary key whose value is `None` counts as missing. A key that never appears in an episode is absent from that episode's `infos`. Arrow and Parquet also leave out a nested dictionary that has no values during the whole episode.

Values that are not numeric, such as strings, must be present at every step, and arrays must keep the same shape at every step. A key also can't change between a single value, a tuple and a dictionary, or between numeric and non-numeric values. Lists, and `None` inside a tuple, are not supported, even if the key is present at every step. Otherwise, `step` raises an error that names the key. There is one exception: in Arrow and Parquet datasets, a string can be `None` at reset if every later step provides it, and Minari stores that `None`.

If `step` raises such an error, or if a `StepDataCallback` fails, call `reset` before you continue: the rejected step is not recorded, and `step` raises `gymnasium.error.ResetNeeded` until then. Minari keeps the steps recorded before the error as a truncated episode. If Minari can't write an episode to disk, it raises an error and discards that episode, but it keeps the episodes that are already stored. If you interrupt the write with Ctrl-C, Minari keeps the episode: either it is already stored, or Minari writes it at the next `reset`, `create_dataset` or `add_to_dataset`. If the dataset contains the files of an episode that its metadata does not count, for example after a crash, Minari removes them with a warning when it writes a new episode with the same id.

Use a `StepDataCallback` to convert lists to NumPy arrays or to replace `None` inside tuples. You can also use this callback to keep dictionary keys inside tuples consistent or to choose a different fill value.

Other optional attributes of the episode, such as reset `seed` and `options`, can be found in the episode metadata using `MinariStorage.get_episode_metadata`.
