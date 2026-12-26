---
hide-toc: true
firstpage:
lastpage:
---

```{toctree}
:hidden:
:caption: Introduction
content/basic_usage
content/minari_cli
content/dataset_standards
```

```{toctree}
:hidden:
:caption: API
api/minari_functions
api/minari_dataset
api/data_collector
```

```{toctree}
:hidden:
:glob:
:caption: Tutorials
tutorials/**/index
```

```{toctree}
:hidden:
:caption: Datasets
datasets/D4RL/index
datasets/minigrid/index
datasets/mujoco/index
datasets/atari/index
datasets/webagents/index
datasets/community/index
```

```{toctree}
:hidden:
:caption: Development

release_notes/index
GitHub <https://github.com/Farama-Foundation/Minari>
Contribute to the Docs <https://github.com/Farama-Foundation/Minari/blob/main/docs/README.md>
Farama Discord <https://discord.gg/PfR7a79FpQ>
```

```{project-logo} _static/img/minari-text-transparent.png
:alt: Minari Logo
:class: farama-black-logo-invert
```

```{project-heading}
A dataset API for offline reinforcement learning.
```

**Minari is a Python API that hosts a collection of popular offline reinforcement learning datasets.** The environments from which these datasets are generated follow the [Gymnasium API](https://gymnasium.farama.org/). The datasets are publicly available through the [`farama-minari` organization on Hugging Face Hub](https://huggingface.co/farama-minari) and can be downloaded through the Minari CLI. Minari also provides dataset handling features such as episode sampling, filtering trajectories, as well as dataset generation utilities.

<div class="termy">

```console
// Install Minari
$ pip install "minari[all]"
---> 100%

// Show remote datasets.
$ minari list remote

                  <i>Minari datasets in hf://farama-minari</i>
┌─────────────────────┬───────────┬────────────┬───────────┬─────────┐
│                     │     <b>Total</b> │      <b>Total</b> │   <b>Dataset</b> │         │
│ <b>Name</b>                │  <b>Episodes</b> │      <b>Steps</b> │      <b>Size</b> │  <b>Author</b> │
┡─────────────────────╇───────────╇────────────╇───────────╇─────────┩
│ <font color="#A1EFE4">D4RL/door/cloned-v2</font> │      <font color="#03AC13">4356</font> │    <font color="#03AC13">1000000</font> │ <font color="#03AC13">1077.7 MB</font> │  <font color="#FF00FF">Farama</font> │
│ <font color="#A1EFE4">D4RL/door/expert-v2</font> │      <font color="#03AC13">5000</font> │    <font color="#03AC13">1000000</font> │ <font color="#03AC13">1096.4 MB</font> │  <font color="#FF00FF">Farama</font> │
│ <font color="#A1EFE4">D4RL/door/human-v2</font>  │        <font color="#03AC13">25</font> │       <font color="#03AC13">6729</font> │ <font color="#03AC13">7.1 MB</font>    │  <font color="#FF00FF">Farama</font> │
└─────────────────────┴───────────┴────────────┴───────────┴─────────┘

// Download dataset D4RL/door/cloned-v2
$ minari download D4RL/door/cloned-v2
Downloading D4RL/door/cloned-v2 from hf://farama-minari...

   * Downloading data file 'D4RL/door/cloned-v2/data/main_data.hdf5' ...

---> 100%

Dataset D4RL/door/cloned-v2 downloaded to ~/.minari/datasets/D4RL/door/cloned-v2

```
</div>

<p style="text-align: center;">
"見習い - learning by observation"
</p>
