# Release Notes

## v0.6.0

*Released on 2026-11-13 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.6.0) - [PyPI](https://pypi.org/project/minari/0.6.0/)*

### What’s Changed

* Update build-publish workflow to use trusted publisher by @mwydmuch in [https://github.com/Farama-Foundation/Minari/pull/358](https://github.com/Farama-Foundation/Minari/pull/358)
* Use page-relative paths in community dataset cards by @BolunDai0216 in [https://github.com/Farama-Foundation/Minari/pull/359](https://github.com/Farama-Foundation/Minari/pull/359)
* Add Python 3.14 support and CI coverage by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/Minari/pull/364](https://github.com/Farama-Foundation/Minari/pull/364)
* Raise the intended error when a space type has no deserializer by @DenisDrobyshev in [https://github.com/Farama-Foundation/Minari/pull/345](https://github.com/Farama-Foundation/Minari/pull/345)
* Carry the dtype of a Discrete space through a round trip by @DenisDrobyshev in [https://github.com/Farama-Foundation/Minari/pull/346](https://github.com/Farama-Foundation/Minari/pull/346)
* Fix nested infos decoding in ArrowStorage by @yurekami in [https://github.com/Farama-Foundation/Minari/pull/347](https://github.com/Farama-Foundation/Minari/pull/347)
* Respect selected episodes when combining datasets by @Doribelove in [https://github.com/Farama-Foundation/Minari/pull/350](https://github.com/Farama-Foundation/Minari/pull/350)
* Fix ArrowStorage episode reads for iterators and long episodes by @raashish1601 in [https://github.com/Farama-Foundation/Minari/pull/360](https://github.com/Farama-Foundation/Minari/pull/360)
* Use / for namespace names on Windows by @raashish1601 in [https://github.com/Farama-Foundation/Minari/pull/361](https://github.com/Farama-Foundation/Minari/pull/361)
* Only JPEG-encode grayscale and RGB image spaces by @raashish1601 in [https://github.com/Farama-Foundation/Minari/pull/363](https://github.com/Farama-Foundation/Minari/pull/363)
* Close the temporary environments MinariStorage creates for spaces by @raashish1601 in [https://github.com/Farama-Foundation/Minari/pull/362](https://github.com/Farama-Foundation/Minari/pull/362)
* Compute episode statistics when appending collected data by @antonsoo in [https://github.com/Farama-Foundation/Minari/pull/366](https://github.com/Farama-Foundation/Minari/pull/366)
* Preserve episode seeds and reset options when copying datasets by @antonsoo in [https://github.com/Farama-Foundation/Minari/pull/365](https://github.com/Farama-Foundation/Minari/pull/365)
* Recover from interrupted downloads in load_dataset by @yavuzmurattas in [https://github.com/Farama-Foundation/Minari/pull/368](https://github.com/Farama-Foundation/Minari/pull/368)
* Fix Dict space field order on dataset reload by @dipespandey in [https://github.com/Farama-Foundation/Minari/pull/371](https://github.com/Farama-Foundation/Minari/pull/371)
* Reject incompatible spaces when combining datasets by @sjdoane in [https://github.com/Farama-Foundation/Minari/pull/373](https://github.com/Farama-Foundation/Minari/pull/373)
* Reject negative dataset split sizes by @sjdoane in [https://github.com/Farama-Foundation/Minari/pull/374](https://github.com/Farama-Foundation/Minari/pull/374)
* Add Python 3.15 support across CI and tooling by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Minari/pull/369](https://github.com/Farama-Foundation/Minari/pull/369)
* Bump version to 0.6.0 by @younik in [https://github.com/Farama-Foundation/Minari/pull/379](https://github.com/Farama-Foundation/Minari/pull/379)
* Preserve image encoding when combining datasets by @AryanRG in [https://github.com/Farama-Foundation/Minari/pull/375](https://github.com/Farama-Foundation/Minari/pull/375)

### New Contributors

* @mwydmuch made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/358](https://github.com/Farama-Foundation/Minari/pull/358)
* @BolunDai0216 made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/359](https://github.com/Farama-Foundation/Minari/pull/359)
* @jyotirmaypaliwal made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/364](https://github.com/Farama-Foundation/Minari/pull/364)
* @DenisDrobyshev made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/345](https://github.com/Farama-Foundation/Minari/pull/345)
* @yurekami made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/347](https://github.com/Farama-Foundation/Minari/pull/347)
* @Doribelove made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/350](https://github.com/Farama-Foundation/Minari/pull/350)
* @raashish1601 made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/360](https://github.com/Farama-Foundation/Minari/pull/360)
* @antonsoo made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/366](https://github.com/Farama-Foundation/Minari/pull/366)
* @yavuzmurattas made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/368](https://github.com/Farama-Foundation/Minari/pull/368)
* @dipespandey made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/371](https://github.com/Farama-Foundation/Minari/pull/371)
* @sjdoane made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/373](https://github.com/Farama-Foundation/Minari/pull/373)
* @Kallinteris-Andreas made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/369](https://github.com/Farama-Foundation/Minari/pull/369)
* @AryanRG made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/375](https://github.com/Farama-Foundation/Minari/pull/375)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.5.4…v0.6.0](https://github.com/Farama-Foundation/Minari/compare/v0.5.4...v0.6.0)

## v0.5.4

*Released on 2026-09-13 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.5.4) - [PyPI](https://pypi.org/project/minari/0.5.4/)*

### Summary of changes

Several bug fixes

### What’s Changed

* add pre-download of datasets in build docs action by @younik in [https://github.com/Farama-Foundation/Minari/pull/290](https://github.com/Farama-Foundation/Minari/pull/290)
* update workflows by @younik in [https://github.com/Farama-Foundation/Minari/pull/292](https://github.com/Farama-Foundation/Minari/pull/292)
* cache doc dataset gifs by @younik in [https://github.com/Farama-Foundation/Minari/pull/293](https://github.com/Farama-Foundation/Minari/pull/293)
* enh dataset gif cache by @younik in [https://github.com/Farama-Foundation/Minari/pull/295](https://github.com/Farama-Foundation/Minari/pull/295)
* Fixed wrong typer version by @marcosgalleterobbva in [https://github.com/Farama-Foundation/Minari/pull/300](https://github.com/Farama-Foundation/Minari/pull/300)
* Fix eval_env_spec docs by @alexdavey in [https://github.com/Farama-Foundation/Minari/pull/305](https://github.com/Farama-Foundation/Minari/pull/305)
* Documentation Fix for EpisodeData and StepData by @umutucak in [https://github.com/Farama-Foundation/Minari/pull/310](https://github.com/Farama-Foundation/Minari/pull/310)
* fix: Fix doc for atari by @Seraphli in [https://github.com/Farama-Foundation/Minari/pull/317](https://github.com/Farama-Foundation/Minari/pull/317)
* Fix CI test by @younik in [https://github.com/Farama-Foundation/Minari/pull/319](https://github.com/Farama-Foundation/Minari/pull/319)
* Remove HF pre-download for doc generation by @younik in [https://github.com/Farama-Foundation/Minari/pull/320](https://github.com/Farama-Foundation/Minari/pull/320)
* bump version by @younik in [https://github.com/Farama-Foundation/Minari/pull/321](https://github.com/Farama-Foundation/Minari/pull/321)
* Add WebAgents docs by @younik in [https://github.com/Farama-Foundation/Minari/pull/322](https://github.com/Farama-Foundation/Minari/pull/322)
* feat(docs): Create community datasets docs page by @rob-pitkin in [https://github.com/Farama-Foundation/Minari/pull/314](https://github.com/Farama-Foundation/Minari/pull/314)
* Fix jpeg encoding condition by @younik in [https://github.com/Farama-Foundation/Minari/pull/327](https://github.com/Farama-Foundation/Minari/pull/327)
* docs: fix Python version badge to track minari instead of gymnasium by @midhunxavier in [https://github.com/Farama-Foundation/Minari/pull/330](https://github.com/Farama-Foundation/Minari/pull/330)
* Add Python 3.13 to CI and declared support by @younik in [https://github.com/Farama-Foundation/Minari/pull/328](https://github.com/Farama-Foundation/Minari/pull/328)
* Potential fix for code scanning alert no. 1: Workflow does not contain permissions by @jkterry1 in [https://github.com/Farama-Foundation/Minari/pull/335](https://github.com/Farama-Foundation/Minari/pull/335)
* Fix CI by @younik in [https://github.com/Farama-Foundation/Minari/pull/334](https://github.com/Farama-Foundation/Minari/pull/334)
* chore(docs): update docs dependency from furo to celshast by @Trenza1ore in [https://github.com/Farama-Foundation/Minari/pull/337](https://github.com/Farama-Foundation/Minari/pull/337)
* Bump actions/download-artifact from 4 to 8 by @dependabot[bot] in [https://github.com/Farama-Foundation/Minari/pull/338](https://github.com/Farama-Foundation/Minari/pull/338)
* Bump actions/checkout from 3 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/Minari/pull/339](https://github.com/Farama-Foundation/Minari/pull/339)
* Bump actions/setup-python from 4 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/Minari/pull/340](https://github.com/Farama-Foundation/Minari/pull/340)
* Bump actions/upload-artifact from 4 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/Minari/pull/341](https://github.com/Farama-Foundation/Minari/pull/341)
* Fix latest_version filtering in list_remote_datasets by @younik in [https://github.com/Farama-Foundation/Minari/pull/342](https://github.com/Farama-Foundation/Minari/pull/342)
* Update default remote documentation by @dancher00 in [https://github.com/Farama-Foundation/Minari/pull/344](https://github.com/Farama-Foundation/Minari/pull/344)

### New Contributors

* @marcosgalleterobbva made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/300](https://github.com/Farama-Foundation/Minari/pull/300)
* @umutucak made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/310](https://github.com/Farama-Foundation/Minari/pull/310)
* @Seraphli made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/317](https://github.com/Farama-Foundation/Minari/pull/317)
* @midhunxavier made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/330](https://github.com/Farama-Foundation/Minari/pull/330)
* @jkterry1 made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/335](https://github.com/Farama-Foundation/Minari/pull/335)
* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/337](https://github.com/Farama-Foundation/Minari/pull/337)
* @dependabot[bot] made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/338](https://github.com/Farama-Foundation/Minari/pull/338)
* @dancher00 made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/344](https://github.com/Farama-Foundation/Minari/pull/344)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.5.3…v0.5.4](https://github.com/Farama-Foundation/Minari/compare/v0.5.3...v0.5.4)

## v0.5.3

*Released on 2025-04-17 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.5.3) - [PyPI](https://pypi.org/project/minari/0.5.3/)*

### Summary of changes

* We now support **JPEG encoding** for datasets.
* 57 new **Atari datasets** on our remote, collected using CleanRL’s expert policies.
* We now support **Parquet storage** along with Arrow.

### What’s Changed

* uniform terminated/truncated naming by @younik in [https://github.com/Farama-Foundation/Minari/pull/269](https://github.com/Farama-Foundation/Minari/pull/269)
* Update README.md by @Tanmay692004 in [https://github.com/Farama-Foundation/Minari/pull/270](https://github.com/Farama-Foundation/Minari/pull/270)
* Fix: (In dataset creation tutorial) Register PointMaze_Medium-v3 and Correct env.maze Access by @mengyuest in [https://github.com/Farama-Foundation/Minari/pull/272](https://github.com/Farama-Foundation/Minari/pull/272)
* Fix incorrect path name on windows by @FlutteryEmbers in [https://github.com/Farama-Foundation/Minari/pull/278](https://github.com/Farama-Foundation/Minari/pull/278)
* JPEG encoding and decoding if the observation is an image by @gabrielemaraglino in [https://github.com/Farama-Foundation/Minari/pull/275](https://github.com/Farama-Foundation/Minari/pull/275)
* Update docs-test.yml by @younik in [https://github.com/Farama-Foundation/Minari/pull/280](https://github.com/Farama-Foundation/Minari/pull/280)
* fix minigrid observation decoding by @younik in [https://github.com/Farama-Foundation/Minari/pull/281](https://github.com/Farama-Foundation/Minari/pull/281)
* add atari docs, git clone command speedup by @younik in [https://github.com/Farama-Foundation/Minari/pull/283](https://github.com/Farama-Foundation/Minari/pull/283)
* fix: HF remote usage by @younik in [https://github.com/Farama-Foundation/Minari/pull/284](https://github.com/Farama-Foundation/Minari/pull/284)
* Add support for parquet storage by @rob-pitkin in [https://github.com/Farama-Foundation/Minari/pull/285](https://github.com/Farama-Foundation/Minari/pull/285)
* docs(readme): added a link to the workflow by @wakened2024 in [https://github.com/Farama-Foundation/Minari/pull/287](https://github.com/Farama-Foundation/Minari/pull/287)

### New Contributors

* @Tanmay692004 made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/270](https://github.com/Farama-Foundation/Minari/pull/270)
* @mengyuest made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/272](https://github.com/Farama-Foundation/Minari/pull/272)
* @FlutteryEmbers made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/278](https://github.com/Farama-Foundation/Minari/pull/278)
* @gabrielemaraglino made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/275](https://github.com/Farama-Foundation/Minari/pull/275)
* @rob-pitkin made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/285](https://github.com/Farama-Foundation/Minari/pull/285)
* @wakened2024 made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/287](https://github.com/Farama-Foundation/Minari/pull/287)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.5.2…v0.5.3](https://github.com/Farama-Foundation/Minari/compare/v0.5.2...v0.5.3)

## v0.5.2

*Released on 2024-12-09 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.5.2) - [PyPI](https://pypi.org/project/minari/0.5.2/)*

### Summary of changes

- New datasets on remote (BabyAI and MuJoCo).
- Support HuggingFace as remote (and switch from GCP to HF for default Farama remote).
- Support full path for `list`, `download`, and `show`, e.g. `minari list hf://farama-minari/minigrid`.
- Improve displayed information when listing datasets

### What’s Changed

* Fix pyarrow with big info & drop Gymnasium logger by @younik in [https://github.com/Farama-Foundation/Minari/pull/248](https://github.com/Farama-Foundation/Minari/pull/248)
* improve minari list remote performance by @younik in [https://github.com/Farama-Foundation/Minari/pull/249](https://github.com/Farama-Foundation/Minari/pull/249)
* auto update dataset size by @younik in [https://github.com/Farama-Foundation/Minari/pull/251](https://github.com/Farama-Foundation/Minari/pull/251)
* Test d3rlpy by @younik in [https://github.com/Farama-Foundation/Minari/pull/252](https://github.com/Farama-Foundation/Minari/pull/252)
* ENH: Support MultiDiscrete & MultiBinary by @younik in [https://github.com/Farama-Foundation/Minari/pull/253](https://github.com/Farama-Foundation/Minari/pull/253)
* Try multiprocessing on dataset docs generation by @younik in [https://github.com/Farama-Foundation/Minari/pull/254](https://github.com/Farama-Foundation/Minari/pull/254)
* Improve docs generation by @younik in [https://github.com/Farama-Foundation/Minari/pull/255](https://github.com/Farama-Foundation/Minari/pull/255)
* fix autogenerated by @younik in [https://github.com/Farama-Foundation/Minari/pull/256](https://github.com/Farama-Foundation/Minari/pull/256)
* add mujoco by @younik in [https://github.com/Farama-Foundation/Minari/pull/257](https://github.com/Farama-Foundation/Minari/pull/257)
* ENH: add HuggingFace support by @younik in [https://github.com/Farama-Foundation/Minari/pull/259](https://github.com/Farama-Foundation/Minari/pull/259)
* Rename key_path to token by @younik in [https://github.com/Farama-Foundation/Minari/pull/261](https://github.com/Farama-Foundation/Minari/pull/261)
* fix tutorials reqs by @younik in [https://github.com/Farama-Foundation/Minari/pull/262](https://github.com/Farama-Foundation/Minari/pull/262)
* ENH: add prefix support by @younik in [https://github.com/Farama-Foundation/Minari/pull/264](https://github.com/Farama-Foundation/Minari/pull/264)
* ENH: cli list with growing datasets by @younik in [https://github.com/Farama-Foundation/Minari/pull/266](https://github.com/Farama-Foundation/Minari/pull/266)
* ENH: Allow complete remote path for list, download and show by @younik in [https://github.com/Farama-Foundation/Minari/pull/267](https://github.com/Farama-Foundation/Minari/pull/267)
* add prefix CLI list by @younik in [https://github.com/Farama-Foundation/Minari/pull/268](https://github.com/Farama-Foundation/Minari/pull/268)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.5.1…v0.5.2](https://github.com/Farama-Foundation/Minari/compare/v0.5.1...v0.5.2)

## v0.5.1

*Released on 2024-10-09 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.5.1) - [PyPI](https://pypi.org/project/minari/0.5.1/)*

Small bug fixes & Python 3.12 support.

### What’s Changed

* fix dataset_id error on Windows by @kaixin96 in [https://github.com/Farama-Foundation/Minari/pull/239](https://github.com/Farama-Foundation/Minari/pull/239)
* fix unknown author appearance by @younik in [https://github.com/Farama-Foundation/Minari/pull/240](https://github.com/Farama-Foundation/Minari/pull/240)
* Fix: Avoid error when missing dataset dependency by @younik in [https://github.com/Farama-Foundation/Minari/pull/241](https://github.com/Farama-Foundation/Minari/pull/241)
* Update pre-commit by @younik in [https://github.com/Farama-Foundation/Minari/pull/244](https://github.com/Farama-Foundation/Minari/pull/244)
* Single step env by @alexdavey in [https://github.com/Farama-Foundation/Minari/pull/245](https://github.com/Farama-Foundation/Minari/pull/245)
* Add Python 3.12 support by @younik in [https://github.com/Farama-Foundation/Minari/pull/224](https://github.com/Farama-Foundation/Minari/pull/224)

### New Contributors

* @kaixin96 made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/239](https://github.com/Farama-Foundation/Minari/pull/239)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.5.0…v0.5.1](https://github.com/Farama-Foundation/Minari/compare/v0.5.0...v0.5.1)

## v0.5.0

*Released on 2024-08-29 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.5.0) - [PyPI](https://pypi.org/project/minari/0.5.0/)*

### Key changes

#### PyArrow support

Minari now supports PyArrow datasets. To create a new dataset using PyArrow, set the `data_format` flag to `arrow` during the creation of a `DataCollector` or while creating a dataset with a buffer. For example:

```default
env = DataCollector(env, data_format="arrow")
```

Loading a dataset doesn’t require any change, Minari will detect automatically the data format.

#### Namespaces

Datasets can now be grouped to create a more organized dataset hub. For example, current remote datasets, which are reproductions of the `D4RL` datasets, are grouped under a namespace called `D4RL`. We encourage grouping datasets based on the environment used to produce them, if applicable. For instance, the previously named `door-human-v2` dataset is now referenced as `D4RL/door/human-v2`. Multiple datasets are available in the `D4RL` group as well as in the `D4RL/door` subgroup, such as `D4RL/door/cloned-v2`. These grouped datasets can share metadata, enhancing their organization and accessibility.

For more information on creating and managing namespaces, please refer to the [documentation page](https://minari.farama.org/api/namespace/namespace/).

#### Support for other remotes

You can now set your own remote storage in Minari. Currently, only Google Cloud buckets are supported, but we plan to add support for other cloud services in the future. To configure your remote storage, set the `MINARI_REMOTE` environment variable, for example as follows:

```default
export MINARI_REMOTE=gcp://bucket-name
```

### Breaking changes

This release introduces a few breaking changes:

* The deprecated versioning of `DataCollector` has been removed. It can now only be imported as `DataCollector`, not as `DataCollectorV0`.
* `DataCollector` no longer supports `max_episode_step`.
* We remove the deprecated method `minari.create_dataset_from_collector_env`; use `DataCollector.create_dataset` instead.
* The naming convention has been changed as explained above. When using Minari 0.5.0, remote dataset names have been updated to adhere to the new convention.
* We renamed `total_timesteps` to `total_steps` to unify the naming across the library.

### Contributors

#### New contributors

* @tomekster made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/183](https://github.com/Farama-Foundation/Minari/pull/183)
* @cmmcirvin made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/196](https://github.com/Farama-Foundation/Minari/pull/196)
* @pseudo-rnd-thoughts made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/211](https://github.com/Farama-Foundation/Minari/pull/211)
* @JosephCarrino made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/218](https://github.com/Farama-Foundation/Minari/pull/218)
* @jamartinh made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/177](https://github.com/Farama-Foundation/Minari/pull/177)

#### Others contributors

@younik @alexdavey @enerrio

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.4.3…v0.5.0](https://github.com/Farama-Foundation/Minari/compare/v0.4.3...v0.5.0)

## v0.4.3

*Released on 2024-01-27 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.4.3) - [PyPI](https://pypi.org/project/minari/0.4.3/)*

### Minari 0.4.3 Release Notes

* small simple bug-fix: update lost infos in function create_dataset function by @im-Kitsch in [https://github.com/Farama-Foundation/Minari/pull/144](https://github.com/Farama-Foundation/Minari/pull/144)
* Refactor DataCollectorV0 and HDF5 dependencies isolation by @younik in [https://github.com/Farama-Foundation/Minari/pull/133](https://github.com/Farama-Foundation/Minari/pull/133)
* Add custom space serialization tutorial by @enerrio in [https://github.com/Farama-Foundation/Minari/pull/151](https://github.com/Farama-Foundation/Minari/pull/151)
* Add basic CI to test documentation (using pytest-markdown-docs) by @elliottower in [https://github.com/Farama-Foundation/Minari/pull/153](https://github.com/Farama-Foundation/Minari/pull/153)
* Add evaluation environment specs to dataset metadata by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/155](https://github.com/Farama-Foundation/Minari/pull/155)
* Add kwargs to recover_env by @younik in [https://github.com/Farama-Foundation/Minari/pull/161](https://github.com/Farama-Foundation/Minari/pull/161)
* Fix combine dataset attributes by @younik in [https://github.com/Farama-Foundation/Minari/pull/162](https://github.com/Farama-Foundation/Minari/pull/162)
* Add obs/act spaces when combining datasets by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/163](https://github.com/Farama-Foundation/Minari/pull/163)
* Run tests in a temporary Minari dataset dir by @alexdavey in [https://github.com/Farama-Foundation/Minari/pull/160](https://github.com/Farama-Foundation/Minari/pull/160)
* Mandatory spaces by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/164](https://github.com/Farama-Foundation/Minari/pull/164)
* Add minigrid docs by @younik in [https://github.com/Farama-Foundation/Minari/pull/165](https://github.com/Farama-Foundation/Minari/pull/165)
* Update pre-commit to check for all things gymnasium/pettingzoo does by @elliottower in [https://github.com/Farama-Foundation/Minari/pull/157](https://github.com/Farama-Foundation/Minari/pull/157)
* make env optional arg while creating from buffers by @avjmachine in [https://github.com/Farama-Foundation/Minari/pull/137](https://github.com/Farama-Foundation/Minari/pull/137)
* added dataset_size attribute to minari datasets by @shreyansjainn in [https://github.com/Farama-Foundation/Minari/pull/158](https://github.com/Farama-Foundation/Minari/pull/158)
* Improve README by @younik in [https://github.com/Farama-Foundation/Minari/pull/167](https://github.com/Farama-Foundation/Minari/pull/167)
* Deprecate create_dataset_from_collector_env by @avjmachine [https://github.com/Farama-Foundation/Minari/pull/169](https://github.com/Farama-Foundation/Minari/pull/169)
* Add minari show by @alexdavey [https://github.com/Farama-Foundation/Minari/pull/170](https://github.com/Farama-Foundation/Minari/pull/170)
* DataCollectorV0 -> DataCollector, deprecation warning by @younik [https://github.com/Farama-Foundation/Minari/pull/171](https://github.com/Farama-Foundation/Minari/pull/171)
* Add automatic seeding of Datacollector reset by @alexdavey [https://github.com/Farama-Foundation/Minari/pull/172](https://github.com/Farama-Foundation/Minari/pull/172)
* Adds infos to EpisodeData by @balisujohn @rodrigodelazcano @younik [https://github.com/Farama-Foundation/Minari/pull/132](https://github.com/Farama-Foundation/Minari/pull/132)

### New Contributors

* @avjmachine made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/137](https://github.com/Farama-Foundation/Minari/pull/137)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.4.2…v0.4.3](https://github.com/Farama-Foundation/Minari/compare/v0.4.2...v0.4.3)

## v0.4.2

*Released on 2023-10-09 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.4.2) - [PyPI](https://pypi.org/project/minari/0.4.2/)*

### Minari 0.4.2 Release Notes

* Ruggedizes list_local_datasets and adds basic tests for CLI by @grahamannett in [https://github.com/Farama-Foundation/Minari/pull/126](https://github.com/Farama-Foundation/Minari/pull/126)
* Fix actions with noise type and value needs to be within (low,high) by @grahamannett in [https://github.com/Farama-Foundation/Minari/pull/128](https://github.com/Farama-Foundation/Minari/pull/128)
* Load dataset with download option by @grahamannett in [https://github.com/Farama-Foundation/Minari/pull/130](https://github.com/Farama-Foundation/Minari/pull/130)
* Improve speed of list_remote_datasets by @balisujohn in [https://github.com/Farama-Foundation/Minari/pull/124](https://github.com/Farama-Foundation/Minari/pull/124)
* Improve MinariDataset sampling speed, fixes total_steps bug and adds test coverage by @balisujohn in [https://github.com/Farama-Foundation/Minari/pull/129](https://github.com/Farama-Foundation/Minari/pull/129)
* Update issue template by @younik in [https://github.com/Farama-Foundation/Minari/pull/139](https://github.com/Farama-Foundation/Minari/pull/139)
* Loose typing_extensions dependency by @im-Kitsch in [https://github.com/Farama-Foundation/Minari/pull/148](https://github.com/Farama-Foundation/Minari/pull/148)

### New Contributors

* @grahamannett made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/126](https://github.com/Farama-Foundation/Minari/pull/126)
* @im-Kitsch made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/148](https://github.com/Farama-Foundation/Minari/pull/148)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.4.1…v0.4.2](https://github.com/Farama-Foundation/Minari/compare/v0.4.1...v0.4.2)

## v0.4.1

*Released on 2023-07-19 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.4.1) - [PyPI](https://pypi.org/project/minari/0.4.1/)*

### v0.4.1 Release Notes

Bugfix: Adds `packaging` as a dependency for Minari in [https://github.com/Farama-Foundation/Minari/pull/121](https://github.com/Farama-Foundation/Minari/pull/121).

## v0.4.0

*Released on 2023-07-19 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.4.0) - [PyPI](https://pypi.org/project/minari/0.4.0/)*

### v0.4.0 Release Notes

Important changes from this PR include the move away from observation and action flattening, the move to explicitly and fully support `Dict`, `Tuple`, `Box`, `Discrete`, and `Text` spaces, and the move to explicit dataset versioning. Additionally, we have added support for using a subset of an environment’s action/observation spaces when creating a dataset.

Finally, we have released new versions of each dataset to make them compliant with our new dataset format. This includes all the changes listed in the “Dataset Updates” section of the release notes.

We have two new tutorials:

* [Creating datasets with subset of observation space of environment](https://minari.farama.org/tutorials/dataset_creation/observation_space_subseting/)
* [Behavior cloning with rl_zoo3 and PyTorch `DataLoader`](https://minari.farama.org/tutorials/using_datasets/behavioral_cloning/)

#### Unflattened `Dict` and `Tuple` space support

The following exerpt from our documentation shows how unflattened `gymnasium.spaces.Dict` and `gymnasium.spaces.Tuple` are now supported.

In the case where, the observation space is a relatively complex `Dict` space with the following definition:

```default
spaces.Dict(
    {
        "component_1": spaces.Box(low=-1, high=1, dtype=np.float32),
        "component_2": spaces.Dict(
            {
                "subcomponent_1": spaces.Box(low=2, high=3, dtype=np.float32),
                "subcomponent_2": spaces.Box(low=4, high=5, dtype=np.float32),
            }
        ),
    }
)
```

and the action space is `Box` space, the resulting `HDF5` file will end up looking as follows:

:page_facing_up: main_data.hdf5
├ :file_folder: episode_0
│   ├ :file_folder: observations
│   │   ├ :floppy_disk: component_1
│   │   └ :file_folder: component_2
│   │      ├ :floppy_disk: subcomponent_1
│   │      └ :floppy_disk: subcomponent_2
│   ├ :floppy_disk: actions
│   ├ :floppy_disk: terminations
│   ├ :floppy_disk: truncations
│   ├ :floppy_disk: rewards
│   ├ :file_folder: infos
│   │   ├ :floppy_disk: infos_datasets
│   │   └ :file_folder: infos_subgroup
│   │      └ :floppy_disk: more_datasets
│   └ :file_folder: additional_groups
│       └ :floppy_disk: additional_datasets
├ :file_folder: episode_1
├ :file_folder: episode_2
│
└ :file_folder: last_episode_id

Similarly, consider the case where we have a `Box` space as an observation space and a relatively complex `Tuple` space as an action space with the following definition:

```default
spaces.Tuple(
    (
        spaces.Box(low=2, high=3, dtype=np.float32),
        spaces.Tuple(
            (
                spaces.Box(low=2, high=3, dtype=np.float32),
                spaces.Box(low=4, high=5, dtype=np.float32),
            )
        ),
    )
)
```

In this case, the resulting Minari dataset `HDF5` file will end up looking as follows:

:page_facing_up: main_data.hdf5
├ :file_folder: episode_0
│   ├ :floppy_disk: observations
│   ├ :file_folder: actions
│   │   ├ :floppy_disk: \_index_0
│   │   └ :file_folder: \_index_1
│   │      ├ :floppy_disk: \_index_0
│   │      └ :floppy_disk: \_index_0
│   ├ :floppy_disk: terminations
│   ├ :floppy_disk: truncations
│   ├ :floppy_disk: rewards
│   ├ :file_folder: infos
│   │   ├ :floppy_disk: infos_datasets
│   │   └ :file_folder: infos_subgroup
│   │      └ :floppy_disk: more_datasets
│   └ :file_folder: additional_groups
│       └ :floppy_disk: additional_datasets
├ :file_folder: episode_1
├ :file_folder: episode_2
│
└ :file_folder: last_episode_id

#### EpisodeData: Data format when sampling episodes

Episodes are now sampled as `EpisodeData` Instances that comply with the following format:

| Field             | Type                                  | Description                                                   |
|-------------------|---------------------------------------|---------------------------------------------------------------|
| `id`              | `np.int64`                            | ID of the episode.                                            |
| `seed`            | `np.int64`                            | Seed used to reset the episode.                               |
| `total_timesteps` | `np.int64`                            | Number of timesteps in the episode.                           |
| `observations`    | `np.ndarray`, `list`, `tuple`, `dict` | Observations for each timestep including initial observation. |
| `actions`         | `np.ndarray`, `list`, `tuple`, `dict` | Actions for each timestep.                                    |
| `rewards`         | `np.ndarray`                          | Rewards for each timestep.                                    |
| `terminations`    | `np.ndarray`                          | Terminations for each timestep.                               |
| `truncations`     | `np.ndarray`                          | Truncations for each timestep.                                |

#### Breaking Changes

* Changed dataset format to support storing unflattened spaces and also subset spaces by @rodrigodelazcano, @balisujohn, and @younik in [https://github.com/Farama-Foundation/Minari/pull/77](https://github.com/Farama-Foundation/Minari/pull/77)
* Refactored `minari_dataset.py` to not use h5py directly. This meant moving public function `clear_episode_buffer` to `minari_storage.py` by @balisujohn in [https://github.com/Farama-Foundation/Minari/pull/101](https://github.com/Farama-Foundation/Minari/pull/101)
* Removed Python 3.7 compatibility due to EOL by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/107](https://github.com/Farama-Foundation/Minari/pull/107)

#### New Features

* Added Python 3.11 support by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/73](https://github.com/Farama-Foundation/Minari/pull/73)
* Reorganized tests and added more thorough testing of `MinariStorage` by @balisujohn in [https://github.com/Farama-Foundation/Minari/pull/75](https://github.com/Farama-Foundation/Minari/pull/75)
* Added option to copy data(instead of reference based copy) when combining datasets  by @Howuhh in [https://github.com/Farama-Foundation/Minari/pull/82](https://github.com/Farama-Foundation/Minari/pull/82)
* Fail with a descriptive error if dataset env base library not installed by @shreyansjainn in [https://github.com/Farama-Foundation/Minari/pull/86](https://github.com/Farama-Foundation/Minari/pull/86)
* Made `EpisodeData` into a dataclass by @younik in [https://github.com/Farama-Foundation/Minari/pull/88](https://github.com/Farama-Foundation/Minari/pull/88)
* Added `force_download` flag for locally existing datasets by @shreyansjainn in [https://github.com/Farama-Foundation/Minari/pull/90](https://github.com/Farama-Foundation/Minari/pull/90)
* Added support for text spaces by @younik in [https://github.com/Farama-Foundation/Minari/pull/99](https://github.com/Farama-Foundation/Minari/pull/99)
* Added `minari.get_normalized_scores` that follows the evaluation process in the D4RL datasets. by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/110](https://github.com/Farama-Foundation/Minari/pull/110)
* Added code to support Minari dataset version specifiers by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/107](https://github.com/Farama-Foundation/Minari/pull/107)

#### Bug Fixes

* Fixed path printing in the CLI(previously incorrect) by @Howuhh in [https://github.com/Farama-Foundation/Minari/pull/83](https://github.com/Farama-Foundation/Minari/pull/83)
* Copy infos from the previous episode if truncated or terminated without reset by @Howuhh in [https://github.com/Farama-Foundation/Minari/pull/96](https://github.com/Farama-Foundation/Minari/pull/96)
* Ignore hidden files when listing local datasets by @enerrio [https://github.com/Farama-Foundation/Minari/pull/104](https://github.com/Farama-Foundation/Minari/pull/104)
* `h5py` group creation bug fix by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/111](https://github.com/Farama-Foundation/Minari/pull/111)

#### Documentation Changes

* Adding a table describing supported action and oibservation spaces by @tohsin in [https://github.com/Farama-Foundation/Minari/pull/84](https://github.com/Farama-Foundation/Minari/pull/84)
* Adds test instructions to contributing.MD by @shreyansjainn in [https://github.com/Farama-Foundation/Minari/pull/86](https://github.com/Farama-Foundation/Minari/pull/86)
* Adds installation instructions to basic usage section of doc and also doc build instructions to documentation by @enerrio in [https://github.com/Farama-Foundation/Minari/pull/105](https://github.com/Farama-Foundation/Minari/pull/105)
* Added tutorial for space subsetting by @Bamboofungus in [https://github.com/Farama-Foundation/Minari/pull/108](https://github.com/Farama-Foundation/Minari/pull/108)
* Added description of `EpisodeData` to documentation by @enerrio in [https://github.com/Farama-Foundation/Minari/pull/109](https://github.com/Farama-Foundation/Minari/pull/109)
* Improved background about PID control in pointmaze dataset creation tutorial by @tohsin in [https://github.com/Farama-Foundation/Minari/pull/95](https://github.com/Farama-Foundation/Minari/pull/95)
* Docs now show serialized dataset spaces by @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/116](https://github.com/Farama-Foundation/Minari/pull/116)
* Adds behavior cloning tutorial with Minari and PyTorch`DataLoader` by @younik in [https://github.com/Farama-Foundation/Minari/pull/102](https://github.com/Farama-Foundation/Minari/pull/102)

#### Misc Changes

* Added a citation.cff file  by @rodrigodelazcano
* Fixed some typos and type annotations, slightly ruggedized datacollector by @RedTachyon in [https://github.com/Farama-Foundation/Minari/pull/52](https://github.com/Farama-Foundation/Minari/pull/52)
* Froze pyright in pre-commit to version 1.1.305 by @balisujohn
* Updated dataset used in readme example by @shreyansjainn in [https://github.com/Farama-Foundation/Minari/pull/80](https://github.com/Farama-Foundation/Minari/pull/80)
* Corrected readme example by @younik in [https://github.com/Farama-Foundation/Minari/pull/87](https://github.com/Farama-Foundation/Minari/pull/87)
* Added check to make sure observations and actions were in the right space in `MinariStorage` instances by @balisujohn in [https://github.com/Farama-Foundation/Minari/pull/92](https://github.com/Farama-Foundation/Minari/pull/92)
* Ruggedized `list_remote_datasets` by @balisujohn in [https://github.com/Farama-Foundation/Minari/pull/93](https://github.com/Farama-Foundation/Minari/pull/93)
* Added pre-commit and code-style black badges by @elliottower in [https://github.com/Farama-Foundation/Minari/pull/112](https://github.com/Farama-Foundation/Minari/pull/112)

#### Dataset Updates

v1 versions of each provided dataset have been released and new dataset format has the following changes.

* Observation and action flattening have been removed for pointmaze datasets, as arbitrary nesting of `Dict` and `Tuple` spaces is now supported with the new dataset format.
* v1 and subsequent datasets now have `action_space` and `observation_space` fields which store a serialized representation of the observation and action spaces used for observations and actions in the dataset. It’s important to note that this can be different from the spaces of the gymnasium environment mentioned in the dataset spec.
* v1 and subsequent datasets  have the `minari_version` field which specify with which versions of Minari they are compatible.
* v1 pointmaze datasets copies the last info to the next episode as fixed in [https://github.com/Farama-Foundation/Minari/pull/96](https://github.com/Farama-Foundation/Minari/pull/96)

## v0.3.1

*Released on 2023-05-19 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.3.1) - [PyPI](https://pypi.org/project/minari/0.3.1/)*

### v0.3.1 Release notes

Minor release for fixing the following bugs:

* Fix combining multiple datasets . Use the `h5py` method `dataset.attrs.modify()` to update the `"author"` and `"author_email"` metadata attributes. Also added CI tests. @Howuhh in [https://github.com/Farama-Foundation/Minari/pull/60](https://github.com/Farama-Foundation/Minari/pull/60)
* Fix `.github/workflows/build-docs-version.yml`. The workflow was missing to run the dataset documentation generation file `python docs/_scripts/gen_dataset_md.py` as well as the `SPHINX_GITHUB_CHANGELOG_TOKEN` environment variable. @rodrigodelazcano in [https://github.com/Farama-Foundation/Minari/pull/71](https://github.com/Farama-Foundation/Minari/pull/71)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/v0.3.0…v0.3.1](https://github.com/Farama-Foundation/Minari/compare/v0.3.0...v0.3.1)

## v0.3.0

*Released on 2023-05-17 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/v0.3.0) - [PyPI](https://pypi.org/project/minari/0.3.0/)*

### v0.3.0: Minari is ready for testing

#### **Minari 0.3.0 Release Notes:**

For this beta release Minari has experienced considerable changes from its past `v0.2.2` version. As a major refactor, the C source code and Cython dependency have been removed in favor of a pure Python API in order to reduce code complexity. If we require a more efficient API in the future we will explore the use of C.

Apart from the API changes and new features we are excited to include the first official Minari datasets which have been re-created from the D4RL project.

The documentation page at [https://minari.farama.org/](https://minari.farama.org/), has also been updated with the latest changes.

We are constantly developing this library. Please don’t hesitate to open a GitHub issue or reach out to us directly. Your ideas and contributions are highly appreciated and will help shape the future of this library. Thank you for using our library!

#### New Features and Improvements

##### Dataset File Format

We are keeping the [HDF5](https://www.hdfgroup.org/solutions/hdf5/) file format to store the Minari datasets. However, the internal structure of the datasets has been modified. The data is now stored in a per episode basis. Each Minari dataset has a minimum of one HDF5 file (:page_facing_up:, `main_data.hdf5`). In the dataset file,  the collected transitions are separated by episode groups (:file_folder:) that contain 5 required datasets(:floppy_disk:) : `observations`, `actions`, `terminations`, `truncations`, and `rewards`. Other optional group and dataset collections can be included in each episode; such is the case of the `infos` step return. This structure allows us to store [metadata](https://minari.farama.org/main/content/dataset_standards/#default-dataset-metadata) for each episode.

:page_facing_up: main_data.hdf5
├ :file_folder: episode_id
│   ├ :floppy_disk: observations
│   ├ :floppy_disk: actions
│   ├ :floppy_disk: terminations
│   ├ :floppy_disk: truncations
│   ├ :floppy_disk: rewards
│   ├ :file_folder: infos
│   │   ├ :floppy_disk: info datasets
│   │   └ :file_folder: info subgroup
│   │      └ :floppy_disk: info subgroup dataset
│   └ :file_folder: extra dataset group
│       └ :floppy_disk: extra datasets
└ :file_folder: next_episode_id

##### MinariDataset

When [loading](https://minari.farama.org/main/content/basic_usage/#using-minari-datasets) a dataset, the [MinariDataset](https://minari.farama.org/main/api/minari_dataset/minari_dataset/) object now delegates the HDF5 file access to a [MinariStorage](https://github.com/Farama-Foundation/Minari/blob/901235974ca69b175ddb7de4faff40dba4b13ede/minari/dataset/minari_storage.py#L12) object. The  [MinariDataset](https://minari.farama.org/main/api/minari_dataset/minari_dataset/) provides new methods ([`MinariDataset.sample_episodes()`](https://minari.farama.org/main/api/minari_dataset/minari_dataset/#minari.MinariDataset.sample_episodes)([https://github.com/Farama-Foundation/Minari/pull/34](https://github.com/Farama-Foundation/Minari/pull/34)) and [`MinariDataset.iterate_episodes()`](https://minari.farama.org/main/api/minari_dataset/minari_dataset/#minari.MinariDataset.iterate_episodes)([https://github.com/Farama-Foundation/Minari/pull/54](https://github.com/Farama-Foundation/Minari/pull/54))) to retrieve [EpisodeData](https://minari.farama.org/main/api/minari_dataset/episode_data/) from the available episode indices in the dataset.

**NOTE**: for now the user is in charge of creating their own replay buffers with the provided episode [sampling methods](https://minari.farama.org/main/content/basic_usage/#sampling-episodes). We are currently working on creating standard replay buffers ([https://github.com/Farama-Foundation/Minari/pull/55](https://github.com/Farama-Foundation/Minari/pull/55)) and making Minari datasets compatible with other learning Offline RL libraries.

The available episode indices can be filtered using metadata or other information from the episodes HDF5 datasets with  [`MinariDataset.filter_episodes(condition: Callable[[h5py.Group], bool])`](https://minari.farama.org/main/api/minari_dataset/minari_dataset/#minari.MinariDataset.filter_episodes)([https://github.com/Farama-Foundation/Minari/pull/34](https://github.com/Farama-Foundation/Minari/pull/34)).

```default
dataset = minari.load_dataset("door-human-v0")

print(f'TOTAL EPISODES ORIGINAL DATASET: {dataset.total_episodes}')

# get episodes with mean reward greater than 2
filter_dataset = dataset.filter_episodes(lambda episode: episode["rewards"].attrs.get("mean") > 2)

print(f'TOTAL EPISODES FILTER DATASET: {filter_dataset.total_episodes}')
```

```default
>>> TOTAL EPISODES ORIGINAL DATASET: 25
>>> TOTAL EPISODES FILTER DATASET: 18
```

The episodes in a [MinariDataset](https://minari.farama.org/main/api/minari_dataset/minari_dataset/) can also be splitted into smaller sub-datasets with [`minari.split_dataset(dataset: MinariDataset, sizes: List[int], seed: int | None = None)`](https://minari.farama.org/main/api/minari_functions/#split-minari-dataset)([https://github.com/Farama-Foundation/Minari/pull/34](https://github.com/Farama-Foundation/Minari/pull/34)).

```default
dataset = minari.load_dataset("door-human-v0")

split_datasets = minari.split_dataset(dataset, sizes=[20, 5], seed=123)

print(f'TOTAL EPISODES FIRST SPLIT: {split_datasets[0].total_episodes}')
print(f'TOTAL EPISODES SECOND SPLIT: {split_datasets[1].total_episodes}')
```

```default
>>> TOTAL EPISODES FIRST SPLIT: 20
>>> TOTAL EPISODES SECOND SPLIT: 5
```

Finally,  Gymnasium release [`v0.28.0`](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.28.0) made possible the conversion of the environment’s [`EnvSpec`](https://gymnasium.farama.org/api/registry/#gymnasium.envs.registration.EnvSpec) to a `json` dictionary. This allowed Minari to “safe” the description of the environment used to generate the dataset into the HDF5 file for later recovery through: [`MinariDataset.recover_environment()`](https://minari.farama.org/main/api/minari_dataset/minari_dataset/#minari.MinariDataset.recover_environment) ([https://github.com/Farama-Foundation/Minari/pull/31](https://github.com/Farama-Foundation/Minari/pull/31)). **NOTE**: the [`entry_point`](https://gymnasium.farama.org/api/registry/#core-variables) of the environment must be available, i.e. to recover the environment from `door-human-v0` dataset, the [`gymnasium-robotics`](https://robotics.farama.org/) library must be installed.

##### Dataset Creation ([https://github.com/Farama-Foundation/Minari/pull/31](https://github.com/Farama-Foundation/Minari/pull/31))

We are facilitating the logging of environment data by providing a Gymnasium environment wrapper,  [`DataCollectorV0`](https://minari.farama.org/main/api/data_collector/#minari-datacollectorv0). This wrapper buffers the parameters from a Gymnasium [step](https://gymnasium.farama.org/api/env/#gymnasium.Env.step) transition. The [`DataCollectorV0`](https://minari.farama.org/main/api/data_collector/#minari-datacollectorv0) is also memory efficient by providing a step/episode scheduler to cache the recorded data. In addition, this wrapper can be initialized with two custom callbacks:

- [`StepDataCallback`](https://minari.farama.org/main/api/data_collector_callbacks/step_data_callback/) - This callback automatically flattens [Dictionary](https://gymnasium.farama.org/api/spaces/composite/#gymnasium.spaces.Dict) or [Tuple](https://gymnasium.farama.org/api/spaces/composite/#gymnasium.spaces.Tuple) observation/action spaces (this functionality will be removed in a future release following the suggestions of [https://github.com/Farama-Foundation/Minari/issues/57](https://github.com/Farama-Foundation/Minari/issues/57)). This class can be overridden to store additional environment data.
- [`EpisodeMetadataCallback`](https://minari.farama.org/main/api/data_collector_callbacks/episode_metadata_callback/) - This callback adds metadata to each recorded episode. For now automatic metadata will be added to the rewards dataset of each episode. It can also be overridden to include additional metadata.

To save the Minari dataset in disk with a specific dataset `id` two functions are provided. If the data is collected by wrapping the environment with a [`DataCollectorV0`](https://minari.farama.org/main/api/data_collector/#minari-datacollectorv0), use [`minari.create_dataset_from_collector_env`](https://minari.farama.org/main/api/minari_functions/#minari.create_dataset_from_collector_env). Otherwise you can collect the episode trajectories with dictionary collection buffers and use [`minari.create_dataset_from_buffers`](https://minari.farama.org/main/api/minari_functions/#minari.create_dataset_from_buffers).

This functions return a `MinariDataset` object which can be used to checkpoint the data collection process to later append more data with
[`MinariDataset.update_dataset_from_collector_env(collector_env: DataCollectorV0)`](https://minari.farama.org/main/api/minari_dataset/minari_dataset/#minari.MinariDataset.update_dataset_from_collector_env).

```default
import minari
import gynasium as gym

env = gym.make('CartPole-v1')   
collector_env = minari.DataCollectorV0(env)

dataset_id = 'cartpole-test-v0'

# Collect 1000 episodes for the dataset
for n_step in range(1000):
	collector_env.reset(seed=123)
	while True:
    	action = collector_env.action_space.sample()
    	obs, rew, terminated, truncated, info = collector_env.step(action)
    	if terminated or truncated:
         	break

	# Checkpoint data after each 100 episodes
	if (n_step + 1) % 100 == 0:
    	# If the Minari dataset id does not exist create a new dataset, otherwise update the existing one
    	if dataset_id not in minari.list_local_datasets():
        	dataset = minari.create_dataset_from_collector_env(collector_env=collector_env, dataset_id=dataset_id)
    	else:
        	dataset.update_dataset_from_collector_env(collector_env)
```

We provide a curated tutorial in the documentation on how to use these dataset creation tools: [https://minari.farama.org/main/tutorials/dataset_creation/point_maze_dataset/#sphx-glr-tutorials-dataset-creation-point-maze-dataset-py](https://minari.farama.org/main/tutorials/dataset_creation/point_maze_dataset/#sphx-glr-tutorials-dataset-creation-point-maze-dataset-py)

Finally, multiple existent datasets can be combined into a larger dataset. This requires that the datasets to be combined have the same observation/action space as well as the same `EnvSpec` (except for the [`max_episode_steps`](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.TimeLimit) argument for which the largest will be selected among all the datasets)

Multiple already existent Minari datasets can be combined under a different name as follows:

```default
dataset_v1 = minari.load_dataset('dataset-v1')
dataset_v2 = minari.load_dataset('dataset-v2')

dataset_v3 = minari.combine_datasets(datasets_to_combine = [dataset_v1, dataset_v2], new_dataset_id = 'dataset-v3')
```

##### CLI

To improve accessibility to the remote public datasets, we are also including a [CLI](https://minari.farama.org/main/content/minari_cli/) tool with commands to list, download, and upload Minari datasets.

#### New Public Datasets

Bellow is a list of new available dataset ids from different Gymnasium environments. These datasets have been re-created from the original [D4RL](https://sites.google.com/view/d4rl-anonymous/) project.

##### [AdroitHandDoor-v1](https://robotics.farama.org/envs/adroit_hand/adroit_door/):

- [door-human-v0](https://minari.farama.org/main/datasets/door/human/)
- [door-expert-v0](https://minari.farama.org/main/datasets/door/expert/)
- [door-cloned-v0](https://minari.farama.org/main/datasets/door/cloned/)

##### [AdroitHandHammer-v1](https://robotics.farama.org/envs/adroit_hand/adroit_hammer/)

- [hammer-human-v0](https://minari.farama.org/main/datasets/hammer/human/)
- [hammer-expert-v0](https://minari.farama.org/main/datasets/hammer/expert/)
- [hammer-cloned-v0](https://minari.farama.org/main/datasets/hammer/cloned/)

##### [AdroitHandPen-v1](https://robotics.farama.org/envs/adroit_hand/adroit_pen/)

- [pen-human-v0](https://minari.farama.org/main/datasets/pen/human/)
- [pen-expert-v0](https://minari.farama.org/main/datasets/pen/expert/)
- [pen-cloned-v0](https://minari.farama.org/main/datasets/pen/cloned/)

##### [AdroitHandRelocate-v1](https://robotics.farama.org/envs/adroit_hand/adroit_relocate/)

- [relocate-human-v0](https://minari.farama.org/main/datasets/relocate/human/)
- [relocate-expert-v0](https://minari.farama.org/main/datasets/relocate/expert/)
- [relocate-cloned-v0](https://minari.farama.org/main/datasets/relocate/cloned/)

##### [PointMaze](https://robotics.farama.org/envs/maze/point_maze/)

- [pointmaze-umaze-v0](https://minari.farama.org/main/datasets/pointmaze/umaze/)
- [pointmaze-umaze-dense-v0](https://minari.farama.org/main/datasets/pointmaze/umaze-dense/)
- [pointmaze-open-v0](https://minari.farama.org/main/datasets/pointmaze/open/)
- [pointmaze-open-dense-v0](https://minari.farama.org/main/datasets/pointmaze/open-dense/)
- [pointmaze-medium-v0](https://minari.farama.org/main/datasets/pointmaze/medium/)
- [pointmaze-medium-dense-v0](https://minari.farama.org/main/datasets/pointmaze/medium-dense/)
- [pointmaze-large-v0](https://minari.farama.org/main/datasets/pointmaze/large/)
- [pointmaze-large-dense-v0](https://minari.farama.org/main/datasets/pointmaze/large-dense/)

##### [FrankaKitchen-v1](https://robotics.farama.org/envs/franka_kitchen/)

- [kitchen-partial-v0](https://minari.farama.org/main/datasets/kitchen/partial/)
- [kitchen-complete-v0](https://minari.farama.org/main/datasets/kitchen/complete/)
- [kitchen-mixed-v0](https://minari.farama.org/main/datasets/kitchen/mixed/)

## 0.2.2

*Released on 2023-01-04 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/0.2.2) - [PyPI](https://pypi.org/project/minari/0.2.2/)*

### What’s Changed

* Minari rename by @WillDudley in [https://github.com/Farama-Foundation/Minari/pull/8](https://github.com/Farama-Foundation/Minari/pull/8)
* Environment name by @WillDudley in [https://github.com/Farama-Foundation/Minari/pull/11](https://github.com/Farama-Foundation/Minari/pull/11)
* update naming conventions by @WillDudley in [https://github.com/Farama-Foundation/Minari/pull/13](https://github.com/Farama-Foundation/Minari/pull/13)
* allow nonetypes of codelink, author and email by @WillDudley in [https://github.com/Farama-Foundation/Minari/pull/12](https://github.com/Farama-Foundation/Minari/pull/12)
* Environment stack by @WillDudley in [https://github.com/Farama-Foundation/Minari/pull/14](https://github.com/Farama-Foundation/Minari/pull/14)
* PR tests by @WillDudley in [https://github.com/Farama-Foundation/Minari/pull/22](https://github.com/Farama-Foundation/Minari/pull/22)
* import_bugfix by @WillDudley in [https://github.com/Farama-Foundation/Minari/pull/26](https://github.com/Farama-Foundation/Minari/pull/26)
* Add docs versioning by @mgoulao in [https://github.com/Farama-Foundation/Minari/pull/28](https://github.com/Farama-Foundation/Minari/pull/28)

### New Contributors

* @mgoulao made their first contribution in [https://github.com/Farama-Foundation/Minari/pull/28](https://github.com/Farama-Foundation/Minari/pull/28)

**Full Changelog**: [https://github.com/Farama-Foundation/Minari/compare/0.1.0…0.2.2](https://github.com/Farama-Foundation/Minari/compare/0.1.0...0.2.2)

## 0.1.0

*Released on 2022-11-04 - [GitHub](https://github.com/Farama-Foundation/Minari/releases/tag/0.1.0) - [PyPI](https://pypi.org/project/minari/0.1.0/)*

### What’s Changed

* init structure by @WillDudley in [https://github.com/Farama-Foundation/Kabuki/pull/3](https://github.com/Farama-Foundation/Kabuki/pull/3)
* remove residual PZ files by @WillDudley in [https://github.com/Farama-Foundation/Kabuki/pull/4](https://github.com/Farama-Foundation/Kabuki/pull/4)
* precommit by @WillDudley in [https://github.com/Farama-Foundation/Kabuki/pull/5](https://github.com/Farama-Foundation/Kabuki/pull/5)
* Wd/mdp dataset by @WillDudley in [https://github.com/Farama-Foundation/Kabuki/pull/6](https://github.com/Farama-Foundation/Kabuki/pull/6)

### New Contributors

* @WillDudley made their first contribution in [https://github.com/Farama-Foundation/Kabuki/pull/3](https://github.com/Farama-Foundation/Kabuki/pull/3)

**Full Changelog**: [https://github.com/Farama-Foundation/Kabuki/commits/0.1.0](https://github.com/Farama-Foundation/Kabuki/commits/0.1.0)
