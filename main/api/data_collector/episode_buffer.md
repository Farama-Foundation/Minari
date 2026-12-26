# EpisodeBuffer

## minari.data_collector.EpisodeBuffer

### *class* minari.data_collector.EpisodeBuffer(id: int | None = None, seed: int | None = None, options: dict | None = None, observations: list | dict | tuple | ndarray | None = None, actions: list | dict | tuple | ndarray | None = None, rewards: list | ndarray = <factory>, terminations: list | ndarray = <factory>, truncations: list | ndarray = <factory>, infos: dict | None = None)

Contains the data of a single episode.

Completed episodes can use NumPy arrays. For incremental collection with
add_step_data, keep rewards, terminations and truncations as lists.

### Attributes

#### EpisodeBuffer.id *: int | None* *= None*

#### EpisodeBuffer.seed *: int | None* *= None*

#### EpisodeBuffer.observations *: list | dict | tuple | ndarray | None* *= None*

#### EpisodeBuffer.actions *: list | dict | tuple | ndarray | None* *= None*

#### EpisodeBuffer.rewards *: list | ndarray*

#### EpisodeBuffer.terminations *: list | ndarray*

#### EpisodeBuffer.truncations *: list | ndarray*

#### EpisodeBuffer.infos *: dict | None* *= None*

### Methods

### minari.data_collector.EpisodeBuffer.add_step_data(self, step_data: [StepData](../minari_dataset/step_data.md#minari.StepData)) → [EpisodeBuffer](#minari.data_collector.EpisodeBuffer)

Add step data dictionary to episode buffer.

* **Parameters:**
  **step_data** ([*StepData*](../minari_dataset/step_data.md#minari.StepData)) – dictionary with data for a single step
* **Returns:**
  **EpisodeBuffer** – episode buffer with appended data
* **Raises:**
  **TypeError** – If rewards, terminations or truncations are not lists.

### minari.data_collector.EpisodeBuffer.\_\_len_\_(self) → int

Buffer length.
