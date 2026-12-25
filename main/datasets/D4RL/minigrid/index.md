# MiniGrid

Dataset generated from the [MiniGrid-FourRooms environment](https://minigrid.farama.org/environments/minigrid/FourRoomsEnv/). The objective of the agent is to reach a goal position in a gridworld.
We regenerate the dataset of [D4RL](https://github.com/Farama-Foundation/D4RL/wiki/Tasks#minigrid-fourrooms) for full reproducibility, using a random policy and an expert policy that navigates straight to the goal.

## References

[1] Fu, Justin, et al. ‘D4RL: Datasets for Deep Data-Driven Reinforcement Learning’. CoRR, vol. abs/2004.07219, 2020, https://arxiv.org/abs/2004.07219.

## Content

| ID                                                                                | Description                                                                                               |
|-----------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| <a href="fourrooms-random-v0" title="fourrooms-random-v0">fourrooms-random-v0</a> | This dataset was generated sampling random actions from the action space.                                 |
| <a href="fourrooms-v0" title="fourrooms-v0">fourrooms-v0</a>                      | This dataset was generated using an expert policy with full observability that goes straight to the goal. |
