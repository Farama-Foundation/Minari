# Random

## Description

Episodes of Tradefloor/Portfolio-v0 (preset pt-v22, tradefloor 0.12.0), one per market, seeds 256 to 1255, acted by random. The markets are simulated. Rebuild any episode with env.reset(seed=s).

## Dataset Specs

|                           |                                                                                          |
|---------------------------|------------------------------------------------------------------------------------------|
| Total Steps               | 120000                                                                                   |
| Total Episodes            | 1000                                                                                     |
| Dataset Observation Space | `Box(-inf, inf, (17,), float64)`                                                         |
| Dataset Action Space      | `Box(0.0, 1.0, (9,), float64)`                                                           |
| Algorithm                 | random actions, seed 0 (tradefloor.rl.random_actions)                                    |
| Author                    | tradefloor                                                                               |
| Email                     | Not provided                                                                             |
| Code Permalink            | [https://github.com/simoncoombes/tradefloor](https://github.com/simoncoombes/tradefloor) |
| Minari Version            | `0.6.0` (supported)                                                                      |
| Download                  | `minari download tradefloor/portfolio/random-v0`                                         |

## Environment Specs

The following table rows correspond to the Gymnasium environment specifications used to generate the dataset.
To read more about what each parameter means you can have a look at the Gymnasium documentation [https://gymnasium.farama.org/api/registry/#gymnasium.envs.registration.EnvSpec](https://gymnasium.farama.org/api/registry/#gymnasium.envs.registration.EnvSpec)

This environment can be recovered from the Minari dataset as follows:

```default
import minari

dataset = minari.load_dataset('hf://tradefloordev/tradefloor/portfolio/random-v0')
env  = dataset.recover_environment()
```

## Evaluation Environment Specs

This environment can be recovered from the Minari dataset as follows:

```default
import minari

dataset = minari.load_dataset('hf://tradefloordev/tradefloor/portfolio/random-v0')
eval_env  = dataset.recover_environment(eval_env=True)
```
