from dataclasses import replace

import gymnasium as gym
from gymnasium.envs.registration import EnvSpec


class EnvSpecError(ValueError):
    """The saved environment cannot be reconstructed from the local registry."""


def parse_env_spec(spec: str) -> EnvSpec:
    """Read an environment spec stored in the metadata of a dataset."""
    spec = (  # for gymnasium 1.0.0 compatibility
        spec.replace('"order_enforce": true,', "")
        .replace('"apply_api_compatibility": false,', "")
        .replace('"autoreset": false, ', "")
    )
    return EnvSpec.from_json(spec)


def resolve_env_spec(spec: EnvSpec, *, for_spaces: bool = False) -> EnvSpec:
    """Resolve executable parts of a dataset spec from the local Gymnasium registry."""
    # Look up the exact ID without Gymnasium's module imports or version selection.
    registered = gym.registry.get(spec.id)
    if registered is None:
        raise EnvSpecError(
            f"Environment {spec.id!r} is not registered in Gymnasium. "
            "Register it from a trusted source before using it."
        )
    if spec.entry_point != registered.entry_point:
        raise EnvSpecError(
            f"Environment {spec.id!r} has a different entry point from its registration."
        )
    # Older recordings may predate the registered vector implementation.
    if (
        spec.vector_entry_point is not None
        and spec.vector_entry_point != registered.vector_entry_point
    ):
        raise EnvSpecError(
            f"Environment {spec.id!r} has a different vector entry point from its registration."
        )
    if spec.additional_wrappers != registered.additional_wrappers:
        names = [wrapper.name for wrapper in spec.additional_wrappers]
        raise EnvSpecError(
            f"Environment {spec.id!r} has additional wrappers {names} that differ "
            "from its registration. Register the environment with its wrappers."
        )

    # Loading and displaying datasets must not pass custom constructor arguments
    # from metadata. Different arguments may also produce different spaces.
    if for_spaces:
        if spec.kwargs != registered.kwargs:
            raise EnvSpecError(
                f"Cannot infer spaces for {spec.id!r} because its kwargs differ "
                "from the registration. Store both spaces in the dataset."
            )
        return registered

    # Explicit recovery preserves the recorded settings, e.g. the time limit.
    return replace(
        spec,
        entry_point=registered.entry_point,
        vector_entry_point=registered.vector_entry_point,
        additional_wrappers=registered.additional_wrappers,
    )
