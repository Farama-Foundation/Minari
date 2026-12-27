from typing import Any, SupportsFloat, TypedDict


class StepData(TypedDict):
    """Object containing data of a single environment step."""

    observation: Any
    action: Any | None
    reward: SupportsFloat | None
    terminated: bool | None
    truncated: bool | None
    info: dict[str, Any]
