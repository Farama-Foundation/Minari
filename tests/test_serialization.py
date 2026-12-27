from collections import OrderedDict
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.spaces.utils import flatten

from minari.serialization import (
    _DISCRETE_ACCEPTS_DTYPE,
    deserialize_space,
    serialize_space,
)
from tests.common import test_spaces, unsupported_test_spaces


@pytest.mark.parametrize("to_string", [False, True])
@pytest.mark.parametrize("container", ["root", "tuple", "dict"])
def test_dict_space_round_trip_preserves_flattened_observations(to_string, container):
    space: spaces.Space = spaces.Dict(
        OrderedDict(
            [
                ("velocity", spaces.Box(-10, 10, shape=(1,), dtype=np.float32)),
                ("position", spaces.Box(-10, 10, shape=(2,), dtype=np.float32)),
            ]
        )
    )
    observation: Any = {
        "velocity": np.array([7], dtype=np.float32),
        "position": np.array([1, 2], dtype=np.float32),
    }
    if container == "tuple":
        space = spaces.Tuple((spaces.Discrete(2), space))
        observation = (1, observation)
    elif container == "dict":
        space = spaces.Dict(
            OrderedDict([("state", space), ("alive", spaces.Discrete(2))])
        )
        observation = {"state": observation, "alive": 1}

    reconstructed = deserialize_space(serialize_space(space, to_string=to_string))

    np.testing.assert_array_equal(
        flatten(reconstructed, observation), flatten(space, observation)
    )
    assert reconstructed == space


@pytest.mark.parametrize("space", test_spaces)
def test_space_serialize_deserialize(space):
    space_str = serialize_space(space)
    reconstructed_space = deserialize_space(space_str)
    reserialized_space_str = serialize_space(reconstructed_space)
    assert space_str == reserialized_space_str

    space.seed(0)
    reconstructed_space.seed(0)
    action_1 = space.sample()
    action_2 = reconstructed_space.sample()
    assert space.contains(action_2)
    assert reconstructed_space.contains(action_1)


@pytest.mark.parametrize("space", unsupported_test_spaces)
def test_space_serialize_deserialize_unsupported(space):
    with pytest.raises(
        NotImplementedError, match=r"No serialization method available for .+"
    ):
        serialize_space(space)


@pytest.mark.skipif(
    not _DISCRETE_ACCEPTS_DTYPE,
    reason="`spaces.Discrete` takes a dtype from Gymnasium 1.2.2",
)
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_discrete_keeps_its_dtype(dtype):
    space = gym.spaces.Discrete(5, start=-2, dtype=dtype)

    reconstructed = deserialize_space(serialize_space(space))

    assert reconstructed.dtype == space.dtype
    assert reconstructed == space


@pytest.mark.parametrize("to_string", [False, True])
def test_multi_discrete_without_start(monkeypatch, to_string):
    """Exercise the Gymnasium 0.28 API on newer versions too."""
    space = spaces.MultiDiscrete([[2, 3], [4, 5]], dtype=np.int32)
    monkeypatch.delattr(space, "start", raising=False)
    monkeypatch.setattr("minari.serialization._MULTI_DISCRETE_ACCEPTS_START", False)

    metadata = serialize_space(space, to_string=to_string)
    reconstructed = deserialize_space(metadata)

    if not to_string:
        assert isinstance(metadata, dict)
        assert metadata["start"] == [[0, 0], [0, 0]]
    assert isinstance(reconstructed, spaces.MultiDiscrete)
    np.testing.assert_array_equal(reconstructed.nvec, space.nvec)
    assert reconstructed.dtype == space.dtype
    assert serialize_space(reconstructed, to_string=to_string) == metadata


def test_multi_discrete_nonzero_start(monkeypatch):
    metadata = {
        "type": "MultiDiscrete",
        "dtype": "int32",
        "nvec": [2, 3],
        "start": [-1, 5],
    }
    if hasattr(spaces.MultiDiscrete([2, 3]), "start"):
        space = deserialize_space(metadata)
        assert serialize_space(space, to_string=False) == metadata

    monkeypatch.setattr("minari.serialization._MULTI_DISCRETE_ACCEPTS_START", False)
    with pytest.raises(ValueError, match="non-zero start"):
        deserialize_space(metadata)


@pytest.mark.parametrize("space_type", ["Graph", "Sequence", "OneOf"])
def test_space_deserialize_unsupported(space_type):
    """Deserializing an unregistered type reports it the way serializing does.

    The two directions used to disagree: `serialize_space` raised the
    NotImplementedError below, while `deserialize_space` raised a TypeError
    about a missing argument, from inside the dispatch table.
    """
    with pytest.raises(
        NotImplementedError, match=r"No deserialization method available for .+"
    ):
        deserialize_space({"type": space_type})
