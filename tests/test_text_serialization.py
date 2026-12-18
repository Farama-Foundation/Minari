import json
from collections import OrderedDict

import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.spaces.utils import flatten

import minari
from minari.data_collector import EpisodeBuffer
from minari.serialization import deserialize_space, serialize_space


@pytest.mark.parametrize("to_string", [False, True])
@pytest.mark.parametrize("container", ["root", "tuple", "dict"])
@pytest.mark.parametrize("charset", ["NESW", "ENSW"])
def test_text_space_round_trip_preserves_character_encoding(
    to_string, container, charset
):
    text = spaces.Text(max_length=3, min_length=1, charset=charset)
    if container == "tuple":
        space = spaces.Tuple((text, spaces.Discrete(2)))
        observation = ("NE", 1)
    elif container == "dict":
        space = spaces.Dict(
            OrderedDict([("direction", text), ("mode", spaces.Discrete(2))])
        )
        observation = {"direction": "NE", "mode": 1}
    else:
        space = text
        observation = "NE"

    reconstructed = deserialize_space(serialize_space(space, to_string=to_string))
    if container == "tuple":
        assert isinstance(reconstructed, spaces.Tuple)
        restored_text = reconstructed.spaces[0]
    elif container == "dict":
        assert isinstance(reconstructed, spaces.Dict)
        restored_text = reconstructed.spaces["direction"]
    else:
        restored_text = reconstructed
    assert isinstance(restored_text, spaces.Text)

    assert space.contains(observation)
    assert reconstructed.contains(observation)
    np.testing.assert_array_equal(
        flatten(reconstructed, observation), flatten(space, observation)
    )
    assert restored_text.character_list == text.character_list
    assert restored_text.character_set == text.character_set
    assert restored_text.min_length == text.min_length
    assert restored_text.max_length == text.max_length
    assert restored_text.dtype == text.dtype

    text.seed(123)
    restored_text.seed(123)
    assert [restored_text.sample() for _ in range(4)] == [
        text.sample() for _ in range(4)
    ]
    mask = np.zeros(len(text.character_list), dtype=np.int8)
    mask[text.character_index("N")] = 1
    assert restored_text.sample(mask=(1, mask)) == "N"


@pytest.mark.parametrize("to_string", [False, True])
def test_text_space_round_trip_preserves_default_charset(to_string):
    space = spaces.Text(max_length=2)

    reconstructed = deserialize_space(serialize_space(space, to_string=to_string))

    assert isinstance(reconstructed, spaces.Text)
    assert reconstructed.character_list == space.character_list
    np.testing.assert_array_equal(flatten(reconstructed, "Ne"), flatten(space, "Ne"))
    space.seed(123)
    reconstructed.seed(123)
    assert [reconstructed.sample() for _ in range(4)] == [
        space.sample() for _ in range(4)
    ]


@pytest.mark.parametrize("to_string", [False, True])
def test_text_space_preserves_existing_sorted_metadata(to_string):
    metadata = {
        "type": "Text",
        "max_length": 3,
        "min_length": 1,
        "charset": "ENSW",
    }

    space = deserialize_space(json.dumps(metadata) if to_string else metadata)

    assert isinstance(space, spaces.Text)
    assert space.character_list == tuple("ENSW")
    np.testing.assert_array_equal(flatten(space, "NE"), [1, 0, 4])
    assert serialize_space(space, to_string=False) == metadata


@pytest.mark.parametrize("text_field", ["observation", "action"])
def test_dataset_text_space_preserves_character_encoding(text_field):
    text = spaces.Text(max_length=1, charset="NESW")
    observation_space = text if text_field == "observation" else spaces.Discrete(2)
    action_space = text if text_field == "action" else spaces.Discrete(2)
    observations = ["N", "E", "S"] if text_field == "observation" else [0, 1, 0]
    actions = ["N", "E"] if text_field == "action" else [0, 1]
    buffer = EpisodeBuffer(
        id=0,
        observations=observations,
        actions=actions,
        rewards=[1.0, 1.0],
        terminations=[False, True],
        truncations=[False, False],
    )
    dataset_id = f"text-order-{text_field}-v0"

    with pytest.warns(UserWarning, match="env_spec is None"):
        minari.create_dataset_from_buffers(
            dataset_id,
            [buffer],
            env=None,
            observation_space=observation_space,
            action_space=action_space,
            data_format="hdf5",
            algorithm_name="manual-buffer",
            author="Minari tests",
            author_email="tests@example.invalid",
            code_permalink="https://example.invalid/fixture",
            description="Tiny static buffer for space serialization.",
            jpeg_encoding=False,
        )
    dataset = minari.load_dataset(dataset_id, download=False)
    episode = dataset[0]
    restored_text = (
        dataset.observation_space
        if text_field == "observation"
        else dataset.action_space
    )

    assert isinstance(restored_text, spaces.Text)
    np.testing.assert_array_equal(episode.observations, observations)
    np.testing.assert_array_equal(episode.actions, actions)
    assert dataset.total_episodes == 1
    assert dataset.total_steps == 2
    np.testing.assert_array_equal(flatten(restored_text, "N"), flatten(text, "N"))
    assert restored_text.character_list == text.character_list
