import pytest

import minari
from minari.utils import get_dataset_spec_dict


@pytest.mark.parametrize(
    "metadata, expected",
    [
        ({}, "Not provided"),
        (
            {"code_permalink": "https://example.com"},
            "[https://example.com](https://example.com)",
        ),
    ],
)
def test_code_permalink(metadata, expected):
    spec_dict = get_dataset_spec_dict(
        {
            "dataset_id": "test-v0",
            "total_steps": 1,
            "total_episodes": 1,
            "minari_version": minari.__version__,
            **metadata,
        }
    )
    assert spec_dict["Code Permalink"] == expected
