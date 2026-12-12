"""
Filling a card: every placeholder gets a value, and every value a placeholder
"""

import pytest
from stage3_render_cards import fill


def test_a_card_is_filled() -> None:
    assert fill("{{tag}} has {{rows}} rows", {"tag": "GraphIV-1", "rows": "3"}, "c") == (
        "GraphIV-1 has 3 rows"
    )


def test_a_missing_value_refuses_the_card() -> None:
    with pytest.raises(SystemExit, match="no value for"):
        fill("{{tag}} and {{rows}}", {"tag": "x"}, "c")


def test_an_unused_value_refuses_the_card() -> None:
    with pytest.raises(SystemExit, match="no placeholder for"):
        fill("{{tag}}", {"tag": "x", "rows": "3"}, "c")
