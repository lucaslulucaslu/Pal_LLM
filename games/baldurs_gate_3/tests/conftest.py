import pytest
from common import *  # noqa: F403

from pal_llm import language


@pytest.fixture(autouse=True)
def in_english(own_turn):
    """The general tools report in the language of the game."""
    language.use("en")
    yield
    language.use("zh")
