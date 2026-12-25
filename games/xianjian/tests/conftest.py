import pytest
from common import *  # noqa: F403
from fake_fight import wheel_looks

from games.xianjian import battle


@pytest.fixture(autouse=True)
def known_icons(nothing_real):
    """The battle icons have been learned already."""
    wheel = battle.Wheel()
    wheel.icons = wheel_looks()
    wheel._save()
