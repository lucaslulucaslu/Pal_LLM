"""The game's window is gone: what the player is told, and what the manual says about it."""

from __future__ import annotations

import anyio
from fake_window import FakeWindow

from games.newpal.kit import Kit
from pal_llm import games
from pal_llm.journal import Journal
from pal_llm.recorder import RunLog
from pal_llm.tools import Toolbox


def test_a_window_that_went_while_the_game_was_held_is_not_blamed_on_the_click(tmp_path):
    """20261230-125529, action 192, t=1311.5: the window went while the game was held, so the click was never made. The report
    came under that click all the same, and the player took the click for the cause. The manual says what the report means."""
    w = FakeWindow(Kit.native)
    box = Toolbox(Kit(w, None, tmp_path), Journal(tmp_path / "journal.json"), RunLog(tmp_path / "runs"), 10)
    w.hold()
    w.gone = True

    def release():
        raise RuntimeError("The game window is gone.")

    w.release = release
    click = next(t for t in box.offers() if t.name == "click")
    told = anyio.run(click.handler, {"why": "", "x": 393, "y": 311})["content"][0]["text"]
    assert not w.log and box.ended  # nothing was clicked
    about = [x for x in games.load("newpal").manual.splitlines() if told.split("，")[0] in x]  # in the very words of the report
    assert len(about) == 1 and "这个动作并没有做" in about[0]
