"""Walking by a click on the ground, on pictures from the recordings. `click` comes back after 1.2 s, when he often walks on: the player
had to wait once more after 17 to 79 clicks of a run, for a time it had to guess."""

import numpy as np
import pytest

from games.pal3.kit import RESTED, SETS_OFF, Kit, _stays
from pal_llm.controls import Hands


class Walk:
    """A game that shows these pictures over and over, a new one every 0.1 s, for so long after the click, and then others."""

    gone, title, pid, hands = False, "PAL3--SOFTSTAR.sh", None, Hands(0)

    def __init__(self, before, *parts):
        self.before, self.parts = before, parts
        self.t, self.clicked, self.at = 0.0, None, None

    def capture(self) -> np.ndarray:
        if self.clicked is None:
            return self.before
        left = self.t - self.clicked
        for fs, seconds in self.parts:
            if left < seconds:
                break
            left -= seconds
        return fs[int(left / 0.1) % len(fs)]

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds

    def click(self, x, y, button="left", seconds=0) -> None:
        assert button == "left"
        self.at, self.clicked = (x, y), self.t


def go(win: Walk, **more):
    return next(t for t in Kit(win).tools() if t.name == "walk_to").do({"x": 285, "y": 265, **more})


@pytest.mark.parametrize("name, still", [("goes", False), ("goes_boards", False), ("stands_pier", True), ("stands_night", True)])
def test_the_view_that_follows_him_is_told_from_water_that_moves(sample, name, still):
    """In the hall half of all tiles seem to stand still, as its boards go by lengthwise; on the pier half of them move by themselves."""
    assert _stays(sample(f"{name}_a"), sample(f"{name}_b")) == still


def pair(sample, name):
    return [sample(f"{name}_a"), sample(f"{name}_b")]


@pytest.mark.parametrize("late", [0.1, 1.0])
def test_it_comes_back_once_he_has_stopped(sample, late):
    goes, stands = pair(sample, "goes"), pair(sample, "stands_pier")
    win = Walk(stands[0], (stands, late), (goes, 3.0), (stands, 99))
    rep = go(win)
    assert rep.ok and rep.acted and win.at == (285, 265) and "已经停下" in rep.text, rep.text
    assert late + 3 + RESTED - 0.1 <= win.t < late + 3 + RESTED + 0.5


def test_it_says_so_if_the_view_does_not_move(sample):
    stands = pair(sample, "stands_pier")
    win = Walk(stands[0], (stands, 99))
    rep = go(win)
    assert "镜头没有动" in rep.text and SETS_OFF <= win.t < SETS_OFF + 0.3 and not rep.acted


def test_it_gives_up_after_the_time_it_was_given(sample):
    goes = pair(sample, "goes")
    win = Walk(goes[0], (goes, 99))
    rep = go(win, seconds=4)
    assert not rep.ok and "还在动" in rep.text and 4 <= win.t < 4.3


@pytest.mark.parametrize("name, said", [("page_right", "对话"), ("choice_yes", "选项")])
def test_a_talk_or_choices_end_it(sample, name, said):
    goes = pair(sample, "goes")
    win = Walk(goes[0], (goes, 1.0), ([sample(name)], 99))
    rep = go(win)
    assert f"出现了{said}" in rep.text and win.t < 1.4, rep.text


def test_dark_water_is_no_talk(sample):
    stands, goes = pair(sample, "stands_night"), pair(sample, "goes")
    rep = go(Walk(stands[0], (goes, 1.0), (stands, 99)))
    assert "对话" not in rep.text and "已经停下" in rep.text and "头像" not in rep.text, rep.text


def test_it_tells_that_something_else_has_come_up(sample):
    goes, black = pair(sample, "goes"), np.zeros((600, 800, 3), np.uint8)
    rep = go(Walk(sample("he_can_walk"), (goes, 1.0), ([black], 1.0), ([sample("menu")], 99)))
    assert "画面黑过" in rep.text and "头像没了" in rep.text, rep.text


@pytest.mark.parametrize("name", ["page_right", "choice_yes"])
def test_nothing_is_clicked_while_a_box_is_open(sample, name):
    win = Walk(sample(name), ([sample(name)], 99))
    rep = go(win)
    assert not rep.ok and win.at is None and "没有点" in rep.text, rep.text


def test_nothing_is_clicked_outside_the_picture(sample):
    win = Walk(sample("street"), ([sample("street")], 99))
    rep = next(t for t in Kit(win).tools() if t.name == "walk_to").do({"x": 900, "y": 20})
    assert not rep.ok and win.at is None
