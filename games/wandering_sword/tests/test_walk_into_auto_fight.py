"""Walks and small steps that run into a fight that goes by itself, on pictures from the recordings. It has no slips, so they did not
know it: they told only of a black screen, and the next ones, begun in the fight, pressed their keys to the end."""

import pytest
from test_step_to_button import go
from test_walk import Way, walk

from games.wandering_sword.kit import LIT

FIGHTS = ["walk_auto_fight", "walk_auto_fight_2"]


@pytest.mark.parametrize("name", FIGHTS)
def test_no_step_is_taken_in_it(sample, name):
    rep, win = go(sample(name), steps=8)
    assert not rep.ok and not win.steps and "没有走" in rep.text and "在战斗里" in rep.text
    win = Way((sample(name), 99))
    rep = walk(win, ("a", 0.9), ("w", 1))
    assert not rep.ok and not win.keys and "没有走：开始时进了战斗" in rep.text


@pytest.mark.parametrize("name", FIGHTS)
def test_it_is_told_after_the_black(sample, name):
    """The icons come while it is still black: the field is waited for all the same."""
    cave, black, dark, fight = (sample(n) for n in ("walk_cave", "walk_black", "fight_dark", name))
    win = Way((cave, 0.45), (black, 0.3), (dark, 0.3), (fight, 99))
    rep = walk(win, ("a", 2))
    assert not rep.ok and rep.stop == "画面黑了" and "秒后亮了，进了战斗。" in rep.text and win.t > 1 + LIT
    rep, win = go(cave, [(cave, 0.02), (black, 0.3), (dark, 0.3), (fight, 99)])
    assert not rep.ok and len(win.steps) == 1 and "秒后亮了，进了战斗。" in rep.text


def test_another_place_is_not_taken_for_one(sample):
    win = Way((sample("near_0"), 0.5), (sample("walk_black"), 0.5), (sample("arrive_map"), 99))
    assert walk(win, ("a", 2)).text.endswith("秒后亮了。")
