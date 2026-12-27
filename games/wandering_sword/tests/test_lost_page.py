"""The two pages after a lost fight: wait_turn did not know them and waited until its time was up."""

import pytest
from test_wait_turn import BLUE, OTHER, OVER, Film, wait

from games.wandering_sword.kit import Kit, stage
from pal_llm.shortcuts import Shortcuts

LOST = ["lost_trial", "lost_trial_orange", "lost_for_good", "lost_for_good_dark"]


@pytest.mark.parametrize("name", LOST + BLUE + OVER + OTHER + ["won_counting", "won_jumped", "choice_fight", "like_v_title"])
def test_the_pages_after_a_lost_fight_are_recognised(sample, name):
    assert (stage(sample(name)) == "lost") == (name in LOST)


@pytest.mark.parametrize("name", LOST)
def test_it_stops_when_the_fight_is_lost(sample, name):
    rep, win = wait((sample("fight_auto"), 4), (sample(name), 99), seconds=20)
    assert rep.ok and "打输了" in rep.text and 5 <= win.t < 5.5


def test_a_page_that_has_just_come_when_the_time_is_up(sample):
    rep, win = wait((sample("fight_auto"), 5.5), (sample("lost_trial"), 99), seconds=6)
    assert rep.ok and "打输了" in rep.text and win.t < 7


@pytest.mark.parametrize("name, whole", [("lost_trial", False), ("lost_for_good", False), ("fight_won", True)])
def test_a_shortcut_does_not_click_a_lost_fight_away(sample, name, whole):
    """The next click may lead back to the title."""
    win, clicks = Film((sample("fight_auto"), 2), (sample(name), 99)), []
    kit = Kit(win)
    moves = {t.name: t.do for t in kit.tools() if t.move}
    moves["wait"] = lambda a: clicks.append(a) or "等了一下。"
    short = Shortcuts()
    short.make("打完", "", [{"tool": "wait_turn", "args": {}}, {"tool": "wait", "args": {"seconds": 1}}], moves, {})
    text, _, done = short.run("打完", {}, 1, moves, kit)
    assert done == whole and len(clicks) == whole and ("打输了" in text) != whole, text
