"""Fights of the story that ended without the page after a fight. 20261229-015947, action 412: black after 5.5 s, then lines on it.
20261229-024608, action 24: the window "获得" after 14.4 s. Both waits went on for 30 s and told only "没等到"."""

import numpy as np
import pytest
from test_wait_turn import wait


def black(f):
    return np.zeros_like(f)


def test_it_stops_at_lines_on_the_black_screen(sample):
    auto, lines = sample("fight_auto"), sample("caption_duel")
    faded = (lines * 0.6).astype(np.uint8)
    rep, win = wait((auto, 5.5), (black(auto), 4), (faded, 0.5), (lines, 12), (black(auto), 99), seconds=30)
    assert rep.ok and "黑屏正中出了字" in rep.text and 10.5 <= win.t < 11
    assert win.capture() is lines, "in full brightness, for the player to read"


def test_it_stops_at_the_window_with_what_was_given(sample):
    auto = sample("fight_auto")
    rep, win = wait((auto, 13), (black(auto), 1.4), (sample("gained_after_fight"), 99), seconds=30)
    assert rep.ok and "“获得”窗口" in rep.text and 14.6 < win.t < 15.2


@pytest.mark.parametrize("name, why", [("caption_duel", "黑屏正中出了字"), ("gained_after_fight", "“获得”窗口")])
def test_what_has_just_come_when_the_time_is_up_is_told_too(sample, name, why):
    rep, win = wait((sample("fight_auto"), 5.8), (sample(name), 99), seconds=6)
    assert rep.ok and why in rep.text and win.t < 7.2


def test_a_black_screen_alone_does_not_stop_it(sample):
    auto = sample("fight_auto")
    rep, win = wait((auto, 2), (black(auto), 3), (sample("fight_won"), 99))
    assert rep.ok and "战斗结束" in rep.text and 6 <= win.t < 6.5
