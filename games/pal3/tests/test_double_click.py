"""20261230-091125, t=94.8: the player thought that the game took a double click for a single one. It got two single ones indeed: with a real
mouse Windows sends another message for the second press."""

import re
import time

import pytest

from games.pal3 import kit as K
from pal_llm import controls
from pal_llm.screen import GameWindow


class User32:
    """Another window is in front."""

    def GetForegroundWindow(self):
        return 99


@pytest.fixture
def game(sample, monkeypatch):
    def make():
        sent, f = [], sample("menu_state")
        monkeypatch.setattr(controls, "_u", User32())
        monkeypatch.setattr(controls, "_post", lambda hwnd, *what: sent.append((time.monotonic(), *what)) or 1)
        w = GameWindow.__new__(GameWindow)
        w.hwnd, w.hands, w._still = 7, controls.Hands(7), None
        w.hands._awake, w.release, w.capture, w._own = True, lambda: None, lambda: f, lambda x, y: (x, y)
        return K.Kit(w), sent

    return make


def presses(sent):
    return [s[1:3] for s in sent if s[1] != controls.WM_MOUSEMOVE]


@pytest.mark.parametrize("button, wanted", [("left", [(0x201, 1), (0x202, 0), (0x203, 1), (0x202, 0)]), ("right", [(0x204, 2), (0x205, 0), (0x206, 2), (0x205, 0)])])
def test_the_second_press_is_that_of_a_double_click(game, button, wanted):
    k, sent = game()
    rep = k.click(110, 200, button, double=True)
    assert presses(sent) == wanted and "第二下是当作双击" in rep.text, rep.text
    assert {s[3] for s in sent} == {200 << 16 | 110}, "all in the same place"


def test_single_clicks_stay_single_however_close(game):
    k, sent = game()
    k.win.click(110, 200)
    k.win.click(110, 200)
    assert "第二下" not in k.click(110, 200).text
    assert [s[0] for s in presses(sent)] == [0x201, 0x202] * 3
    k.click(110, 200, double=True)
    assert [s[0] for s in presses(sent)][6:] == [0x201, 0x202, 0x203, 0x202], "the first of the two is a single one, too"


@pytest.mark.parametrize("seconds, button", [(0.35, "left"), (0.6, "left"), (0, "middle")])
def test_two_that_are_no_double_click(game, seconds, button):
    """Too far apart, or of the middle button: the adapter does not know the message for that one."""
    k, sent = game()
    rep = k.click(110, 200, button, double=True, seconds=seconds)
    down, up = controls.BUTTONS[button][:2]
    assert [s[0] for s in presses(sent)] == [down, up] * 2 and "当作又一次单击" in rep.text, rep.text


@pytest.mark.parametrize("seconds, apart", [(0, 0.24), (0.03, 0.19), (0.3, 0.46)])
def test_the_time_of_a_press_sets_the_two_apart(game, seconds, apart):
    """The manual tells these numbers. The second one is sent by another function than the first."""
    k, sent = game()
    rep = k.click(110, 200, double=True, seconds=seconds)
    one, up, two, end = (s[0] for s in sent if s[1] != controls.WM_MOUSEMOVE)
    told = float(re.search(r"隔了 ([\d.]+) 秒", rep.text)[1])
    assert apart - 0.02 <= two - one < apart + 0.12 and told == pytest.approx(two - one, abs=0.05), rep.text
    assert end - two == pytest.approx(up - one, abs=0.05)
