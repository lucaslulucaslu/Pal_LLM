"""What is filled into a shortcut is looked at before its first step. A "-35" once broke it off with the list of saved games open;
the next try began with esc, closed that list, and clicked on nothing."""

import pytest
from fake_window import FakeWindow

from games.wandering_sword.kit import Kit
from pal_llm.shortcuts import Shortcuts

# As the player made it, with places that are inside the little window.
SAVE = [
    {"tool": "press_keys", "args": {"keys": ["e"]}},
    {"tool": "wait", "args": {"seconds": 1}},
    {"tool": "scroll", "args": {"x": 100, "y": 100, "notches": "{滚动格数}"}},
    {"tool": "wait", "args": {"seconds": 1}},
    {"tool": "click", "args": {"x": 580, "y": "{格子高度}"}},
]


class Same(Kit):
    def same(self, a, b):
        return False  # the wheel moves nothing in the little window


def use(steps, times=1, **values):
    win, short = FakeWindow(), Shortcuts()
    kit = Same(win)
    moves = {t.name: t.do for t in kit.tools() if t.move}
    short.make("存", "", steps, moves, {})
    text, _, whole = short.run("存", values, times, moves, kit)
    return win, short, text, whole


@pytest.mark.parametrize("notches, y", [("-35", "30"), (-35, 30), (" -35 ", "30.0"), (-35.0, 30.0)])
def test_a_number_may_come_as_text(notches, y):
    win, _, text, whole = use(SAVE, 滚动格数=notches, 格子高度=y)
    assert whole and "滚了 -35 格。" in text and "点了 (580, 30)。" in text
    assert win.log == [("tap", "e"), ("scroll", 100, 100, -35), ("click", 580, 30, "left", 0)]


@pytest.mark.parametrize(
    "notches, y, said",
    [
        ("很多", 30, "第 3 步（scroll）的 notches（{滚动格数}）要填整数，现在是“很多”"),
        ("-3.5", 30, "第 3 步（scroll）的 notches（{滚动格数}）要填整数，现在是“-3.5”"),
        (-35, "14格", "第 5 步（click）的 y（{格子高度}）要填数字，现在是“14格”"),
        (-35, "", "第 5 步（click）的 y（{格子高度}）要填数字"),
        (-35, "nan", "要填数字"),
        (-35, None, "要填数字"),
        (-35, True, "要填数字"),
        (-35, [30], "要填数字"),
    ],
)
def test_nothing_is_done_if_it_is_no_number(notches, y, said):
    win, short, text, whole = use(SAVE, times=3, 滚动格数=notches, 格子高度=y)
    assert not whole and "一步都没做" in text and said in text, text
    assert not win.log and win.t == 0 and short.all["存"]["used"] == 0


def test_a_number_that_was_text_from_the_start():
    win, _, _, whole = use([{"tool": "click", "args": {"x": "580", "y": "3{个位}"}}], 个位=0)
    assert whole and win.log == [("click", 580, 30, "left", 0)]


def test_a_fraction_stays_one():
    win, _, text, whole = use([{"tool": "wait", "args": {"seconds": "{秒}"}}], 秒="0.8")
    assert whole and "等了 0.8 秒" in text and win.t == pytest.approx(0.8)


@pytest.mark.parametrize("keys, value", [(["{键}"], 3), ("{键}", [3]), (["{键}"], "3")])
def test_a_key_may_be_a_number(keys, value):
    win, _, _, whole = use([{"tool": "press_keys", "args": {"keys": keys}}], 键=value)
    assert whole and win.log == [("tap", "3")]


def test_a_text_stays_as_it_is():
    win, _, _, whole = use([{"tool": "type_text", "args": {"text": "{名字}"}}], 名字="007")
    assert whole and win.typed == "007"
