"""The wheel turns as far as the report says. A list of saved games once stood at the same place after "-31", "-35", "-43" and "-47"."""

import pytest
from fake_window import FakeWindow

from games.wandering_sword.kit import Kit
from pal_llm.kit import MAX_SCROLL
from pal_llm.shortcuts import Shortcuts


def tools(win):
    return {t.name: t for t in Kit(win).tools()}


@pytest.mark.parametrize("n", [-2, 8, -30, -31, -43, -47, 47, -MAX_SCROLL, MAX_SCROLL])
def test_it_scrolls_as_far_as_it_was_asked_to(n):
    win = FakeWindow()
    rep = tools(win)["scroll"].do({"x": 10, "y": 10, "notches": n})
    assert win.log == [("scroll", 10, 10, n)] and rep.ok and f"滚了 {n} 格。" in rep.text and "没有滚完" not in rep.text


@pytest.mark.parametrize("sign", [-1, 1])
def test_it_says_so_when_that_is_too_far(sign):
    win = FakeWindow()
    tool = tools(win)["scroll"]
    rep = tool.do({"x": 10, "y": 10, "notches": sign * 500})
    assert win.log == [("scroll", 10, 10, sign * MAX_SCROLL)] and str(MAX_SCROLL) in tool.description
    assert not rep.ok and f"滚了 {sign * MAX_SCROLL} 格。" in rep.text and f"要的是 {sign * 500} 格" in rep.text


def test_a_shortcut_does_not_click_after_scrolling_too_little():
    win, short = FakeWindow(), Shortcuts()
    kit = Kit(win)
    moves = {t.name: t.do for t in kit.tools() if t.move}
    steps = [{"tool": "scroll", "args": {"x": 10, "y": 10, "notches": "{格数}"}}, {"tool": "click", "args": {"x": 580, "y": 30}}]
    short.make("滚了再点", "", steps, moves, {})
    text, _, whole = short.run("滚了再点", {"格数": -500}, 1, moves, kit)
    assert not whole and "没做成" in text and [e[0] for e in win.log] == ["scroll"]
