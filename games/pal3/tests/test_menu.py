"""A click on the portrait opens the menu about a second later. In 20261229-173917 `click` was back after 0.6 s and said that hardly anything
had changed; the menu came up during the next action, a right click, and the player then tried in vain to open it with the right button."""

import numpy as np
import pytest
from test_orders import Fight
from test_walk_to import Walk

from games.pal3 import atlas as A
from games.pal3.kit import OPENS, Kit
from pal_llm.kit import differing
from pal_llm.shortcuts import Shortcuts


class Game(Walk):
    def click(self, x, y, button="left", seconds=0) -> None:
        self.at, self.clicked = (x, y), self.t


def click(win, **a):
    return next(t for t in Kit(win).tools() if t.name == "click").do({"x": 768, "y": 50, **a})


@pytest.mark.parametrize("late", [0.1, 1.0, 1.3])
def test_it_waits_for_the_menu(sample, late):
    win = Game(sample("portrait"), ([sample("portrait_clicked")], late), ([sample("menu_state")], 99))
    rep = click(win)
    assert "菜单打开了" in rep.text and rep.ok and rep.acted and win.t < late + 1, rep.text
    assert A.in_menu(win.capture())


def test_it_waits_too_if_the_cursor_was_on_the_portrait_already(sample):
    """20261229-145546, t=335.1: the cursor hides some of the waves around it."""
    rests = sample("portrait_clicked")
    win = Game(rests, ([rests], 1.0), ([sample("menu_state")], 99))
    assert "菜单打开了" in Kit(win).click(775, 55).text


def test_the_portrait_is_recognised_under_the_cursor(sample):
    """20261229-173917, t=428.3: its hilt lay on the lower waves, and `walks` said that there was no portrait."""
    assert A.walks(sample("portrait_clicked")) and not A.in_menu(sample("portrait_clicked"))


@pytest.mark.parametrize("name", ["menu_state", "menu", "saves_title", "stroke_0", "fight_beam", "talk", "blue_page"])
def test_nothing_else_is_taken_for_the_portrait(sample, name):
    """In 20261229-011322, t=2151.53, a beam of light goes across the corner in a fight."""
    assert not A.walks(sample(name))


def test_the_portrait_is_recognised_wherever_the_cursor_lies_on_it(sample):
    clean, cursor = sample("portrait"), (slice(425, 453), slice(402, 432))  # the cursor in the first picture, and the bare floor there in the other
    lit = np.abs(clean[cursor].astype(int) - sample("portrait_clicked")[cursor]).max(2) > 12
    assert lit.sum() > 300
    for y in range(0, 110, 6):
        for x in range(725, 800, 6):
            f = clean.copy()
            part = f[y : y + 28, x : x + 30]
            on = lit[: part.shape[0], : part.shape[1]]
            part[on] = clean[cursor][: part.shape[0], : part.shape[1]][on]
            assert A.walks(f), (x, y)


def test_walk_to_does_not_miss_the_portrait_under_the_cursor(sample):
    win = Game(sample("portrait"), ([sample("portrait_clicked")], 99))
    rep = next(t for t in Kit(win).tools() if t.name == "walk_to").do({"x": 768, "y": 50})
    assert "镜头没有动" in rep.text and "头像没了" not in rep.text, rep.text


def test_the_tool_says_that_it_waits(sample):
    assert "头像" in next(t for t in Kit(Game(sample("portrait"))).tools() if t.name == "click").description


def test_it_says_so_if_the_menu_does_not_open(sample):
    win = Game(sample("portrait"), ([sample("portrait_clicked")], 99))
    rep = click(win)
    assert "菜单没有打开" in rep.text and not rep.acted and OPENS <= win.t < OPENS + 1.5, rep.text


def test_a_fight_ends_the_wait(sample):
    win = Game(sample("portrait"), ([sample("stroke_0")], 99))
    rep = click(win)
    assert "菜单没有打开" in rep.text and win.t < 1, rep.text


@pytest.mark.parametrize("a", [{"button": "right"}, {"x": 400, "y": 450}, {"x": 722, "y": 100}])
def test_other_clicks_are_as_before(sample, a):
    win = Game(sample("portrait"), ([sample("portrait")], 99))
    rep = click(win, **a)
    assert "菜单" not in rep.text and win.t < 1, rep.text


def test_where_there_is_no_portrait_it_does_not_wait(sample):
    win = Game(sample("menu"), ([sample("menu")], 99))
    rep = click(win)
    assert "菜单" not in rep.text and win.t < 1, rep.text


@pytest.mark.parametrize("name, wanted", [("menu_state", True), ("menu", True), ("saves_load", True), ("saves_save", True), ("portrait", False), ("street", False), ("room", False), ("talk", False), ("stroke_0", False), ("blue_page", False), ("saves_title", False)])
def test_the_menu_is_recognised(sample, name, wanted):
    assert A.in_menu(sample(name)) == wanted
    assert not A.in_menu(np.zeros((720, 1280, 3), np.uint8))


def _press(win) -> tuple[str, bool]:
    k, s = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in k.tools() if t.move}
    s.make("吃药", "", [{"tool": "press_keys", "args": {"keys": ["space"]}}], moves, {})
    text, _, whole = s.run("吃药", {}, 1, moves, k)
    return text, whole


class Pressed(Fight):
    def tap(self, key: str, ms: int = 60) -> None:
        self.clicked = self.t


def test_a_herb_that_is_eaten_is_no_step_without_effect(sample):
    """20261229-195636, t=661.4: there was one less of them, but the herb that turns and the numbers that roll up changed more than that."""
    before, after = sample("herb_before"), sample("herb_eaten")
    assert A.used(before, after) and A.choosing(before) != A.choosing(after)
    moving = differing(before, after)  # as it was then, all that has changed goes on moving, but for the number
    moving[215:495, 490:526] = False
    rolling = np.where(moving[..., None], 255 - after, after)
    text, whole = _press(Pressed(before, [after, rolling, after, rolling, after], 0.3))
    assert whole and "做完了" in text, text


def test_only_the_number_tells(sample):
    before, after = sample("herb_before"), sample("herb_before").copy()
    after[215:495, 490:526] = sample("herb_eaten")[215:495, 490:526]
    assert A.used(before, after) and not A.used(before, before)


def test_a_key_that_uses_nothing_has_had_no_effect(sample):
    """20261229-182457, action 66: the arrow was there and went on bobbing, the herb stayed."""
    before, after = sample("herb_arrow"), sample("herb_arrow_later")
    assert A.choosing(before) == A.choosing(after) == [True, False, False, False] and not A.used(before, after)
    text, whole = _press(Pressed(before, [after, before, after]))
    assert not whole and "没起作用" in text, text


@pytest.mark.parametrize("name", ["menu_state", "saves_load", "portrait", "stroke_0", "street"])
def test_other_pages_do_not_show_what_they_carry(sample, name):
    assert not A.used(sample(name), sample("herb_eaten")) and not A.used(sample("herb_eaten"), sample(name))
