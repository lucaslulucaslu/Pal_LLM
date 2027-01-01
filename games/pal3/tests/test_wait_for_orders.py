"""Waiting in a fight until somebody is to be told what to do, on pictures from 20261231-200753. The player had to guess for how long:
by the end the disk had been there for some seconds already, while the enemies went on, or it was still not there."""

import numpy as np
import pytest
from test_walk_to import Walk

from games.pal3 import atlas as A
from games.pal3.kit import BEGINS, GOES, ORDERS, OVER, Kit
from pal_llm.shortcuts import Shortcuts


def wait(win: Walk, clicked: bool = False, **more):
    """Without a click the pictures go by from the beginning."""
    k = Kit(win)
    if clicked:
        k.win.click(210, 225)
    else:
        win.clicked = win.t
    return next(t for t in k.tools() if t.name == "wait_for_orders").do(more)


def shows(sample, *parts) -> Walk:
    """(name, s) for each picture; the last one stays."""
    return Walk(sample(parts[0][0]), *(([sample(name)], seconds) for name, seconds in parts))


@pytest.mark.parametrize(
    "name, disk, fight",
    [("orders_first", True, True), ("orders_cursor", True, True), ("orders_bare", True, True), ("orders_list", False, True), ("orders_by_himself", False, True), ("orders_none", False, True), ("orders_bar_hidden", False, True)]
    + [(n, False, False) for n in ("orders_won", "orders_got", "street", "menu", "talk", "choice_six", "blue_page", "sea_by_day")],
)
def test_the_disk_and_the_bar_are_recognised(sample, name, disk, fight):
    assert A.orders(sample(name)) is disk and A.fights(sample(name)) is fight


def test_other_pictures_have_neither():
    for f in (np.zeros((720, 1280, 3), np.uint8), np.zeros((600, 800, 3), np.uint8), np.full((600, 800, 3), (55, 165, 185), np.uint8)):  # the last is water of the colour of the disk
        assert not A.orders(f) and not A.fights(f)


def test_it_comes_back_as_soon_as_the_disk_is_there(sample):
    win = shows(sample, ("orders_none", 5.0), ("orders_by_himself", 0.1), ("orders_none", 1.0), ("orders_first", 99))
    rep = wait(win)
    assert rep.ok and "指令盘出来了" in rep.text and not rep.stop and 6.1 <= win.t < 6.5, (rep.text, win.t)


def test_it_does_not_wait_when_the_disk_is_there_already(sample):
    win = shows(sample, ("orders_cursor", 99))
    rep = wait(win)
    assert rep.ok and "已经开着" in rep.text and win.t == 0


def test_the_disk_that_was_just_clicked_on_is_not_the_next_one(sample):
    """It stays for up to 0.42 s after the click."""
    win = shows(sample, ("orders_cursor", 0.42), ("orders_none", 4.0), ("orders_first", 99))
    rep = wait(win, clicked=True)
    assert rep.ok and "指令盘出来了" in rep.text and 4.4 <= win.t < 4.8, (rep.text, win.t)
    win = shows(sample, ("orders_cursor", 99))  # the click did nothing
    assert wait(win, clicked=True).ok and GOES <= win.t < GOES + 0.4


def test_it_tells_that_the_fight_is_over(sample):
    win = shows(sample, ("orders_none", 2.0), ("orders_won", 99))
    rep = wait(win)
    assert rep.ok and "战斗结束了" in rep.text and rep.stop and 2 + OVER - 0.1 <= win.t < 2 + OVER + 0.2, (rep.text, win.t)
    rep = wait(shows(sample, ("orders_none", 2.0), ("orders_got", 99)))
    assert "得到" in rep.text and "战斗结束了" in rep.text


def test_a_bar_that_is_fainter_does_not_end_the_fight(sample):
    """20261231-085620, t=1648: before a black sky only a fifth of its white lines was light enough, for 2 s."""
    win = shows(sample, ("orders_none", 1.0), ("orders_bar_hidden", 2.0), ("orders_none", 1.0), ("orders_first", 99))
    rep = wait(win)
    assert "指令盘出来了" in rep.text and win.t >= 4, rep.text


def test_without_a_fight_it_does_not_wait_for_long(sample):
    win = shows(sample, ("street", 99))
    rep = wait(win)
    assert "没有行动条" in rep.text and rep.stop and BEGINS <= win.t < BEGINS + 0.2
    rep = wait(shows(sample, ("street", 1.0), ("orders_none", 3.0), ("orders_first", 99)))  # it is only just beginning
    assert "指令盘出来了" in rep.text, rep.text


def test_it_gives_up_after_its_time(sample):
    win = shows(sample, ("orders_none", 99))
    rep = wait(win)
    assert not rep.ok and "还没有出来" in rep.text and "方格" not in rep.text and ORDERS <= win.t < ORDERS + 0.2
    win = shows(sample, ("orders_list", 99))
    rep = wait(win, seconds=3)
    assert not rep.ok and "方格" in rep.text and 3 <= win.t < 3.2, rep.text


@pytest.mark.parametrize("end, whole, clicks", [("orders_first", True, 2), ("orders_won", False, 1)])
def test_as_a_step_of_a_shortcut(sample, end, whole, clicks):
    """After an order, and before the next one: that is not clicked any more when the fight is over."""
    win = shows(sample, ("orders_list", 0.3), ("orders_none", 3.0), (end, 99))
    win.before, done = sample("orders_list"), []
    click = win.click
    win.click = lambda *a, **k: (done.append(a), click(*a, **k))
    k, s = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in k.tools() if t.move}
    strike = {"tool": "click", "args": {"x": 210, "y": 225}}
    s.make("打", "", [strike, {"tool": "wait_for_orders", "args": {}}, strike], moves, {})
    text, _, _ = s.run("打", {}, 1, moves, k)
    assert len(done) == clicks and ("战斗结束了" in text) is not whole, text
    s.make("打", "", [strike, {"tool": "wait_for_orders", "args": {}}], moves, {})  # as the last step the end of the fight is no failure
    win.clicked, win.t = None, win.t + 100
    text, _, went = s.run("打", {}, 1, moves, k)
    assert went and "做完了" in text, text
