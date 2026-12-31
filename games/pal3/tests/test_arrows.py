"""The yellow arrows on the ground where another place begins, and going out by them."""

import math

import numpy as np
import pytest
from fake_pal3 import Pal3, place
from test_other_places import OTHER
from test_pal3_kit import kit

from games.pal3 import atlas as A

YARD = [(150, 100, 300, 300)]


@pytest.mark.parametrize("name, at, way", [("exit_cave", (586, 242), 56), ("exit_stairs", (95, 269), -71), ("exit_meadow", (412, 185), 0), ("exit_dark", (398, 148), 0), ("exit_wall", None, 0)])
def test_arrows_are_seen(sample, name, at, way):
    found, points = A.way_out(sample(name))
    assert (at is None or math.dist(found, at) < 5) and abs(points - way) < 12, (found, points)


@pytest.mark.parametrize("name", ["no_exit_flowers", "no_exit_dress", "no_exit_fire", "no_exit_earth", "no_exit_grass", "street", "bar", "menu", "fight_won", "he_can_walk"])
def test_other_things_of_such_colours_are_none(sample, name):
    assert A.way_out(sample(name)) is None


def test_one_of_two_is_the_nearer_one():
    w = Pal3([place(YARD)], (200, 200))
    w.arrows = [(0, (200, 260), 180), (0, (230, 190), 90)]
    (x, _), way = A.way_out(w.capture())
    assert x > 480 and abs(way - 90) < 5


def _short_of_it(arrow: bool, north: float = 0.0, blocked: bool = False):
    """The exit is kept 45 px short of the real one, and 55 px beside it: where he was seen first when he came in."""
    exits = {(0, (150, 100, 172, 112)): (1, (320, 480)), (1, (300, 500, 340, 520)): (0, (215, 150))}
    w = Pal3([place(YARD), place(OTHER)], (215, 240), north, {} if blocked else exits)
    k = kit(w)
    for w.i, w.at in ((1, [320.0, 480.0]), (0, [215.0, 240.0])):  # he has been there
        w.dark = w.t + 0.8
        k.win.sleep(2)
    assert w.i == 0 and k.atlas.area.id == 1 and k.atlas.pos == (0, 0) and len(k.atlas.areas) == 2
    k.atlas.areas[1].exits, k.atlas.areas[2].exits = {(0, -90): (2, (0, 0))}, {(0, 0): (1, (0, -90))}
    w.arrows = [(0, (161, 112), 0)] if arrow else []
    return k, w


@pytest.mark.parametrize("north", [0, 130, 260])
def test_he_goes_out_by_the_arrow(north):
    """20261230-034740, t=965: "no side led out", with the arrow in sight."""
    k, w = _short_of_it(True, north)
    ok, said = k._leave((0, -90))
    assert ok and w.i == 1 and "走出去了" in said and not w.down and w.t < 20, (said, w.at, w.t)


def test_without_one_no_side_leads_out():
    k, w = _short_of_it(False)
    ok, said = k._leave((0, -90))
    assert not ok and w.i == 0 and "都没有换地方" in said


def test_an_arrow_that_leads_nowhere_is_tried_once():
    k, w = _short_of_it(True, blocked=True)
    ok, said = k._leave((0, -90))
    assert not ok and w.log.count("left button") == 1 and "都没有换地方" in said and not w.down and w.t < 45, (said, w.t)


def test_where_a_choice_takes_him_over_no_arrow_is_followed():
    k, w = _short_of_it(True)
    k.atlas.area.chosen = {(0, -90)}
    k._leave((0, -90))
    assert w.i == 0 and "left button" not in w.log


def test_he_stays_where_he_came_out_if_only_the_way_back_is_known():
    """20261230-202418, t=1728 to 1884: into 蜀山故道 from 安宁村 a new map was begun, and he was led out to the village again, three times."""
    k, w = _short_of_it(True)
    at, went = k.atlas, []
    at.areas[3] = A.Area(3, "故道", trail=[(0, 0)])
    at.areas[4] = A.Area(4, trail=[(0, 0)], exits={(0, 0): (1, (0, -90))})
    at.areas[1].exits = {(0, -90): (3, (0, 0))}

    def leave(step):
        went.append((at.area.id, step))
        at.area = at.areas[4 if at.area.id == 1 else 1]
        return True, "走出去了。"

    k._leave = leave
    said = k._travel({"place": "故道"})
    assert not said.ok and went == [(1, (0, -90))] and at.area.id == 4 and "#3「故道」" in said.text and "没有往回走" in said.text, (went, said.text)


def test_he_does_not_go_round_and_round():
    """20261230-034740, t=792: he came out onto a part of the beach that had a map of its own, #30, from which only the way back was known."""
    k, w = _short_of_it(True)
    at, went = k.atlas, []
    at.areas[3] = A.Area(3, "海滩", trail=[(0, 0)])
    at.areas[2].exits[(9, 9)] = 3, (0, 0)  # but it leads to 1

    def leave(step):
        went.append((at.area.id, step))
        at.area = at.areas[2 if at.area.id == 1 else 1]
        return True, "走出去了。"

    k._leave = leave
    said = k._travel({"place": "海滩"})
    assert not said.ok and went == [(1, (0, -90)), (2, (9, 9))] and ("来回打转" in said.text or "没有往回走" in said.text), (went, said.text)
