"""He flies to another place by sword, and a new map turns out to be a part of an old one."""

import json
import math

import fake_pal3
import numpy as np
import pytest
from test_branches import ORANGE, tree
from test_other_places import BLACK, looks

from games.pal3 import atlas as A

OFF = -100, 40  # how far the new map lies off on the old one


@pytest.mark.parametrize("name, wanted", [("asks_to_fly", True), ("asks_to_fly_south", True), ("bright_as_buttons", False), ("menu", False), ("saves_load", False), ("saves_title", False), ("talk", False), ("street", False), ("blue_page", False)])
def test_the_question_whether_to_fly(sample, name, wanted):
    assert A.flies(sample(name)) is wanted and not A.flies(BLACK)


def test_where_he_flies_to_is_no_exit(sample):
    """From 蜀山 to 德阳, 20270101-052653, t=855: he was not seen for 11 s only, and travel_to would have gone to 蜀山 by the exit to 冰崖."""
    a = looks(A.Atlas(), sample("west_end"), sample("menu"), sample("asks_to_fly"), BLACK, sample("next_place"))
    assert a.area.id == 2 and not a.areas[1].exits and not a.areas[2].exits
    looks(a, BLACK, sample("west_end"))  # and what comes after it is an exit again
    assert a.area.id == 1 and a.areas[2].exits and a.areas[1].exits


@pytest.mark.parametrize("walked_across", [True, False])
def test_an_exit_that_was_replaced_by_a_flight_is_put_back(tmp_path, walked_across):
    """#52 was left with one to 蜀山 in place of that to #47. An exit at which he never went on is left alone."""
    a = A.Atlas(tmp_path)
    for i in (47, 52, 160):
        a.areas[i] = A.Area(i, trail=[(x, 0) for x in range(-60 if walked_across else 0, 62, 3)])
        a.areas[i].codes[200:300, 200:300] = A.FLOOR
    a.areas[47].exits = {(38, 3): (51, (0, 0)), (152, 3): (52, (0, 0))}
    a.areas[52].exits = {(0, 0): (160, (0, 0)), (-247, 114): (54, (0, 0))}
    a.areas[160].exits = {(0, 0): (52, (0, 0)), (-23, 263): (36, (62, -75))}
    a.area = a.areas[52]
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 16}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert b.areas[52].exits[(0, 0)] == ((47, (152, 3)) if walked_across else (160, (0, 0))) and (-247, 114) in b.areas[52].exits
    assert ((0, 0) in b.areas[160].exits) is not walked_across and (-23, 263) in b.areas[160].exits


def _west_of_the_square(sample) -> tuple[A.Atlas, list[tuple[A.Pos, np.ndarray]]]:
    """#160 as it was kept there, and what he saw at three places, t=552.8, 568 and 700, by the positions of a new map."""
    a = A.Atlas()
    a.areas[160] = A.Area(160, codes=sample("west_of_the_square_map")[..., 0] // 80, origin=(170, 11), olive=True, thin=True, trail=[(-46, 92)])
    seen = []
    for part, (x, y) in zip(np.split(sample("west_of_the_square"), 3, 1), ((-57, 174), (-63, 125), (-46, 92))):
        f = np.zeros((600, 800, 3), np.uint8)
        f[384:600, :224] = part
        seen.append(((x - OFF[0], y - OFF[1]), A.read(f)))
    a.area = a.areas[268] = A.Area(268)
    return a, seen


def test_a_new_map_that_is_found_at_the_same_place_time_and_again_is_a_part_of_it(sample, monkeypatch):
    """蜀山, 20270101-052653, t=552 to 694: the old map was spoiled there, so each look fitted by less than KNOWN, and the marks were of no use for four minutes."""
    a, seen = _west_of_the_square(sample)
    new, done = a.area, []
    for p, view in seen:
        part = new.view(p)
        part[view != A.UNSEEN] = view[view != A.UNSEEN]
        new.trail.append(p)
        a.pos = p
        monkeypatch.setattr(a, "_surely", lambda view, found: None)  # as it was there; of the old map only a part is kept here, and on that he is found a bit better
        done.append(a.join(new, p, view))
    assert done == [False, False, True] and list(a.areas) == [160] and math.dist(a.pos, (-46, 92)) <= 3


@pytest.mark.parametrize("steady, alike", [(True, False), (False, True)])
def test_elsewhere_it_is_not(sample, monkeypatch, steady, alike):
    """Found equally far off each time, but both maps differ; or they do agree, but it was found elsewhere before."""
    a, seen = _west_of_the_square(sample)
    new, old = a.area, a.areas[160]
    for p, view in seen:
        part = new.view(p)
        part[view != A.UNSEEN] = view[view != A.UNSEEN]
        new.trail.append(p)
    if not alike:
        old.codes = old.codes[::-1].copy()
    for n, (p, view) in enumerate(seen):
        by = 0 if steady or n == 2 else 30 * (n + 1)
        monkeypatch.setattr(a, "_looked_up", lambda view, areas: [(0.6, 160, (p[0] + OFF[0] + by, p[1] + OFF[1]), 0.3, 1.0)])  # noqa: B023
        assert not a.join(new, p, view)
    assert len(a.areas) == 2


def test_the_look_that_is_looked_up_later_is_read_as_it_was(monkeypatch):
    """`settle` comes only when the game is held. He had gone on by 1 to 16 px then, 20270101-052653, and for maps with orange ways the last look was taken for the one from there."""
    monkeypatch.setattr(fake_pal3, "INK", {**fake_pal3.INK, ORANGE: (177, 105, 38)})
    a, w = A.Atlas(), tree()
    old = a.areas[1] = A.Area(1, orange=True)
    then, x = None, 206
    while then is None or x < at + 15:
        w.at, x = [x, 203], x + 3
        a.look(w.capture(), 0.12)
        if then is None and a._due:
            then, at = a._orange.copy(), x
    last, asked = a._orange, []
    assert (last != then).any()
    monkeypatch.setattr(a, "join", lambda new, p, view: asked.append(a._as_kept(view, old)))
    a.settle()
    assert len(asked) == 1 and (asked[0] == then).all() and a._orange is last
