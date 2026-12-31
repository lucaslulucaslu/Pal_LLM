"""Places with one level above another, as in 古藤林: the small map shows both at once, the upper one half transparent."""

import math

import fake_pal3
import numpy as np
import pytest
from fake_pal3 import Pal3, place
from test_pal3_kit import kit, off

from games.pal3 import atlas as A

OVER = 10  # what is added to the code of what lies below another level
NIGHT = 9
START = (206, 206)
HOLE = (238, 330, 246, 338)


class Levels(Pal3):
    """He walks on the crowns of trees, falls through a hole into a passage below them, comes out of it into a yard and climbs up again from there."""

    def __init__(self, below, above, holes=(), stairs=(), at=START):
        super().__init__([below], at)
        self.above, self.holes, self.stairs, self.up = above, holes, stairs, True
        self.places = [np.where(above, below + OVER, below).astype(np.uint8)]
        self.lit, self.glow, self.night, self.below = {0: np.zeros_like(above)}, 22, NIGHT, below

    def _step(self, dt, a):
        drawn, self.places = self.places, [np.where(self.above, A.FLOOR, A.WALL) if self.up else self.below]
        if self.up:
            self.places[0][~self.above & (self.below == A.FLOOR)] = A.FLOOR
        super()._step(dt, a)
        self.places = drawn
        inside = lambda box: box[0] <= self.at[0] < box[2] and box[1] <= self.at[1] < box[3]  # noqa: E731
        self.up = self.up and self.above[int(self.at[1]), int(self.at[0])] and not any(map(inside, self.holes)) or any(map(inside, self.stairs))


@pytest.fixture
def forest(monkeypatch):
    monkeypatch.setattr(fake_pal3, "INK", {A.FLOOR: (40, 65, 100), A.WALL: (183, 106, 31), A.SOLID: (10, 116, 121), NIGHT: (30, 50, 100), OVER + A.FLOOR: (128, 82, 48), OVER + A.WALL: (216, 117, 19), OVER + A.SOLID: (129, 120, 63)})
    below = place([(238, 330, 246, 400), (238, 392, 340, 400), (330, 370, 430, 450)])
    below[362:371, 380:400] = A.FLOOR  # the way up from the yard
    above = np.zeros_like(below, bool)
    above[200:425, 200:262] = above[380:425, 200:300] = above[300:362, 370:420] = True
    for x, y in ((200, 236), (254, 258), (200, 290), (254, 312), (200, 350), (254, 366)):  # the crowns do not end in a straight line
        above[y : y + 8, x : x + 8] = False
    return Levels(below, above, [HOLE], [(380, 340, 400, 364)])


def into_the_hole(k, w):
    ok, text = k._go((36, 118))
    k._keys()
    w.key_down("down")
    k.win.sleep(0.1)
    for _ in range(30):
        k.win.capture()
        k.win.sleep(0.05)
    w.key_up("down")
    k.win.capture()
    k.idle()
    return text


def test_each_level_has_a_map_of_its_own(forest, tmp_path):
    """古藤林, 20261230-135817, t=2584 to 2686: he slipped into a hole on the way, and the only map had the ground above as free all around him. In the
    passage below nothing that he was told to walk to could be reached."""
    w, k = forest, kit(forest, tmp_path)
    k.atlas.look(w.capture())
    k.atlas.area.name = "树林"
    said = into_the_hole(k, w)
    upper, lower = k.atlas.areas[1], k.atlas.area
    assert not w.up and lower.over == 1 and lower.label == "#2「树林下层」" and off(k, w, START) < 3, said
    assert upper.way((0, 0), (12, 130), near=3)[1] and not lower.way(k.atlas.pos, (12, 130), near=3)[1]
    for _ in range(8):
        if w.at[0] > 320 or not k._explore({}).ok:
            break
    assert k.atlas.area is upper and w.at[0] > 320 and off(k, w, START) < 3, (w.at, k.atlas.pos)  # in the yard there is nothing above him
    assert set(k.atlas.areas) == {1, 2}


def test_he_goes_from_one_level_to_the_other_and_back(forest, tmp_path):
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    k.atlas.area.marks["地洞"] = k.atlas.pos
    ok, text = k._go((184, 194))  # the yard
    assert ok and not w.up and k.atlas.area.id == 1 and "上层的大地图 #1" in text, text
    k._go((184, 160))
    w.key_down("up")
    for _ in range(36):
        k.win.sleep(0.05)
        k.win.capture()
    w.key_up("up")
    assert w.up and k.atlas.area.id == 1 and off(k, w, START) < 3, (w.at, k.atlas.pos)
    k.atlas.area.marks["树上"] = k.atlas.pos
    k.idle()
    said = k._travel({"place": "地洞"})
    assert said.ok and not w.up and k.atlas.area.id == 2 and off(k, w, START) < 3, said.text
    said = k._travel({"place": "树上"})
    assert said.ok and w.up and k.atlas.area.id == 1, said.text
    assert "同一个地方的上层和下层" in k._view({}).text


def test_both_levels_are_kept_and_he_is_found_on_the_right_one(forest, tmp_path):
    w, k = forest, kit(forest, tmp_path)
    k._go((36, 118))
    k.atlas.save()
    a = A.Atlas(k.atlas.folder)
    assert a.area.under and not a.area.under.id and set(a.areas) == {1}  # he has not been there yet, but what was seen of it is kept
    into_the_hole(k, w)
    k._go((50, 190))  # around the corner: a straight passage looks the same all along
    k.atlas.save()
    a = A.Atlas(k.atlas.folder)
    assert set(a.areas) == {1, 2} and a.areas[1].under is a.areas[2] and a.area is a.areas[2]
    a._loads = True
    a.area, a.pos = a.areas[1], (0, 0)
    for _ in range(12):
        a.look(w.capture())
    assert a.sure and a.area.id == 2 and math.dist(a.pos, k.atlas.pos) < 3
    w.at, w.up = [212.0, 300.0], True
    a.take(None)
    a._loads = True
    for _ in range(12):
        a.look(w.capture())
    assert a.sure and a.area.id == 1 and math.dist(a.pos, (6, 94)) < 3, a.pos


def test_what_he_walks_over_is_not_where_he_is(forest, tmp_path):
    """On the crowns he crosses the passage below, over its walls. If he goes right along it for a while he is thought to be down there, but as soon as
    he steps aside, where there is no ground below, he is above again."""
    w, k = forest, kit(forest, tmp_path)
    w.holes = ()
    for goal in ((12, 150), (50, 150), (12, 168), (50, 130)):
        ok, text = k._go(goal)
        assert ok and set(k.atlas.areas) == {1} and off(k, w, START) < 3, (goal, text)
    k._go((36, 116))
    k._go((36, 180))
    assert w.up and k.atlas.area.id == 2
    w.key_down("right")
    for _ in range(12):
        k.win.sleep(0.05)
        k.win.capture()
    w.key_up("right")
    assert k.atlas.area.id == 1 and off(k, w, START) < 3, (w.at, k.atlas.pos)


def test_he_has_climbed_up_though_he_only_stands_there(forest, tmp_path):
    """古藤林, 20261230-162859, t=1764: he had climbed a ladder of vines and stood at its top. The program took him to be below still, and walked him against the
    edge for 35 s."""
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    k._go((50, 190))  # around the corner, away from the hole
    assert k.atlas.area.id == 2 and not w.up
    k.win.how, k.win.stood = "click", 0.0
    k.win.sleep(3)
    w.at = [268.0, 396.0]  # a climb that ends below: he stays there
    k.win.sleep(1.5)
    assert k.win.how == "climb" and k.atlas.area.id == 2
    k.win.how, k.win.stood = "click", 0.0
    k.win.sleep(3)
    w.at, w.up = [268.0, 412.0], True
    k.win.sleep(1.5)
    assert k.win.how == "climb" and k.atlas.area.id == 1 and off(k, w, START) < 3, (w.at, k.atlas.pos)
    assert any(i == 2 for i, _ in k.atlas.area.exits.values())


def test_beyond_an_exit_either_level_tells_where_he_is(forest, tmp_path):
    """古藤林, 20261230-162859, t=2284: back from the next place, of the upper level 0.75 agreed and of the lower one 0.96. He was not known there, another map was
    begun, and travel_to led him out again by the exit he had come in by."""
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    a = k.atlas
    upper, here = a.areas[1], a.pos
    a.areas[7] = A.Area(7, exits={(0, 0): (1, here)}, trail=[(0, 0)])
    look = w.capture()
    a.look(look)
    a.area, a.pos, a._left = a.areas[7], (0, 0), (7, (0, 0))
    assert a._way_back(a._read[0]) == (upper, here)
    marked = upper.codes > A.FLOOR
    marked[::2] = False
    upper.codes[marked] = A.FLOOR  # drawn differently this time
    assert upper.fit(a._read[0], here, A.FAR, True)[1] < A.KNOWN + A.AHEAD
    assert a._way_back(a._read[0]) == (upper, here)


def test_the_lower_level_may_have_the_smaller_number(forest, tmp_path):
    """20261230-162859: #72 lay below #73, and once they had been loaded #73 did not know of it."""
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    k.atlas.areas = dict(reversed(k.atlas.areas.items()))
    k.atlas.save()
    a = A.Atlas(k.atlas.folder)
    assert list(a.areas) == [2, 1] and a.areas[1].under is a.areas[2] and a.areas[1].other == 2


def test_choosing_an_exit_looks_at_each_map_once(forest, tmp_path, monkeypatch):
    """20261230-162859, t=1665: to tell that no exit led there took 25 s, as the map was taken to pieces again for each two of 13 exits."""
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    a, low = k.atlas, k.atlas.area
    low.links = [A.Link((40, 150), (40, 190), "walk"), A.Link((40, 190), (40, 150), "walk")]
    low.exits = {(184, 150 + 5 * i): (1, (184, 140)) for i in range(6)} | {(36, 118): (1, (36, 116))}
    a.areas[7] = A.Area(7)
    asked, pieces = [], A.Pieces.__init__
    monkeypatch.setattr(A.Pieces, "__init__", lambda self, area: (asked.append(area.id), pieces(self, area))[1])
    assert k._out(low, a.areas[7], (0, 0)) is None
    assert sorted(asked) == [1, 2]


def test_a_place_he_comes_back_to_by_another_way_is_known_by_what_is_below(forest, tmp_path):
    """古藤林, 20261230-144713, t=2389: he came back to the other end of it, and got a second map of each level. Of the upper one only the edges are drawn,
    and those of the two maps agreed by 0.62; the lower ones by 0.95."""
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    k._go((160, 190))
    k.atlas.save()
    a = A.Atlas(k.atlas.folder)
    old, low = a.areas[1], a.areas[2]
    codes = np.where(old.codes > A.FLOOR, A.UNSEEN, old.codes)
    new = A.Area(7, codes=codes, origin=(old.origin[0] - 30, old.origin[1] - 12), olive=True, dark=True, trail=[(130, 180)])
    new.under = A.Area(0, codes=low.codes.copy(), origin=new.origin, over=7)
    new.exits[(130, 180)] = 1, (0, 0)
    a.areas[7], a.area, a.pos = new, new, (130, 180)
    a._due = new, a.pos, None
    a.settle()
    assert set(a.areas) == {1, 2} and a.area is old and a.pos == (100, 168) and old.under is low


def test_in_the_open_he_is_on_the_upper_map(forest, tmp_path):
    """古藤林, 20261230-162859: he had come out of a passage and was still on the lower map, t=247. What he wanted to go to was right before him, on the other
    one, and he was led away to a hole he had once come down through. At t=1550 it was the other way round: he had gone in again, and was on the upper map."""
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    k._go((50, 190))
    assert k.atlas.area.id == 2
    for key, times, area in (("right", 60, 1), ("left", 60, 2), ("right", 60, 1)):
        w.key_down(key)
        for _ in range(times):
            k.win.sleep(0.05)
            k.win.capture()
        w.key_up(key)
        assert k.atlas.area.id == area and off(k, w, START) < 3 and not w.up, (key, w.at, k.atlas.pos)
    k.atlas.area.marks["院子"] = k.atlas.pos
    k.idle()
    assert k._go((184, 170))[0] and k._travel({"place": "院子"}).ok and k.atlas.area.id == 1
    assert k._travel({"place": "#2"}).ok and k.atlas.area.id == 2
    assert k._travel({"place": "院子"}).ok and k.atlas.area.id == 1 and not w.up


def test_beside_a_narrow_passage_he_is_still_in_it():
    """The two walls of a passage in 古藤林 are drawn without any ground between them for up to 25 px, and he goes along 4 px beside them (20261230-162859, t=287)."""
    codes = np.full((80, 120), A.SOLID, np.uint8)
    codes[36:45] = A.WALL
    codes[40, :40] = codes[40, 70:] = A.FLOOR
    low = A.Area(2, codes=codes, origin=(0, 0), over=1)
    upper = A.Area(1, codes=np.full_like(codes, A.FLOOR), origin=(0, 0))
    assert not any(low.is_rock((x, 36)) for x in range(5, 115)) and low.is_rock((60, 33)) and low.is_rock((10, 32))
    assert low.passage([(x, 36) for x in range(4, 36, 2)], upper) and not low.passage([(x, 30) for x in range(4, 36, 2)], upper)


def test_a_scrap_of_a_place_does_not_hide_the_map_of_it():
    """古藤林, 20261230-171834, t=2480: back there he got a new map, and so he had a minute before, which was left after a few steps. That scrap agreed with the
    new one by 0.99, the old map by 0.94, and as neither was better by far the new one became a part of none."""
    rng = np.random.default_rng(1)
    codes = np.where(rng.random((400, 500)) < 0.25, A.WALL, A.SOLID).astype(np.uint8)
    drawn = np.where(rng.random(codes.shape) < 0.04, A.WALL + A.SOLID - codes, codes).astype(np.uint8)  # a bit differently this time
    old, scrap, new = A.Area(1, codes=codes), A.Area(5, codes=codes[100:160, 100:160]), A.Area(6, codes=drawn[50:350, 60:460])
    part = lambda *on: (hit := A.Atlas._lies(new, new.codes, new.origin, [(x, x) for x in on], 600, 0.92)) and (hit[0].id, hit[1].id, hit[2])  # noqa: E731
    by = 60 + new.origin[0] - old.origin[0], 50 + new.origin[1] - old.origin[1]
    assert part(old) == part(old, scrap) == (1, 6, by)
    twice = A.Area(7, codes=np.hstack([codes, codes]))
    assert part(twice) is None and part(twice, scrap) is None
