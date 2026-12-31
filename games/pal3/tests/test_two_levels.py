"""Places with one level above another, as in 古藤林: the small map shows both at once, the upper one half transparent."""

import json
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


def test_a_dark_ledge_is_one_map(sample):
    """蜀山故道, 20261230-193759, t=119 to 192: the light ends 12 px from him, and what lay beyond was kept as ground. As rock came up there the next look did not
    fit, so there were five maps of 30 px of the way, and nowhere to go on."""
    a = A.Atlas()
    for i in range(14):
        for _ in range(10):
            a.look(sample(f"ledge_{i}"))
    assert set(a.areas) == {1} and a.area.olive and math.dist(a.pos, (-22, -27)) < 4, (a.areas.keys(), a.pos)
    ends = a.area.open_ends(a.pos)
    assert len(ends) == 2 and any(x < a.pos[0] and y < a.pos[1] for x, y in ends), ends  # the way on, and where he came from


def test_yards_beside_a_way_are_kept_where_the_light_reaches_far():
    """霹雳堂总舵: from the ways above them he sees the yards. On a dark ledge what is blue as an empty map may be nothing at all."""
    view = np.full(A.SIZE, A.FLOOR, np.uint8)
    area = A.Area(1, olive=True, dark=True, lit=A.ABOARD, shown=np.zeros(A.SIZE, bool), aloft=True)
    assert (area.known(view, True) == A.FLOOR).any()
    area.lit = A.DIMMER
    assert not (area.known(view, True) == A.FLOOR).any()
    area.aloft = False  # he has gone down there
    assert (area.known(view, True) == A.FLOOR).any()


def test_a_ledge_over_nothing_is_no_passage(sample):
    """蜀山故道, 20261230-193759, t=1255: past the edge of the rock nothing is drawn below him but the ledge itself, and he was taken to have gone in below it."""
    a = A.Atlas()
    for i in range(10):
        for _ in range(3):
            a.look(sample(f"jut_{i}"))
            a.area.olive = True
    assert a.sure and set(a.areas) == {1} and math.dist((0, 0), a.pos) > 15


def test_a_lower_map_that_was_none_becomes_a_part_of_the_upper_one(forest, tmp_path):
    """The circle where he saves was marked on the map of what lay below the ledge."""
    w, k = forest, kit(forest, tmp_path)
    into_the_hole(k, w)
    k._go((50, 190))
    a = k.atlas
    real, teal = a.areas[2], np.full((400, 400), A.SOLID, np.uint8)
    ledge = a.areas[5] = A.Area(5, codes=np.where(teal, A.FLOOR, 0).astype(np.uint8), origin=(200, 200), olive=True, dark=True, trail=[(0, 0)], exits={(9, 9): (6, (9, 9))})
    ledge.under = a.areas[6] = A.Area(6, codes=teal, origin=(200, 200), over=5, dark=True, trail=[(9, 9), (20, 9), (30, 9)], marks={"圆阵": (30, 9)}, exits={(9, 9): (5, (9, 9)), (60, 9): (1, (0, 0))})
    a.areas[1].exits[(0, 0)] = 6, (60, 9)
    a.area, a.pos = ledge.under, (30, 9)
    a.save()
    file = a.folder / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 10}), encoding="utf-8")
    b = A.Atlas(a.folder)
    assert set(b.areas) == {1, 2, 5} and b.area is b.areas[5] and b.pos == (30, 9) and b.changed
    assert b.area.marks == {"圆阵": (30, 9)} and b.area.exits == {(60, 9): (1, (0, 0))} and set(b.area.trail) == {(0, 0), (9, 9), (20, 9), (30, 9)}
    assert b.areas[1].exits[(0, 0)] == (5, (60, 9)) and b.areas[1].under is b.areas[2] and len(b.areas[2].trail) == len(real.trail)
    b.save()
    assert set(A.Atlas(a.folder).areas) == {1, 2, 5}


def with_scene(frame):
    """Only the small map is kept in these pictures; black around it would mean that he is being sent elsewhere."""
    out = frame.copy()
    out[:380] = 90
    return out


def on_a_ledge(sample, name):
    a = A.Atlas()
    a.look(with_scene(sample(name)))
    a.area.olive = True
    for _ in range(8):
        a.look(with_scene(sample(name)))
    return a


def test_a_patch_that_lights_up_far_from_him_does_not_send_him_to_another_map(sample):
    """蜀山故道, 20261230-202418, t=607.9: at the rim of a lawn a strip of 17 x 65 px was drawn all at once, far from him. Of the view only 0.52 agreed then, and a new map was
    begun, on which he walked all the way back along the ledge."""
    a = on_a_ledge(sample, "lawn_before")
    assert a.look(with_scene(sample("lawn_lit"))) and a.sure and set(a.areas) == {1} and math.dist(a.pos, (0, 0)) <= 2


def test_narrow_strips_behind_him_are_no_patch():
    """In a passage that looks the same all along nothing but those says that he has come farther."""
    area, view = A.Area(1, codes=np.full((512, 512), A.SOLID, np.uint8)), np.full(A.SIZE, A.SOLID, np.uint8)
    area.view((0, 0))[20:30, 10:80] = A.UNSEEN
    assert area.without_patch(view, (0, 0)) is None
    area.view((0, 0))[20:37, 10:80] = A.UNSEEN
    rest = area.without_patch(view, (0, 0))
    assert (rest[20:37, 12:78] == A.UNSEEN).all() and (rest[45:] == A.SOLID).all()


def test_the_next_place_is_read_by_its_own_colours(sample):
    """Out of 蜀山故道 into 安宁村, 20261230-202418, t=1373: the first look there took the orange ground for walls, as on the ledge he had come from."""
    town = A.Atlas()
    town.look(with_scene(sample("gate_town")))
    a = on_a_ledge(sample, "gate_ledge")
    for _ in range(5):
        a.look(np.zeros((600, 800, 3), np.uint8))
    while a.area.id == 1 or not a.sure:
        a.look(with_scene(sample("gate_town")))
    assert np.array_equal(a.area.view(a.pos), town.area.view(town.pos)) and a.areas[1].exits == {(0, 0): (2, (0, 0))}


def test_pieces_of_a_ledge_become_one_map_again(sample, tmp_path):
    """蜀山故道 as it was kept until 20261230: #88 to #103 were all pieces of #93, and the first look at 安宁村 had a map of its own, #95."""
    rng = np.random.default_rng(3)
    codes = np.where(np.kron(rng.random((60, 60)) < 0.25, np.ones((5, 5), bool)), A.WALL, A.SOLID).astype(np.uint8)
    codes[140:150] = A.FLOOR
    way = [(x, 0) for x in range(-100, 100, 4)]
    a = A.Atlas(tmp_path)
    town = A.Atlas()
    for _ in range(3):
        town.look(with_scene(sample("gate_town")))
    a.areas[2] = village = town.area
    village.id, village.name, village.walked = 2, "安宁村", A.YOUNG
    misread = A.raised(A.as_drawn(sample("gate_town")), *(A._coloured(sample("gate_town"), c, n) for c, n in ((A.OLIVE, 2), (A.RED, 1), (A.BROWN, 1))))
    a.areas[3] = A.Area(3, codes=misread, origin=(A.HERO[1], A.HERO[0]), trail=[(0, 0)], exits={(0, 0): (2, (0, 0))})
    ledge = a.areas[5] = A.Area(5, codes=codes, origin=(150, 145), olive=True, dark=True, walked=900, trail=way, marks={"石台": (40, 0)}, exits={(-60, 0): (3, (0, 0)), (20, 0): (7, (0, 0)), (90, 0): (8, (0, 0))})
    a.areas[4] = A.Area(4, codes=np.full((40, 40), A.SOLID, np.uint8), origin=(20, 20), dark=True, trail=[(0, 0), (3, 0)], marks={"圆阵": (3, 0)}, exits={(0, 0): (2, (0, 0))})
    a.areas[7] = A.Area(7, codes=np.full((40, 40), A.SOLID, np.uint8), origin=(20, 20), dark=True, passing=True, trail=[(0, 0), (2, 0)], exits={(0, 0): (5, (20, 0))})
    a.areas[8] = A.Area(8, codes=codes[60:240, 160:300].copy(), origin=(60, 85), olive=True, dark=True, passing=True, trail=[(x, 0) for x in range(0, 40, 4)], marks={"草坪": (36, 0)}, exits={(0, 0): (5, (90, 0))})
    village.exits = {(0, 0): (4, (0, 0))}
    a.area, a.pos = a.areas[8], (20, 0)
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 10}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert set(b.areas) == {2, 5} and b.area is b.areas[5], b.areas.keys()
    assert b.pos == (90, 0) and b.area.marks["草坪"] == (106, 0) and b.area.marks["石台"] == (40, 0) and math.dist(b.area.marks["圆阵"], (-57, 0)) <= 2, (b.pos, b.area.marks)
    assert {i for i, _ in b.area.exits.values()} == {2} and {i for i, _ in b.areas[2].exits.values()} == {5}
    assert np.array_equal(b.area.view((0, 0)), ledge.view((0, 0)))


def test_a_lower_level_is_no_part_of_the_one_above_it():
    """蜀山故道贰层, 20261230-224623: when the maps were mended #119 was made a part of #118 above it. #118 still had it for its other level, and could not be drawn."""
    codes = np.full((400, 400), A.UNSEEN, np.uint8)
    codes[100:300, 100:110] = codes[100:110, 100:300] = codes[200:206, 150:290] = A.WALL
    a = A.Atlas()
    a.areas[1] = A.Area(1, codes=codes.copy(), origin=(200, 200), olive=True, dark=True, trail=[(0, 0), (40, 40)], exits={(9, 9): (2, (9, 9))})
    low = a.areas[1].under = a.areas[2] = A.Area(2, codes=codes.copy(), origin=(200, 200), over=1, dark=True, trail=[(9, 9)], exits={(9, 9): (1, (9, 9))})
    assert a.part_of(low) is None
    low.over = 0
    assert a.part_of(low)[2] == (0, 0)  # by its walls it lies there


def test_he_goes_on_when_a_map_of_nothing_is_dropped():
    """蜀山故道贰层, 20261230-224623, t=483: where that map had been entered from was taken for where he had just been, and `walk_to` failed."""
    a = A.Atlas()
    a.areas = {1: A.Area(1, trail=[(0, 0), (9, 9)]), 2: A.Area(2, passing=True, trail=[(0, 0)], exits={(0, 0): (1, (9, 9))}), 3: A.Area(3, olive=True, trail=[(0, 0)])}
    a.area, a.pos, a._olive = a.areas[2], (0, 0), True
    assert a._stand(np.full(A.SIZE, A.FLOOR, np.uint8), a.areas[3], (4, 4)) and set(a.areas) == {1, 3} and a.pos == (4, 4)


@pytest.fixture
def terrace(forest):
    """A wide open place, as on the sand of 蜀山故道贰层: it goes on below a terrace, on which he can stand as well, also where that lies over rock."""
    below = place([(120, 120, 460, 380)])
    below[150:170, 150:210] = below[330:350, 180:260] = below[140:200, 420:430] = A.SOLID
    below[260:380, 330:460] = A.SOLID
    for box in ((149, 170, 149, 210), (329, 350, 179, 260), (139, 200, 419, 430)):
        t, b, l, r = box
        for rows, columns in ((slice(t, t + 3), slice(l, r)), (slice(b - 1, b + 2), slice(l, r)), (slice(t, b + 2), slice(l, l + 3)), (slice(t, b + 2), slice(r - 1, r + 2))):
            below[rows, columns] = A.WALL
    below[257:260, 327:460] = below[257:380, 327:330] = A.WALL
    above = np.zeros_like(below, bool)
    above[205:320, 270:380] = True
    for x, y in ((270, 205), (276, 300), (360, 205)):
        above[y : y + 9, x : x + 9] = False
    w = Levels(below, above, at=(200, 240))
    w.lit[0][:] = True  # it is not dark there
    return w


def walk(k, w, *way):
    """Hold these keys down for so many seconds, one after the other."""
    k.win.point(400, 300, 0)
    for key, seconds in way:
        w.key_down(key)
        for _ in range(round(seconds / 0.05)):
            k.win.sleep(0.05)
            k.win.capture()
        w.key_up(key)
    k.idle()


def cross_below(k, w):
    k.atlas.look(w.capture())
    k.atlas.area.name = "沙地"
    k.atlas.area.marks["圆阵"] = (0, 0)
    for _ in range(40):
        if w.at[0] > 410:
            break
        walk(k, w, ("right", 0.5))


def test_ground_that_goes_on_below_a_terrace_is_one_map(terrace, tmp_path):
    """蜀山故道贰层, 20261230-224623, t=400 to 750: he walked in and out below such patches, was taken to be on top of them, and ten maps were begun within 6 minutes."""
    w, k = terrace, kit(terrace, tmp_path)
    cross_below(k, w)
    low = k.atlas.area
    assert w.at[0] > 380 and not w.up and off(k, w, (200, 240)) < 3, (w.at, k.atlas.pos)
    assert low.id == 1 and low.label == "#1「沙地」" and low.marks == {"圆阵": (0, 0)} and low.roofs and not low.olive
    assert [a.id for a in k.atlas.areas.values() if a.trail] == [1]
    assert low.way(k.atlas.pos, (0, 0), near=3)[1]  # straight back, below the terrace
    y, x = 240 - 200 + low.origin[1], 300 - 240 + low.origin[0]
    assert (low.codes[230 - 240 + low.origin[1] : 250 - 240 + low.origin[1], 290 - 200 + low.origin[0] : 320 - 200 + low.origin[0]] == A.FLOOR).all(), (y, x)
    assert "上层" not in k._draw(low)[1] + k.opening()  # he has never been up there


def test_on_top_of_the_terrace_he_is_on_the_upper_map(terrace, tmp_path):
    """20261230-233304, t=143 to 214: he stood on such a patch, and walked on over the walls below it and out over the rock. To the ground beside it there was only a leap."""
    w, k = terrace, kit(terrace, tmp_path)
    cross_below(k, w)
    k.atlas.save()
    b = A.Atlas(k.atlas.folder)
    assert b.areas[1].roofs and b.areas[b.areas[1].over].under is b.areas[1] and b.areas[b.areas[1].over].roofs
    w.at, w.up = [300.0, 240.0], True
    for _ in range(6):
        k.win.sleep(0.05)
        k.win.capture()
    walk(k, w, ("right", 1.0), ("down", 1.0), ("right", 0.5))
    top = k.atlas.area
    assert w.up and w.below[int(w.at[1]), int(w.at[0])] == A.SOLID, w.at
    assert top.id == k.atlas.areas[1].over and off(k, w, (200, 240)) < 4, (top.id, w.at, k.atlas.pos)
    assert not top.way(k.atlas.pos, (0, 0), near=3)[1]  # there is an edge all around him
    w.at, w.up = [230.0, 250.0], False  # he has leapt down
    walk(k, w, ("left", 0.3), ("up", 0.3), ("left", 0.3))
    assert k.atlas.area.id == 1 and off(k, w, (200, 240)) < 4, (k.atlas.area.id, w.at, k.atlas.pos)


def test_maps_of_the_same_place_do_not_hide_each_other(sample):
    """蜀山故道贰层, 20261231-001946, t=646, 877 and 1560: each time a game was loaded there one more map was begun, as he was found on several of them equally well. One of them was kept in the dark."""
    a = A.Atlas()
    a.look(with_scene(sample("sand_1")))
    first = a.area
    a.areas[2] = A.Area(2, codes=first.codes.copy(), origin=first.origin, dark=True, trail=[(200, 200)])
    a.areas[3] = A.Area(3, codes=first.codes.copy(), origin=first.origin, trail=[(0, 0)], dark=True)
    a.area, a.sure, a._away = a.areas[2], False, True
    a.pos, a._loads = (200, 200), True
    for _ in range(4):
        a.look(with_scene(sample("sand_2")))
    assert a.area.id in (1, 3) and set(a.areas) == {1, 2, 3} and math.dist(a.pos, (0, 0)) <= 1, (a.area.id, a.pos, set(a.areas))


def test_the_edge_of_a_terrace_is_no_wall_below_it(sample):
    """蜀山故道贰层: with fixed colours the patch was unknown or a wall as the scene behind the small map changed."""
    for name in ("sand_1", "sand_2"):
        view, patch = A.below_roofs(sample(name)), np.s_[124:160, 120:165]
        assert (view[patch] == A.WALL).sum() == 0 and (view[patch] == A.FLOOR).mean() > 0.95 and (view == A.WALL).sum() > 1000


def test_walls_as_thin_as_one_px(sample):
    """蜀山, 20261231-024127: the small map is drawn on a smaller scale there, and hardly any px of the walls has their colour. After a fight, t=2630, he was not found again, and one more map was begun."""
    for name in ("stones_1", "stones_3"):
        assert (A._by_colour(sample(name)) == A.WALL).sum() < 25 and (A.read(sample(name)) == A.WALL).sum() > 100, name
    a = A.Atlas()
    a.look(with_scene(sample("stones_1")))
    a.sure, a._away = False, True
    for _ in range(4):
        a.look(with_scene(sample("stones_3")))
    assert a.sure and set(a.areas) == {1} and math.dist(a.pos, (-37, -3)) <= 3, (set(a.areas), a.pos)


def test_a_way_of_stones_leads_on_over_the_line_at_its_end(sample):
    """蜀山, 20261231-024127, t=2700: the way is as orange as the walls, but 5 px broad, and the edge of the yard runs across its end. Below that end the edge is a wall."""
    y, x = A.HERO
    view = A.read(sample("stones_4"))[y - 29 : y - 20, x + 22 : x + 56]
    assert (view[0] == A.FLOOR).all() and (view[3:, 14:22] == A.WALL).any(1).all(), view


def test_a_thin_line_that_he_has_walked_over_stays_open():
    """The arrow hides the end of the way when he is there, and the edge of the yard is all that is left of it: he had just come in there, and there was no way back on the map."""
    y, x = A.HERO
    line = np.full(A.SIZE, A.FLOOR, np.uint8)
    line[:, x + 20 : x + 22] = A.WALL
    way = line.copy()
    way[y - 3 : y + 4] = A.FLOOR
    for thin in (True, False):
        a = A.Area(1, thin=thin)
        for view in (way, line):
            for _ in range(A.SURE + 1):
                a.paint(view, (0, 0))
            a.trail = [(i, 0) for i in range(0, 40, 2)]
        assert a.way((0, 0), (38, 0), near=3)[1] == thin


def test_a_way_of_stones_is_no_roof(sample, tmp_path):
    """蜀山, 20261231-041653: he came from such a way onto a yard, as from below a roof, and a level above it was made up. The smaller scale goes for all of that place, and is kept with its map."""
    a = A.Atlas(tmp_path)
    for _ in range(A.THINLY + 1):
        a.look(with_scene(sample("stones_1")), 0.1)
    assert a.area.thin
    for thin in (True, False):
        a.area.thin, a._brown, a._between = thin, 0.0, False
        assert a._comes_out(with_scene(sample("stones_1")), 0.1) != thin
    a.area.thin = True
    a.save()
    assert A.Atlas(tmp_path).area.thin
