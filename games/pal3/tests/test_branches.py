"""神树, 20261231-143619: branches are orange across teal, and the leaves beside them blue with an orange rim. All of that can be walked."""

import json
import math

import fake_pal3
import numpy as np
import pytest
from fake_pal3 import Pal3
from test_pal3_kit import kit, off
from test_walk_to import Walk, pair

from games.pal3 import atlas as A
from games.pal3.kit import NOWHERE, Kit

ORANGE, PETAL = 8, 9  # the petals of a flower are teal on the small map
START = (206, 203)


class Tree(Pal3):
    """He walks on what is orange, too, and on flowers."""

    def _step(self, dt, a):
        drawn, self.places = self.places, [np.where(p >= ORANGE, A.FLOOR, p) for p in self.places]
        super()._step(dt, a)
        self.places = drawn


def tree() -> Tree:
    """A branch to the east and one from there to the south, a leaf above the first, one at the end of the other, and a third that hangs on nothing."""
    out = np.full((700, 700), A.SOLID, np.uint8)
    for x, y, x2, y2 in ((200, 200, 420, 207), (413, 200, 420, 330), (330, 300, 420, 307)):
        out[y:y2, x:x2] = ORANGE
    for x, y, x2, y2 in ((300, 150, 350, 204), (390, 326, 444, 380), (220, 250, 270, 290)):
        out[y:y2, x:x2] = ORANGE
        out[y + 4 : y2 - 4, x + 4 : x2 - 4] = A.FLOOR
    return Tree([out], START)


@pytest.fixture(autouse=True)
def ink(monkeypatch):
    monkeypatch.setattr(fake_pal3, "INK", {**fake_pal3.INK, ORANGE: (177, 105, 38), PETAL: (10, 116, 121)})


def test_he_is_led_along_the_branches_and_over_the_leaves(tmp_path):
    """walk_on_map said 7 times that there is no way: with leaves in view the branches were taken for walls."""
    w = tree()
    k = kit(w, tmp_path)
    k.hold(["right"], 3)
    assert k.atlas.area.orange and len(k.atlas.areas) == 1
    for x, y in ((325, 175), (416, 350), (340, 303), (210, 203)):
        ok, text = k._go((x - START[0], y - START[1]))
        assert ok and math.dist(w.at, (x, y)) < 15 and off(k, w, START) < 3, (text, w.at)
    assert not k.atlas.area.way(k.atlas.pos, (245 - START[0], 270 - START[1]))[1]  # no branch leads to that leaf
    k.atlas.save()
    assert A.Atlas(k.atlas.folder).area.orange


def test_a_map_with_the_branches_as_walls_is_put_right(tmp_path, monkeypatch):
    """#212 as it was kept."""
    a, w = A.Atlas(tmp_path), tree()
    with monkeypatch.context() as m:
        m.setattr(A, "among_leaves", lambda codes: False)
        m.setattr(A, "on_orange", lambda codes: False)
        for x in range(206, 410, 3):
            w.at = [x, 203]
            a.look(w.capture(), 0.12)
    goal = 325 - START[0], 175 - START[1]
    assert not a.area.orange and not a.area.way(a.pos, goal)[1]
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 14}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert b.area.orange and b.area.way(b.pos, goal)[1]


def test_what_was_not_lit_is_taken_off_such_a_map(tmp_path):
    """#208: the first looks, from the leaf where he came in, had taken all that was not lit yet for ground. Blocks as broad as on #174 stay."""
    a = A.Atlas(tmp_path)
    area = a.areas[1] = A.Area(1, trail=[(0, 0)], orange=True)
    area.codes[250:262, 200:300], area.codes[262:287, 200:225], area.codes[100:200, 240:420] = A.FLOOR, A.FLOOR, A.FLOOR
    a.area = area
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 14}), encoding="utf-8")
    codes = A.Atlas(tmp_path).area.codes
    assert not codes[100:200, 240:420].any() and (codes[250:262, 200:300] == A.FLOOR).all() and (codes[262:287, 200:225] == A.FLOOR).all()


BRANCH, FLOWER, LEAF = (-40, 0), (0, 0), (40, 0)


def over_a_flower(i: int, orange: bool, steps: bool = True) -> A.Area:
    """Two branches that end 36 px from each other, and his steps from one to the other over a flower, which is teal on the small map, like all else there."""
    area = A.Area(i, trail=[(x, 0) for x in range(-60, 62, 3)] if steps else [(-60, 0), (-58, 0)], orange=orange)
    area.codes[150:370, 150:370] = A.SOLID
    for x in (180, 276):
        area.codes[252:261, x : x + 60] = A.WALL
    area.codes = A.plain(area.codes, True) if orange else area.codes
    return area


def leads(area: A.Area) -> bool:
    return area.way(BRANCH, LEAF)[1]


@pytest.mark.parametrize("orange", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("steps", [(True, False), (False, True)])
def test_his_steps_over_a_flower_are_not_lost_when_two_maps_become_one(orange, steps):
    """#214 became a part of #208 right after he had gone over the flower, 20261231-160757, t=115.9."""
    a = A.Atlas()
    a.areas = {i: over_a_flower(i, *x) for i, x in enumerate(zip(orange, steps), 1)}
    a.area = a.areas[1]
    a.unite(a.areas[1], a.areas[2], (0, 0))
    assert list(a.areas) == [1] and a.area.orange and leads(a.area)


def test_steps_taken_before_it_is_known_that_he_walks_on_orange_are_ground():
    area = over_a_flower(1, False)
    area.links = [A.Link(BRANCH, LEAF, "sent"), A.Link(LEAF, BRANCH, "sent")]
    assert not leads(area)
    area.walk_on_orange()
    assert leads(area) and not area.links  # no more than to walk


@pytest.mark.parametrize("how, there", [("sent", True), ("jump", False), ("click", False)])
def test_a_map_on_which_his_steps_are_no_ground_is_put_right(tmp_path, how, there):
    """#208 was kept like that. What he leapt over stays a gap."""
    a = A.Atlas(tmp_path)
    a.area = a.areas[1] = over_a_flower(1, True)
    a.area.links = [A.Link((-21, 0), (21, 0), how)]
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 15}), encoding="utf-8")
    area = A.Atlas(tmp_path).area
    assert leads(area) is there and area.is_solid(FLOWER) is not there and len(area.links) == (not there)


def test_he_is_led_back_over_the_flower(tmp_path, monkeypatch):
    """By the keys, in his own steps, though it was not known yet that he walks on orange when he went there."""
    w = tree()
    w.places[0][207:252, 238:254] = PETAL
    k = kit(w, tmp_path)
    with monkeypatch.context() as m:
        m.setattr(A, "among_leaves", lambda codes: False)
        m.setattr(A, "on_orange", lambda codes: False)
        k.hold(["right"], 1.6)
        k.hold(["down"], 2.6)
    area = k.atlas.area
    assert w.at[1] > 255 and not area.orange and off(k, w, START) < 3
    area.walk_on_orange()
    ok, text = k._go((0, 0))
    assert ok and math.dist(w.at, START) < 15, (text, w.at)


def test_leaves_are_ground_and_what_is_not_lit_is_not(sample):
    fork = A.as_drawn(sample("branches_fork"))
    assert A.bordered(fork) and A.among_leaves(fork) and A.enclosed(fork).sum() > 2500
    view = A.plain(fork, True)
    assert (view[A._whole(fork == A.WALL)] == A.FLOOR).all() and (view[fork == A.SOLID] != A.FLOOR).mean() > 0.99
    leaf = A.as_drawn(sample("branches_leaf"))  # he stands on one; to the right lies a strip that is not lit
    on = A.enclosed(leaf)
    assert on[A._ring & (leaf == A.FLOOR)].mean() > 0.9 and not on[:, 150:][leaf[:, 150:] == A.FLOOR].all()
    dark = A.as_drawn(sample("branches_lit_bit"))  # only a bit around him is
    assert (dark == A.FLOOR).sum() > 15000 and A.enclosed(dark).sum() < 1000


def test_a_bridge_in_a_town_is_no_branch(sample):
    """He stands on an orange line across teal there as well, 20261229-033443, t=1658."""
    codes = A.as_drawn(sample("pier_narrow"))
    assert A._on_narrow(codes) and not A.among_leaves(codes) and not A.on_orange(codes)


def test_from_a_leaf_onto_a_branch_he_stays_on_one_map():
    """On the leaf where he came to 神树壹层 the map was begun as it is drawn; on the branch the same was read otherwise, and he was not found on it."""
    a, w = A.Atlas(), tree()
    for x, y in [(325, y) for y in range(170, 204, 3)] + [(x, 203) for x in range(325, 210, -3)]:
        w.at = [x, y]
        a.look(w.capture(), 0.12)
    assert a.sure and len(a.areas) == 1 and a.area.orange and math.dist(a.pos, (211 - 325, 203 - 170)) < 4, a.pos


@pytest.mark.parametrize("m, n", [(np.array([[1, 0, 1], [1, 1, 1], [0, 0, 0], [1, 0, 1]], bool), 3), (np.zeros((4, 5), bool), 0), (np.ones((3, 3), bool), 1)])
def test_what_hangs_together_has_one_number(m, n):
    parts = A._parts(m)
    assert ((parts > 0) == m).all() and len(np.unique(parts[m])) == n


def test_the_cursor_does_not_stay_on_the_frame_of_the_small_map(sample):
    """He was sent to (200, 415), and the player was told that the small map is not open."""
    assert not A.is_open(sample("cursor_on_frame"))

    class Pointed(Walk):
        def point(self, x, y, seconds=0.5):
            self.at = x, y
            return self.capture()

    for parts in ([(pair(sample, "stands_pier"), 99)], [(pair(sample, "goes"), 1.0), (pair(sample, "stands_pier"), 99)]):
        win = Pointed(pair(sample, "stands_pier")[0], *parts)
        next(t for t in Kit(win).tools() if t.name == "walk_to").do({"x": 200, "y": 415})
        assert win.at == NOWHERE
