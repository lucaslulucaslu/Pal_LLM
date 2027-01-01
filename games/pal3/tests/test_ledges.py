"""The ramps of 蜀山故道贰层, which lie close above each other: exploring one of them, and being known again there after a saved game was loaded.
The samples are the maps as they were kept after 20261231-001946, laid where #118 has them, with its place (-70, -200) in the corner."""

import math

import numpy as np
import pytest
from fake_pal3 import Pal3, place
from test_pal3_kit import kit

from games.pal3 import atlas as A

CORNER = -70, -200


def _pointed(k, p) -> dict:
    """The point of the large map that stands for this place."""
    k._view({})
    (x0, y0), by = k._shown[1:]
    return {"x": (p[0] - x0 + 0.5) * by, "y": (p[1] - y0 + 0.5) * by}


def test_he_does_not_go_back_to_the_fork_and_up_another_ramp(sample):
    """t=1984: he had come to the end that the player had pointed at. All of the ramp was in view by then, and the only other end in view was on the
    one above it, by way of the fork: he turned round, and up there a head of stone pushed him off."""
    codes = sample("ledges_again_map")[..., 1] // 80
    start = 272, 193
    w = Pal3([np.where(codes == A.UNSEEN, A.SOLID, codes).astype(np.uint8)], start)
    k = kit(w)
    ends = k.atlas.area.open_ends(k.atlas.pos)
    lower = min(ends, key=lambda p: math.dist(p, (83, -15)))
    assert math.dist(lower, (83, -15)) < 6 and any(math.dist(p, (83, -32)) < 6 for p in ends), ends
    walk, east = w._walk, []

    def went(dt: float) -> None:
        walk(dt)
        east.append(w.at[0])

    w._walk = went
    said = k._explore(_pointed(k, lower))
    assert max(east) - w.at[0] < 10 and math.dist(w.at, (start[0] + 80, start[1] - 14)) < 15, (said.text, w.at)
    assert said.ok and "折回" in said.text and "没有去" in said.text, said.text


def test_out_of_a_nook_he_goes_on_all_the_same():
    """He sees only when he is in it that a nook is one: to go back the few steps is no other way."""
    w = Pal3([place([(200, 296, 316, 310), (282, 180, 296, 300)])], (210, 303))
    k = kit(w)
    said = k._explore(_pointed(k, k.atlas.area.open_ends(k.atlas.pos)[0]))
    assert w.at[1] < 215 or "岔路" in said.text, (said.text, w.at)


@pytest.mark.parametrize("apart, on", [(11, True), (16, False)])
def test_two_points_side_by_side_are_one_way_on(apart, on):
    """20270101-044102, t=251: where the light ended on a bridge it went on at two points 11 px apart. He went to one, then the bridge went on near the other, and he was told that it ends there.
    Farther apart they are two ways, and the other one is left aside as before."""
    w = Pal3([place([(200, 200, 400, 230)])], (210, 215))
    k = kit(w)
    area, goal = k.atlas.area, (50, -5)
    seen = [[goal, (goal[0], goal[1] + apart)], [(goal[0] + 12, goal[1] + apart)], []]
    area.open_ends = lambda p, least=2: seen[0 if p[0] < 40 else 1 if p[0] < 56 else 2]
    said = k._explore({})
    assert said.ok and "走到头" in said.text and (k.atlas.pos[0] > 56) is on and ("另外还有" in said.text) is not on, (said.text, k.atlas.pos)


def test_only_the_way_back_counts_as_going_back():
    k = kit(Pal3([place([(200, 200, 400, 214), (386, 200, 400, 330)])], (210, 207)))
    k._walked = [(0, 0)]
    k._go((60, 0))
    assert k.atlas.pos[0] > 50
    assert 40 < k._back((0, 0)) < 70 and k._back((100, 0)) < 15


def _kept(sample, *ids) -> A.Atlas:
    """These maps, as they were kept."""
    a, first, again = A.Atlas(), sample("ledges_map"), sample("ledges_again_map")
    pictures = {118: first[..., 0], 129: first[..., 1], 137: first[..., 2], 136: again[..., 0], 139: again[..., 1], 142: again[..., 2]}
    began = {118: (0, 0), 129: (0, 0), 137: (27, 10), 136: (27, 10), 139: (107, -40), 142: (107, -40)}  # where (0, 0) of each lies on #118
    for i in ids:
        x, y = began[i]
        area = a.areas[i] = A.Area(i, codes=np.pad(pictures[i] // 80, 256), origin=(256 + x - CORNER[0], 256 + y - CORNER[1]), trail=[(0, 0), (2, 0)], walked=A.YOUNG)
        area.dark, area.olive = i in (118, 129), i == 118
    if 129 in ids:
        a.areas[129].over, a.areas[118].under = 118, a.areas[129]
        a.areas[118].trail, a.areas[129].trail = [(107, -40), (125, -30)], [(346, 117)]
        a.areas[118].marks = {"贰层藤顶存档圆阵": (107, -40)}
    return a


@pytest.mark.parametrize("others", [(), (137,), (136, 137), (136, 137, 139), (136, 137, 139, 142)])
def test_after_loading_he_is_known_on_the_map_with_the_marks(sample, others):
    """t=1789, 1882 and 2052: each time a map of its own was begun, as those from before were all as much like the view as #118 is, and none of them so
    much like #118 that they counted as the same place: their walls lie 1 or 2 px off."""
    a = _kept(sample, 118, 129, *others)
    a._loads = True
    a.look(sample("ledges_loaded"))
    assert a.sure and a.area.id == 118 and math.dist(a.pos, (107, -40)) < 3 and len(a.areas) == 2 + len(others), (a.area.label, a.pos)


def _pushed_off(sample) -> A.Atlas:
    """The ledges and a cave far away, 520 x 520 px around where the look from the platform lies best on each."""
    a, codes = A.Atlas(), sample("pushed_off_maps") // 80
    for i, n, at in ((118, 0, (99, 106)), (129, 1, (99, 106)), (101, 2, (239, -272))):
        a.areas[i] = A.Area(i, codes=np.pad(codes[..., n], 256), origin=(256 + 260 - at[0], 256 + 260 - at[1]), trail=[at], walked=A.YOUNG, dark=True)
    a.areas[118].olive, a.areas[118].under, a.areas[129].over = True, a.areas[129], 118
    return a


def test_a_map_with_teal_and_hardly_any_walls_there_does_not_hide_the_right_one(sample):
    """20261231-001946, t=1386: a yellow head had pushed him down on a platform, and #139 was begun. #129 agreed by 0.92, but teal of a cave lay alike by 0.90."""
    a = _pushed_off(sample)
    a.look(sample("pushed_off"))
    assert a.sure and a.area.id == 118 and math.dist(a.pos, (99, 106)) < 3 and len(a.areas) == 3, (a.area.label, a.pos)


def test_it_does_count_if_the_best_one_has_other_walls_there(sample):
    a, view = _pushed_off(sample), A.read(sample("pushed_off"))
    cave, there = (0.9, 101, (239, -272), 0.7, 0.55), lambda p: (0.92, 118, p, 0.6, 1.0)
    a.areas[118].under = None
    a.areas[118].codes, a.areas[118].origin = a.areas[129].codes, a.areas[129].origin
    assert a._blank(view, cave, there((99, 106)))
    assert not a._blank(view, cave, there((99, 118)))
    assert not a._blank(view, there((99, 106)), there((99, 106)))


def test_maps_of_one_place_are_told_by_their_walls(sample):
    a = _kept(sample, 118, 129, 136, 137, 139, 142)
    low = a.areas[129]
    for i, by in ((136, (27, 10)), (137, (27, 10)), (139, (107, -40)), (142, (107, -40))):
        assert low.drawn_alike(a.areas[i], by), i
        assert not low.drawn_alike(a.areas[i], (by[0] + 14, by[1])), i
    assert low.alike(a.areas[139], (107, -40)) < A.TWINS
