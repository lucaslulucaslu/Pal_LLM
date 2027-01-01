"""蜀山, 20270101-000328, t=440 to 484: on the way to the back door of 剑楼 he stood on the outer line of its stairs, was taken to be on them, and ended in the corner on their other side."""

import math

import numpy as np
import pytest
from fake_pal3 import Pal3, place
from test_on_the_way import Edge
from test_pal3_kit import kit

from games.pal3 import atlas as A
from pal_llm.pictures import widened

ZERO, PAD, DOOR = (110, 75), 120, (-7, 43)  # where the positions of that map begin in the sample; what is added around it


def _beside_the_stairs(sample, y: int, north: float) -> tuple:
    """He has walked onto the line from the west, with the map as it was before."""
    kept, begin = sample("back_stairs"), (-26, y)
    codes = np.pad(kept[..., 0] // 80, PAD)
    w = Edge([np.where(codes == A.UNSEEN, A.SOLID, codes)], [begin[i] + ZERO[i] + PAD for i in (0, 1)])
    w.walk = np.pad(kept[..., 1] > 0, PAD)
    k = kit(w)
    area = k.atlas.area
    area._room((0, 0), 160)
    x, y = (area.origin[i] - int(w.at[i]) for i in (0, 1))
    part = w.places[0][100:-100, 100:-100]
    area.codes[y + 100 : y + 100 + part.shape[0], x + 100 : x + 100 + part.shape[1]] = part
    k._off()
    k._keys(("right",))
    for _ in range(14):
        w.sleep(0.06)
        w_ = k.win.capture()
    k._keys()
    w.north = north
    k.win.capture()
    assert w_ is not None and k.atlas.pos[0] + begin[0] == -13, k.atlas.pos
    return k, w, begin


@pytest.mark.parametrize("y", [36, 38, 41])
@pytest.mark.parametrize("north", [310, 130, 200])
def test_from_beside_the_stairs_he_goes_round_to_their_foot(sample, y, north):
    """Before he pushed against their side for 2 s and more, and stopped there or went round to the other side."""
    k, w, begin = _beside_the_stairs(sample, y, north)
    since = w.t
    ok, said = k._go((DOOR[0] - begin[0], DOOR[1] - begin[1]))
    x, y = (w.at[i] - PAD - ZERO[i] for i in (0, 1))
    assert ok and -11 <= x <= -4 and w.t - since < 4, (said, (x, y), w.t - since)


@pytest.mark.parametrize("begin", [(-2, 41), (5, 34), (0, 36), (14, 28)])
@pytest.mark.parametrize("north", [310, 0, 130, 270])
def test_from_the_other_side_of_the_stairs_he_goes_round_to_their_foot(sample, begin, north):
    """t=457 to 484: that side is not on the map. The door lies 5 px behind it, and only the door itself was shut: he was held there, or said to have arrived where he stood."""
    codes = np.pad(sample("back_stairs")[..., 0] // 80, PAD)
    w = Edge([np.where(codes == A.UNSEEN, A.SOLID, codes)], [begin[i] + ZERO[i] + PAD for i in (0, 1)], north=north)
    w.walk = np.pad(sample("back_stairs")[..., 1] > 0, PAD)
    w.walk[42 + ZERO[1] + PAD :, -4 + ZERO[0] + PAD :] = False  # he was never farther south than (-2, 41) there
    k = kit(w)
    area = k.atlas.area
    area._room((0, 0), 160)
    x, y = (area.origin[i] - int(w.at[i]) for i in (0, 1))
    part = w.places[0][100:-100, 100:-100]
    area.codes[y + 100 : y + 100 + part.shape[0], x + 100 : x + 100 + part.shape[1]] = part
    since = w.t
    ok, said = k._go((DOOR[0] - begin[0], DOOR[1] - begin[1]))
    x, y = (w.at[i] - PAD - ZERO[i] for i in (0, 1))
    assert ok and -11 <= x <= -4 and y > 33 and w.t - since < 12, (said, (x, y), w.t - since)


SLAB, CORNER = (176, 97), (64, 63)  # where he stood in the hall of 水幕, 20270101-044102, t=1336, and where the positions of that map begin in the sample


def _on_the_slab(sample, start: tuple, north: float = 0) -> tuple:
    """The map as it was then, with his steps; he can go wherever it has ground or he has gone."""
    kept, pad = sample("slab_in_the_hall"), 120
    codes, at = np.pad(kept[..., 0] // 80, pad), [start[i] + CORNER[i] + pad for i in (0, 1)]
    w = Edge([np.where(codes == A.UNSEEN, A.SOLID, codes)], at, north=north)
    y, x = np.nonzero(kept[..., 1])
    steps = [(int(x[n]) - CORNER[0] - start[0], int(y[n]) - CORNER[1] - start[1]) for n in kept[y, x, 1].argsort()]
    w.walk = np.pad(widened(kept[..., 1] > 0, 3), pad) | (codes == A.FLOOR)
    k = kit(w)
    area = k.atlas.area
    area._room((0, 0), 300)
    x, y = (area.origin[i] - at[i] for i in (0, 1))
    area.codes[max(0, y) : y + codes.shape[0], max(0, x) : x + codes.shape[1]] = codes[max(0, -y) :, max(0, -x) :][: area.codes.shape[0] - max(0, y), : area.codes.shape[1] - max(0, x)]
    area.trail = steps
    return k, w, lambda p: (p[0] - start[0], p[1] - start[1])


@pytest.mark.parametrize("north", [0, 80, 160, 310])
@pytest.mark.parametrize("goal", [(116, 131), (105, 110)])
def test_from_ground_that_is_cut_off_he_goes_back_as_he_came(sample, north, goal):
    """The edges of the slab are drawn so thick that hardly any ground is left of it, and a wall lies before the bank. The way began beyond its outer edge: he pushed against that, and gave up after 8 s."""
    k, w, at = _on_the_slab(sample, SLAB, north)
    assert any(math.dist(p, at((2, 111))) < 6 for p in k.atlas.area.open_ends((0, 0)))  # what goes on at the bank is shown as well
    assert not k._in_vain(at(goal))
    ok, said = k._go(at(goal))
    assert ok and "退了一段" in said and math.dist(k.atlas.pos, at(goal)) < 15 and w.t < 20, (said, k.atlas.pos, w.t)


def test_he_goes_back_only_if_he_has_to(sample):
    k, w, at = _on_the_slab(sample, (116, 131))
    area = k.atlas.area
    assert area.ashore((0, 0)) is None and not area.route((0, 0), at((105, 110)))
    beyond = area.ashore(at(SLAB))
    assert beyond.how == "back" and math.dist(beyond.end, at((146, 90))) < 3
    near = area.centre(area._nearest(*(lambda x: (x.free, x.joints))(A.Pieces(area)), area.cell(at(SLAB))))
    assert not area.route(at(SLAB), near)  # the ground before him, if it is that he wants to get to
    area.trail = [p for p in area.trail if math.dist(p, at(SLAB)) < 15]
    assert area.ashore(at(SLAB)) is None  # nobody knows how he came there


def test_a_bar_lets_no_way_through_however_it_lies():
    """It goes across the way to either side, and where there is no way round it none is found."""
    for turn in range(0, 360, 15):
        a, area = math.radians(turn), A.Area(1, trail=[(0, 0)])
        area.codes[:] = A.FLOOR
        q = round(20 * math.cos(a)), round(20 * math.sin(a))
        bars = area.bar((0, 0), q)
        line, whole = area.way((0, 0), q, bars=bars)
        assert whole and math.dist(line[-1], q) < 3 and min(math.dist(p, b) for p in line for b in bars) >= 1, (turn, line)
        across = np.array([math.cos(a), math.sin(a)])
        beside = [abs(p[0] * across[1] - p[1] * across[0]) for p in line if 1 < np.dot(p, across) < 5]
        assert max(beside) > 3, (turn, line)


def test_something_stands_on_the_goal_itself():
    """Then there is no way round it, and he does not go on and on: it is told that he is near, and that something is in the way."""
    w = Pal3([place([(150, 150, 400, 300)], rocks=40)], (200, 220))
    w.people = [(260, 220), (264, 220), (260, 224), (264, 224)]
    ok, said = kit(w)._go((62, 2))
    assert ok and "不到 15 格，有图上没有的东西挡着" in said and w.t < 32, (said, w.at, w.t)


def _wall(thick: int) -> A.Area:
    area = A.Area(1)
    area.codes[:] = A.FLOOR
    area.codes[:, 256 : 256 + thick] = A.WALL
    area.trail = [(0, 0)]
    return area


def test_he_is_on_the_side_of_a_thick_wall_that_he_has_come_from():
    area = _wall(4)
    x = 256 - area.origin[0]
    assert area.foothold([(x - 5, 0), (x - 2, 0), (x + 1, 0), (x + 2, 1)])[0] == x - 1
    assert area.foothold([(x + 8, 0), (x + 5, 0), (x + 2, 0), (x + 1, 1)])[0] == x + 4
    assert area.foothold([(x - 5, 0), (x + 2, 0), (x + 4, 0), (x + 3, 0)]) == (x + 3, 0)  # he has gone right across it
    assert area.foothold([(x + 2, 0)]) == (x + 2, 0)  # no telling
    assert area.foothold([(x - 30, 0), (x + 2, 0)]) == (x + 2, 0)
    assert area.foothold([(x - 2, 0), (x - 1, 0)]) == (x - 1, 0)  # on the ground


def test_lines_he_can_walk_on_do_not_hold_him_on_one_side():
    """At the pier of 渝州北部 he walks on them, as what is drawn lies beside it."""
    area = _wall(2)
    x = 256 - area.origin[0]
    assert area.foothold([(x - 5, 0), (x - 2, 0), (x + 1, 0)]) == (x + 1, 0)


class Corner(Pal3):
    """He stands in a corner that holds him. Only to the west he gets a bit farther, less than the small map shows, and only from there the way to the north is free."""

    nudge, held_at = 0.6, (230.0, 220.0)

    def capture(self) -> np.ndarray:
        f = super().capture().copy()
        y, x = np.mgrid[100:380, 200:700]
        at = np.stack(((y + 14 * self.at[1]) // 24, (x + 14 * self.at[0]) // 24)).astype(int)
        f[100:380, 200:700] = (40 + (at[0] * 7 + at[1] * 13) % 11 * 16)[..., None]  # the ground, as the view follows him
        return f

    def _step(self, dt: float, a: float) -> None:
        x, y = self.at[0] - self.held_at[0], self.at[1] - self.held_at[1]
        if abs(x) < 1.5 and abs(y) < 0.1:
            way = round(math.degrees(a) % 360 / 45) % 8 * 45
            if way == 270 and x > -self.nudge:
                self.at[0] -= 25 * dt
                return
            if way != 0 or x > -0.3:
                return
        super()._step(dt, a)


@pytest.mark.parametrize("nudge", [0.6, 0.0])
def test_if_he_has_moved_a_bit_he_tries_the_eight_ways_once_more(nudge):
    """t=476 to 484. And if he has not, that is told as soon as before."""
    w = Corner([place([(150, 150, 400, 280)], rocks=40)], Corner.held_at)
    w.nudge = nudge
    k = kit(w)
    ok, said = k._go((100, 0))
    assert ok == (nudge > 0) and w.t < (20 if nudge else 5), (said, w.at, w.t)
    assert ok or "一步也挪不动" in said, said
