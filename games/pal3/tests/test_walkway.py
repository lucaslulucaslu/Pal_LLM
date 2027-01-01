"""A walkway above a maze whose ground is orange all over, as in 锁妖塔, 20261231-165655: it is a brighter orange on the small map, and olive where it lies over rock."""

import math

import numpy as np
import pytest

from games.pal3 import atlas as A

Y, X = A.HERO


@pytest.fixture
def looks(sample) -> list[np.ndarray]:
    """Beside it on the ground, t=2100, at the foot of the stairs, 2200, on the walkway where it turns to the stairs, 2529, and on it above rock, 2685; and a hall of 神魔之井, 20261231-112552, t=23."""
    out = []
    for part in np.split(sample("walkway"), 5, 1):
        f = np.full((600, 800, 3), 90, np.uint8)
        f[384:600, :224] = part
        out.append(f)
    return out


def goes_on(a, frame, far) -> None:
    """He walks to the south (or to the north), 2 px at each look: what is drawn slides the other way, and the place that the arrow hid at first comes into view."""
    for by in range(0, far, 2 if far > 0 else -2):
        f = frame.copy()
        part = f[A.TOP : A.TOP + A.SIZE[0], A.LEFT : A.LEFT + A.SIZE[1]]
        part[Y - 9 : Y + 10, X - 3 : X + 4] = A.COLOURS[A.OLIVE][1]  # the arrow does not slide along
        part[:] = np.roll(part, -by, 0)
        assert a.look(f, 0.1), by


def test_it_is_a_level_of_its_own(looks, tmp_path):
    a = A.Atlas(tmp_path)
    for _ in range(A.BARES + 1):
        a.look(looks[0], 0.1)
    low = a.area
    up = a.areas[low.over]
    assert low.paved and up.paved and up.under is low
    bar = A._broad(A._coloured(looks[0], A.RED))
    assert bar.sum() > 1000
    assert (up.view(a.pos)[bar] == A.FLOOR).mean() > 0.95 and (low.view(a.pos)[bar] == A.FLOOR).mean() > 0.95  # the ground goes on below it
    beside = A._coloured(looks[0], 0) & ~A.widened(bar, 4)
    assert beside.sum() > 5000
    assert (low.view(a.pos)[beside] == A.FLOOR).mean() > 0.98 and not (up.view(a.pos)[beside] == A.FLOOR).any()
    a.save()
    b = A.Atlas(tmp_path)
    assert b.area.paved and b.areas[b.area.over].paved and b.areas[b.area.over].under is b.area


def test_the_stairs_are_part_of_it(looks):
    """To the ground below they are solid."""
    a = A.Atlas()
    for _ in range(A.BARES + 1):
        a.look(looks[1], 0.1)
    low, up = a.area, a.areas[a.area.over]
    stairs = A._broad(A._coloured(looks[1], A.OLIVE))
    stairs[: Y - 60] = False
    assert stairs.sum() > 400
    assert (up.view(a.pos)[stairs] == A.FLOOR).mean() > 0.95 and not (low.view(a.pos)[stairs] == A.FLOOR).any()
    assert up.name == "" and up.walked >= A.YOUNG


def test_above_rock_he_is_on_it(looks):
    """He was taken to stand in the midst of the rock, and walk_on_map found no way from there."""
    a = A.Atlas()
    a.look(looks[3], 0.1)
    low = a.area
    x, y = (int(v) for v in np.argwhere(low.view((0, 0)) == A.FLOOR)[0][::-1] - (X, Y))
    low.trail.append((x, y))  # he has been on the ground before
    goes_on(a, looks[3], 30)
    assert a.area.id == low.over and a.area.under is low
    assert any(i == low.id for i, _ in a.area.exits.values())
    reached = np.nonzero(a.area.reachable(a.pos))[0]
    assert A.STEP * (reached.max() - reached.min()) > 90  # all along it


def test_he_may_come_there_on_the_upper_level(looks):
    """Then there is no way down where he was first seen, and what he has marked belongs to that level."""
    a = A.Atlas()
    a.look(looks[3], 0.1)
    low = a.area
    low.marks["here"], low.exits[a.pos] = a.pos, (77, (5, 5))
    a.areas[77] = A.Area(77, exits={(5, 5): (low.id, a.pos)})
    goes_on(a, looks[3], 30)
    assert a.area.id == low.over and a.area.marks == {"here": (0, 0)} and not low.marks and not low.exits
    assert a.area.exits == {(0, 0): (77, (5, 5))} and a.areas[77].exits == {(5, 5): (a.area.id, (0, 0))}


def test_beside_the_bends(looks):
    """Where it lies over ground nothing tells on which level he is: he stays where he was."""
    a = A.Atlas()
    for _ in range(A.BARES + A.SURE + 2):
        a.look(looks[2], 0.1)
    up = a.areas[a.area.other]
    assert a.area.over == up.id and math.dist(a.pos, (0, 0)) < 3
    a.area, a.pos = up, (0, 0)
    for _ in range(A.SURE + 2):
        assert a.look(looks[2], 0.1) and a.area is up


def test_not_in_the_halls_of_the_maze_with_brown_bands(looks):
    """Their ground is orange all over as well, but the maze beside them is blue: see test_bands."""
    assert A.all_orange(looks[4]) and not A.has_bars(looks[4])
    assert all(A.has_bars(f) for f in looks[:3])
    a = A.Atlas()
    for _ in range(A.SURE):
        a.look(looks[4], 0.1)
    assert not any(x.paved for x in a.areas.values())


def test_a_look_is_not_read_twice(looks):
    """But it is read anew when something has changed in it."""
    first = A.as_drawn(looks[0])
    first[:] = 9
    assert A.as_drawn(looks[0]).max() <= A.SOLID
    f = looks[0].copy()
    f[A.TOP + 20 : A.TOP + 40, A.LEFT + 60 : A.LEFT + 80] = A.COLOURS[2][1]
    assert (A.as_drawn(f)[22:38, 62:78] == A.SOLID).all()


def test_when_he_is_seen_again_above_ground(looks):
    """A menu was open, and the walkway lies over ground there: he is still on it, and where it goes on over rock no way down is kept."""
    a = A.Atlas()
    for _ in range(A.BARES + 1):
        a.look(looks[2], 0.1)
    low, up = a.area, a.areas[a.area.over]
    low.trail += [(x, 4) for x in range(-20, 20, 2)]  # he has walked below it
    a.area, a.pos = up, (0, 0)
    a.look(looks[2], 0.1)
    for _ in range(5):
        a.look(np.zeros((600, 800, 3), np.uint8), 0.1)
    for _ in range(A.STRANGE + 2):
        a.look(looks[2], 0.1)
    assert a.sure and a.area is up
    assert not up.exits and not low.exits


def test_a_level_that_was_only_guessed_has_no_way_up(looks):
    a = A.Atlas()
    a.look(looks[3], 0.1)
    low = a.area
    x, y = (int(v) for v in np.argwhere(low.view((0, 0)) == A.FLOOR)[0][::-1] - (X, Y))
    low.trail.append((x, y))
    a._guessed = True
    goes_on(a, looks[3], 30)
    assert a.area.id == low.over and not a.area.exits and not low.exits and not a._guessed
