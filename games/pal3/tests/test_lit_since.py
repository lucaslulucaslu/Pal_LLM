"""The first floor of 神树 was lit only around him, 20261231-143619, and whole when he came back, 20261231-152207, t=244: a second map of it was begun, without the marks of the first.
Shown with the fifth floor, of which there are pictures, see test_flower_in_the_light.py."""

import numpy as np
import pytest

from games.pal3 import atlas as A

ALONG_THE_BOUGH = slice(0, 10)


@pytest.fixture
def looks(sample) -> list[np.ndarray]:
    out = []
    for part in np.split(sample("tree_lit"), 16, 1)[ALONG_THE_BOUGH]:
        f = np.full((600, 800, 3), 90, np.uint8)
        f[384:600, :224] = part
        out.append(f)
    return out


def walked(looks) -> A.Atlas:
    a = A.Atlas()
    for f in looks:
        a.look(f, 0.3)
        a.look(f, 0.3)
    return a


@pytest.fixture
def tree(looks) -> A.Atlas:
    """The map as he left it, with no more on it than what lay around his steps, and two scraps of one step each."""
    a = walked(looks)
    area, lit = a.area, np.zeros(a.area.codes.shape, bool)
    area.orange, area.grows, area.codes = True, True, A.plain(area.codes, True)
    for p in area.trail:
        r, c = area._corner(p)
        lit[r : r + A.SIZE[0], c : c + A.SIZE[1]] |= A._far <= 30
    area.codes[~lit] = A.UNSEEN
    for i, (r, c) in ((2, (60, 30)), (3, (100, 110))):  # what is drawn there also lies well in other places
        scrap = a.areas[i] = A.Area(i, trail=[(0, 0)], walked=0)
        scrap.view((0, 0))[r : r + 20, c : c + 20] = A.read(looks[0])[r : r + 20, c : c + 20]
    a._orange = A.plain(A.as_drawn(looks[0]), True)
    return a


def test_scraps_do_not_hide_a_floor_that_is_lit_since(tree, looks):
    view = A.read(looks[0])
    found = tree._looked_up(view, list(tree.areas.values()))
    assert {2, 3} & {x[1] for x in found if x[0] >= A.KNOWN}, found  # they do look like it
    assert next(x for x in found if x[1] == 1)[4] < A.COVERED
    hit = tree._surely(view, found)
    assert hit and hit[0].id == 1 and np.hypot(*hit[1]) <= 4


def test_two_maps_of_one_floor_become_one_that_has_the_ways_as_ground(tree, looks):
    """The one has what is orange as ground, the other, begun just now, still as walls."""
    new = walked(looks).area
    new.id, new.marks = 4, {"花": (0, 0)}
    tree.areas[4], tree.area = new, new
    tree._orange = A.plain(A.as_drawn(looks[-1]), True)  # as `look` does
    assert not new.orange and (new.codes == A.WALL).sum() > 1000
    assert tree.join(new, new.trail[-1], A.read(looks[-1]))
    area = tree.area
    assert sorted(tree.areas) == [1, 2, 3] and area.id == 1 and area.orange and area.marks == {"花": (0, 0)}
    on = [p for p in area.trail if np.hypot(p[0], p[1]) > 25]
    assert len(on) >= 4 and all(area.floor(p, 2) for p in on)
