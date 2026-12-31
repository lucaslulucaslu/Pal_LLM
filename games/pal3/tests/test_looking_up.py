"""Looking a view up on all maps takes little time. The player waited for that before every other step on a new map: 20261231-001946, 414 s in 46 min."""

import threading

import numpy as np
import pytest

from games.pal3 import atlas as A


@pytest.fixture
def work(monkeypatch):
    """How many px are transformed, one entry for each transform."""
    done = []
    for name in ("rfft2", "irfft2"):

        def count(x, size, real=getattr(np.fft, name)):
            done.append(size[0] * size[1])
            return real(x, size)

        monkeypatch.setattr(np.fft, name, count)
    return done


def _kept(view: np.ndarray, i: int = 1, at: tuple[int, int] = (300, 420), size: int = 1024) -> A.Area:
    """A map on which this view has been seen from (0, 0), somewhere on a large sheet: `at` is its row and column there."""
    codes = np.zeros((size, size), np.uint8)
    codes[at[0] : at[0] + A.SIZE[0], at[1] : at[1] + A.SIZE[1]] = view
    return A.Area(i, codes=codes, origin=(at[1] + A.HERO[1], at[0] + A.HERO[0]), trail=[(0, 0)])


@pytest.mark.parametrize("name", ["street", "town_south", "north", "west_end"])
def test_a_view_is_found_where_it_was_seen_with_little_work(sample, work, name):
    view = A.read(sample(name))
    p, same, second = _kept(view).find(view)
    assert p == (0, 0) and same > 0.99 and second < 0.6  # taken for dark as good, and the next best place by 0.78 in the street and 0.84 in the north
    assert sum(work) < 3e6  # 1.6 now, 5.9 before


@pytest.mark.parametrize("off", [(0, 0), (30, 0), (-36, 24), (-60, -50), (50, 44)])
def test_it_is_found_as_well_where_it_hangs_over_the_rim_of_the_map(sample, off):
    """The transform is no larger than the map: what comes in again from the other side must not tell."""
    area = _kept(A.read(sample("town_south")))
    view = area.view(off).copy()
    if (view > A.FLOOR).sum() < A.ENOUGH:
        pytest.skip("nothing to go by")
    assert area.find(view)[0] == off


def test_several_maps_are_looked_at_at_the_same_time(sample, monkeypatch):
    view, met = A.read(sample("street")), threading.Barrier(2, timeout=10)
    a, find = A.Atlas(), A.Area.find
    a.areas = {i: _kept(A.read(sample(name)), i) for i, name in ((1, "north"), (2, "street"))}

    def together(self, view):
        met.wait()  # for the other one
        return find(self, view)

    monkeypatch.setattr(A.Area, "find", together)
    found = a._looked_up(view, list(a.areas.values()))
    assert found[0][1:3] == (2, (0, 0))
    assert a._surely(view, found) == (a.areas[2], (0, 0))


@pytest.mark.parametrize("at", [(300, 420), (0, 0), (700, 30)])
def test_a_part_of_a_map_is_found_by_what_is_drawn_of_it(sample, work, at):
    """The sheets are far larger than that, and all of them was transformed."""
    view = A.read(sample("town_south"))
    old, new = _kept(view, 1), _kept(view, 2, at)
    new.codes[:, : at[1] + 40] = A.UNSEEN  # he has not seen all of it from there
    new.origin = new.origin[0] + 7, new.origin[1] - 5  # and began to count somewhere else
    marked = np.where(new.codes == A.FLOOR, A.UNSEEN, new.codes)
    area, part, by = A.Atlas._lies(new, marked, new.origin, [(old, old)], A.BEFORE, A.AGREED)
    assert (area, part, by) == (old, new, (7, -5))
    assert sum(work) < 3e6  # 1.3 now, 38 before


def test_nothing_drawn_is_part_of_no_map(sample):
    old, new = _kept(A.read(sample("street"))), A.Area(2)
    assert A.Atlas._lies(new, new.codes, new.origin, [(old, old)], A.BEFORE, A.AGREED) is None
