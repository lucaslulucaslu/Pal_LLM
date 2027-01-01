"""The slabs west of 蜀山: a way 1 px wide, with nothing but teal around it, and what an earlier program had made of the map there.
The samples are the map as it was before 20261231-041653, with its place (-270, -40) in the corner, and the small map from t=425 to 577, some 5 px apart:
out to the locked door, two talks there, and back to the hole."""

import math

import numpy as np
import pytest
from fake_pal3 import Pal3, place
from test_pal3_kit import kit

from games.pal3 import atlas as A
from games.pal3.mend import mend
from pal_llm.pictures import widened

CORNER, DOOR = (-270, -40), (-258, 95)
BACK = -101, 102  # the last look: at the hole that he had come out of, which the player had marked at (-102, 102)


def _looks(sample, name="slabs_looks") -> list[np.ndarray]:
    """The pictures of the game, but for all that is not the small map. Black ones: a talk."""
    sheet, out = sample(name), []
    for y in range(0, sheet.shape[0], 216):
        for x in range(0, sheet.shape[1], 224):
            f = np.full((600, 800, 3), 90, np.uint8)
            f[384:600, :224] = sheet[y : y + 216, x : x + 224]
            out.append(f)
    while not A.is_open(out[-1]):  # there are fewer than fit on the sheet
        out.pop()
    return out


def _atlas(sample) -> A.Atlas:
    a, codes = A.Atlas(), sample("slabs_map")
    codes = (codes[..., 0] if codes.ndim == 3 else codes) // 80
    a.area = a.areas[160] = A.Area(160, codes=np.pad(codes, 256), origin=(256 - CORNER[0], 256 - CORNER[1]), trail=[(-130, 75), (-151, 91), (-157, 102)], walked=A.YOUNG, olive=True)
    a.pos = -157, 102
    return a


@pytest.mark.parametrize("drawn", [False, True])
def test_he_is_followed_along_the_slabs_and_back(sample, drawn):
    """He went west, and was taken to go north. After the first talk another map was begun, and all he saw on the way back was drawn 160 px off.
    `drawn`: an earlier program has been there and has kept the slabs as teal. So it is on the player's map once that is mended."""
    a, at = _atlas(sample), []
    if drawn:
        a.area.codes[a.area.codes == A.UNSEEN] = A.SOLID
    looks = _looks(sample)
    for f in looks:
        a.look(f, 0.2)
        at.append(a.pos)
    west = min(at)
    assert a.sure and set(a.areas) == {160} and math.dist(a.pos, BACK) < 5, (a.area.label, a.pos)
    # the line is drawn a fifth as far to the south as the way is: taken as it is, he was at y = 103 and more all along the west of it
    assert math.dist(west, DOOR) < 12 and all(70 < y < 115 for _, y in at) and all(y < 100 for x, y in at if x < -212), at
    assert not a.area.dark  # the slabs behind him are read as teal at times: that is no light that has gone on
    # near the hole there is more than teal in view and the slabs are not read as ground: they were wiped out behind him
    assert a.area.way(west, BACK)[1] and a.area.way(BACK, west)[1]


@pytest.mark.parametrize("n", [12, 23])  # halfway, where the way bends, and at the door
def test_after_a_talk_he_is_still_there(sample, n):
    a, looks = _atlas(sample), _looks(sample)
    for f in looks[:n] + looks[n - 1 : n] * 10:  # he stood there for a while: some 20 looks before the first talk
        a.look(f, 0.2)
    was = a.pos
    for _ in range(12):
        a.look(np.zeros((600, 800, 3), np.uint8), 0.2)
    for _ in range(5):
        a.look(looks[n - 1], 0.2)
    assert a.sure and a.area.id == 160 and math.dist(a.pos, was) < 3, (a.area.label, a.pos, was)


def test_the_way_is_read_as_ground_only_where_all_the_rest_is_teal(sample):
    f = _looks(sample)[15]
    view = A.read(f)
    assert A.across_teal(view) and (view[:, 100:] == A.FLOOR).sum() > A.STRETCH
    town = kit(Pal3([place([(200, 200, 320, 300)])], (260, 250))).win.capture()
    assert not A.across_teal(A.read(town))


def test_the_way_goes_on_where_explore_was_told_that_it_does_not(sample):
    """t=424, 20261231-041653: 0.80 of the view was teal, and the line went on to the rim of it."""
    a, f = _atlas(sample), _looks(sample)[0]
    a.area.thin = True
    for _ in range(12):
        a.look(f, 0.2)
    ends = a.area.open_ends(a.pos)
    assert not A.across_teal(A._by_colour(f)) and any(x < -230 and 85 < y < 100 for x, y in ends), (a.pos, ends)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_the_way_is_there_as_soon_as_he_stands_on_the_slabs(sample, n):
    """20261231-041653, t=380.0, 384.8 and 566.4: the line broke off some px beside him, where it is 3 px thick or a bit too yellow, and was read as teal."""
    f = _looks(sample, "slabs_first_step")[n]
    x = np.flatnonzero(A._broad(A.as_drawn(f) == A.FLOOR)[60:140, : A.HERO[1] - 10].any(0))  # scraps of the line itself are thinner than the way
    assert len(x) > 60 and x[-1] > A.HERO[1] - 14, x


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_at_the_hole_the_way_is_there_before_he_steps_on_it(sample, n):
    """20261231-041653, t=377.8, 378.3, 378.7 and 575.8: with a wall right beside him 0.59 to 0.81 around him was teal, and the line was read as teal as well."""
    a, f = A.Atlas(), _looks(sample, "slabs_at_hole")[n]
    for _ in range(A.THINLY + A.SURE):
        a.look(f, 0.15)
    assert (A.as_drawn(f)[:, 2:8] == A.FLOOR).any() and any(x < -80 and -10 < y < 20 for x, y in a.area.open_ends(a.pos)), a.area.open_ends(a.pos)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_beside_other_walls_there_is_no_such_line(sample, n):
    """20261231-032756, t=784.0, 330.0, 894.6 and 273.0, elsewhere on 蜀山: up to 148 px of the rims of walls have the colour of the line."""
    f = _looks(sample, "slabs_none")[n]
    drawn = A._by_colour(f)
    assert A._thin_walls(f, drawn) is not None and not A._thin_line(f, drawn, True).any()


def test_from_the_first_slab_the_way_goes_on(sample):
    a, f = _atlas(sample), _looks(sample, "slabs_first_step")[0]
    a.pos, a.area.trail = (-114, 99), [(-102, 102), (-105, 101), (-108, 101), (-111, 100), (-114, 99)]
    for _ in range(8):  # some of them until it is known that walls are thin there, see THINLY
        a.look(f, 0.15)
    ends = a.area.open_ends(a.pos)
    assert math.dist(a.pos, (-115, 98)) < 5 and any(x < -190 and 90 < y < 110 for x, y in ends), (a.pos, ends)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_the_rim_of_a_broad_way_is_no_such_line(sample, n):
    """20261230-211257, t=2206.2, 20261230-202418, t=2846, and 20261230-224623, t=71 and 212, where all else is teal: 65 to 530 px of the rims of olive ways were read as slabs."""
    f = _looks(sample, "ledge_rims")[n]
    drawn = A._by_colour(f)
    assert A._thin_walls(f, drawn) is None and not A._thin_line(f, drawn, False).any() and (A.as_drawn(f) == drawn).all()


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_the_line_goes_on_to_the_rim_of_the_view(sample, n):
    """20261231-041653, t=392.5, 396.9, 398.1 and 431.0: it broke off where it is a bit too green."""
    f = _looks(sample, "slabs_too_green")[n]
    assert np.flatnonzero(A._thin_line(f, A._by_colour(f), True).any(0))[0] <= 4


def test_on_the_slabs_there_is_always_an_end_in_the_west(sample):
    """t=395 to 430: whenever a piece of the line was not read, what had just come into view beyond it was teal on the map, and there was no end for up to 1.5 s."""
    a, none = _atlas(sample), []
    a.pos, a.area.trail, a.area.thin = (-124, 83), [(-124, 83)], True
    for i, f in enumerate(_looks(sample, "slabs_out")):
        a.look(f, 0.15)
        if i >= A.LINE_SURE and not any(x < a.pos[0] - 70 and 80 < y < 105 for x, y in a.area.open_ends(a.pos)):
            none.append((i, a.pos))
    assert not none and a.pos[0] < -160, (none, a.pos)


def test_back_beside_the_slabs_those_ahead_are_still_there(sample):
    """20261231-041653: he has seen the slabs to the rim of the view, but not walked on them, and goes back to the hole. There the line is read as teal, and they were wiped out."""
    a, looks = _atlas(sample), _looks(sample, "slabs_out")  # t=395 to 430; the way back is the same the other way round
    x, a.pos = a.area, (-124, 83)
    x.thin, x.trail = True, [a.pos]
    for f in looks + looks[-1:] * 10:
        a.look(f, 0.15)
    ahead = lambda: x.codes[78 + x.origin[1] : 127 + x.origin[1], -250 + x.origin[0] : -168 + x.origin[0]] == A.FLOOR  # noqa: E731
    was, ends = ahead(), x.open_ends(a.pos)
    assert a.pos[0] < -160 and was.sum() > 300 and any(p[0] < -235 for p in ends), (a.pos, was.sum(), ends)
    for f in looks[::-1] + looks[:1] * 12:
        a.look(f, 0.15)
    assert math.dist(a.pos, (-124, 83)) < 3 and (was & widened(ahead(), 1)).sum() > 0.9 * was.sum(), (a.pos, was.sum(), (was & widened(ahead(), 1)).sum())
    assert x.way(a.pos, (-240, 91))[1] and any(p[0] < -235 for p in x.open_ends(a.pos)), x.open_ends(a.pos)


def test_what_he_sees_of_the_slabs_while_he_is_on_them_still_puts_them_right(sample):
    """Ground that an earlier look has put beside them goes, where the line is read; and where it is not, all else does as before."""
    x, view = A.Area(1, trail=[(0, 0)], thin=True), np.full(A.SIZE, A.SOLID, np.uint8)
    view[82:85] = A.FLOOR
    x.view((0, 0))[:] = view
    x.view((0, 0))[[60, 61, 62]] = A.FLOOR
    x.view((0, 0))[20:40] = A.FLOOR
    x.told = np.repeat((np.arange(A.SIZE[1]) >= 86)[None], A.SIZE[0], 0)
    for _ in range(A.SURE + 1):
        x.paint(view, (0, 0))
    now = x.view((0, 0))
    assert (now[61, 20:80] == A.FLOOR).all() and (now[61, 95:160] == A.SOLID).all() and (now[24:36, 20:160] == A.SOLID).all()


BENDS = [(306, 320), (285, 320), (268, 345), (245, 350), (228, 330), (180, 326), (130, 330)]
START = 255, 349


def _slabs() -> Pal3:
    """A house, and a way of slabs that winds away from it to the west."""
    codes, slabs = place([(300, 290, 380, 350), (340, 350, 360, 460)]), np.zeros((700, 700), bool)
    for (x, y), (x2, y2) in zip(BENDS, BENDS[1:]):
        for i in range(101):
            slabs[round(y + (y2 - y) * i / 100), round(x + (x2 - x) * i / 100)] = True
    slabs = widened(slabs, 2)
    slabs[:, 300:] = False
    codes[slabs] = codes[318:323, 292:302] = A.FLOOR
    w = Pal3([codes], START)
    w.slabs = {0: slabs}
    return w


def test_a_thin_line_is_read_as_the_way_it_stands_for():
    w = _slabs()
    way = A.read(w.capture()) == A.FLOOR
    r, c = np.nonzero(way[:, :104])  # beyond it there is the house
    x, y = c - A.HERO[1] + START[0], r - A.HERO[0] + START[1]
    assert len(x) > 200 and widened(w.slabs[0], 3)[y, x].mean() > 0.9
    assert abs(y - START[1]).max() > 20  # it was drawn 5 px off at most


def test_he_walks_to_the_end_of_the_slabs_and_back():
    w = _slabs()
    k = kit(w)
    k.atlas.area.thin = k.atlas.area.olive = True
    for _ in range(12):
        w.sleep(0.1)
        w.capture()
    off = lambda: math.dist(k.atlas.pos, (w.at[0] - START[0], w.at[1] - START[1]))  # noqa: E731
    said = k._explore({})
    assert "没有走" not in said.text and w.at[0] < 200 and off() < 6, (said.text, w.at, k.atlas.pos)
    ok, text = k._go((135 - START[0], 330 - START[1]))
    assert ok and w.at[0] < 155 and off() < 20, (text, w.at, k.atlas.pos)
    ok, text = k._go((330 - START[0], 320 - START[1]))
    assert ok and off() < 3 and set(k.atlas.areas) == {1}, (text, w.at, k.atlas.pos)


def _alone(known: int) -> A.Atlas:
    """He walked along the slabs, and one look at their end became a map of its own, with the line on it as it is drawn. The exit to it is 34 px off."""
    a, w, area = A.Atlas(), _slabs(), A.Area(1, walked=A.YOUNG)
    for (x, y), (x2, y2) in zip(BENDS, BENDS[1:-1]):
        n = round(math.dist((x, y), (x2, y2)) / 3)
        area.trail += [(round(x + (x2 - x) * i / n) - START[0], round(y + (y2 - y) * i / n) - START[1]) for i in range(n)]
    for t in area.trail:  # make room
        area.view(t)
    at = 170, 327
    w.at = [float(v) for v in at]
    f = w.capture()
    new = A.Area(2, trail=[(0, 0)], walked=0, marks={"门": (0, 0)})
    new.view((0, 0))[:] = np.where(A._clear, np.where(A._coloured(f, A.LINE), A.FLOOR, A.SOLID), A.UNSEEN)
    there = at[0] - START[0], at[1] - START[1]
    wrong = there[0] + 30, there[1] + 16
    area.exits, new.exits = {wrong: (2, (0, 0))}, {(0, 0): (1, wrong)}
    a.areas, a.area, a.pos = {1: area, 2: new}, area, area.trail[0]
    mend(a, known)
    return a


def test_a_look_that_became_a_map_is_put_back():
    a = _alone(12)
    assert set(a.areas) == {1} and not a.areas[1].exits and math.dist(a.areas[1].marks["门"], (170 - START[0], 327 - START[1])) < 8, (a.areas.keys(), a.areas[1].marks)
    assert set(_alone(13).areas) == {1, 2}


ROOMS = [(300, 300, 420, 380), (330, 380, 350, 470), (300, 470, 460, 520), (400, 330, 520, 350), (500, 300, 560, 420), (440, 440, 470, 475)]


def _folded(by=(-34, -164)) -> tuple[A.Atlas, np.ndarray]:
    """He walked through the rooms, was lost on teal to the west, and saw them all again, drawn `by` px off over what was there. (the maps, as it should be)"""
    codes = place(ROOMS, (900, 900), rocks=60)
    steps = [(x, 340) for x in range(310, 500, 4)] + [(530, y) for y in range(310, 410, 4)] + [(340, y) for y in range(390, 500, 4)] + [(x, 495) for x in range(344, 450, 4)]
    first, lost = steps + [(x, 340) for x in range(306, 200, -4)], [(x, 340 - (200 - x)) for x in range(198, 60, -4)]
    area = A.Area(1, origin=(0, 0), codes=np.zeros((900, 900), np.uint8), walked=A.YOUNG)

    def draw(at, off=(0, 0)) -> None:
        r, c = at[1] - A.HERO[0], at[0] - A.HERO[1]
        view = codes[r : r + A.SIZE[0], c : c + A.SIZE[1]]
        r, c = r + off[1], c + off[0]
        area.codes[r : r + A.SIZE[0], c : c + A.SIZE[1]] = view

    for t in first:
        draw(t)
    true = area.codes.copy()
    for t in lost:
        r, c = t[1] - A.HERO[0], t[0] - A.HERO[1]
        part = area.codes[max(0, r) : r + A.SIZE[0], max(0, c) : c + A.SIZE[1]]
        part[part == A.UNSEEN] = A.SOLID
    again = [t for t in steps if t[1] < 480]
    for t in again:
        draw(t, by)
    off = lambda p: (p[0] + by[0], p[1] + by[1])  # noqa: E731
    area.trail = first + lost + [off(t) for t in again]
    area.marks = {"旧": (530, 398), "新": off((340, 450))}
    area.doors = [(310, 340), off((310, 340)), lost[-1]]
    a = A.Atlas()
    a.areas = {1: area, 2: A.Area(2, trail=[(0, 0)], marks={"门": (0, 0)}, exits={(0, 0): (1, lost[-1])})}
    area.exits = {lost[-1]: (2, (0, 0))}
    a.area, a.pos = area, off(again[-1])
    return a, true


def test_what_was_drawn_beside_its_place_is_put_there():
    a, true = _folded()
    mend(a, 11)
    x = a.areas[1]
    last = max((t for t in x.trail), key=lambda t: t[1])
    assert last[1] < 500 and x.trail.count((310, 340)) >= 2, x.trail[-5:]
    assert math.dist(x.marks["新"], (340, 450)) < 3 and x.marks["旧"] == (530, 398) and math.dist(a.pos, (340, 478)) < 3, (x.marks, a.pos)
    assert len(x.doors) == 1 and not x.exits and not a.areas[2].exits, (x.doors, x.exits)
    r, c = x.origin[1], x.origin[0]
    now = x.codes[r + 200 : r + 560, c + 200 : c + 620]
    both = (now != A.UNSEEN) & (true[200:560, 200:620] != A.UNSEEN)
    # Some of it was drawn over and not seen again: that is not known any more
    assert both.mean() > 0.7 and (now == true[200:560, 200:620])[both].mean() > 0.98, (both.mean(), (now == true[200:560, 200:620])[both].mean())


@pytest.mark.parametrize("known, by", [(12, (-34, -164)), (11, (0, 0))])
def test_a_map_that_is_right_stays_as_it_is(known, by):
    a, _ = _folded(by)
    x = a.areas[1]
    was, trail, marks = x.codes.copy(), list(x.trail), dict(x.marks)
    mend(a, known)
    assert x.trail == trail and x.marks == marks and int((x.codes > 0).sum()) == int((was > 0).sum())


def test_pushed_off_with_the_small_map_there_he_is_told_so(sample):
    """20261231-001946, t=1385: the small map was there all the time and only showed another place."""
    w = Pal3([place(ROOMS, (900, 900)), place([(200, 200, 260, 330), (240, 300, 420, 320)])], (340, 340))
    k, walk = kit(w), w._walk
    assert A.is_open(sample("pushed_off_seen")) and "小地图还开着" in k._why_lost(sample("pushed_off_seen"))

    def pushed(dt: float) -> None:
        walk(dt)
        if w.i == 0 and w.at[0] > 370:
            w.i, w.at = 1, [400.0, 310.0]

    w._walk = pushed
    ok, said = k._on_foot((60, 0))
    assert not ok and "小地图还开着" in said and "认不出在哪里" in said and "不见了" not in said, said


@pytest.mark.parametrize("what, said", [("shut", "小地图不见了"), ("talk", "出现了对话")])
def test_without_it_he_is_told_that(what, said):
    w = Pal3([place(ROOMS, (900, 900))], (340, 340))
    k = kit(w)
    w.shut, w.talk = what == "shut", w.t + 9 * (what == "talk")
    assert said in k._why_lost(w.capture())
