"""Two levels, one a maze and the other nothing but ways over it, which cross the maze as brown bands on the small map. So it is in 神魔之井, 20261231-103413."""

import math

import numpy as np
from test_two_levels import with_scene

from games.pal3 import atlas as A
from games.pal3.mend import mend
from pal_llm.pictures import widened

# Where he had walked before that look, counted from where he stood: into the room from the east, to and fro in it, and over the band that he is on.
STEPS = [(-29, -18), (-27, -18), (-25, -19), (-23, -19), (-22, -16), (-22, -14), (-20, -19), (-20, -16), (-18, -18), (-16, -19), (-16, -14), (-14, -19), (-14, -16)]
STEPS += [(-13, -14), (-13, -18), (25, 7), (39, 1), (39, 3), (39, 5), (41, 7), (43, 5), (43, 7), (44, 5)]


def in_the_maze(sample, steps, folder=None):
    a = A.Atlas(folder)
    frame = with_scene(sample("bands_1"))
    a.look(frame, 0.1)
    a.area.trail += steps
    for _ in range(A.SURE + A.BARES + 1):
        assert a.look(frame, 0.1)
    return a, frame


def test_below_the_bands_they_are_no_walls(sample, tmp_path):
    """They were taken for the ways he was on, and got walls on both sides: he was led to and fro in a room that these had cut in two."""
    a, frame = in_the_maze(sample, STEPS, tmp_path)
    upper = a.areas[a.area.over]
    assert a.area.banded and not a.area.olive and upper.banded and upper.under is a.area
    band = A._broad(A._coloured(frame, A.BROWN))
    drawn, above = a.area.view((0, 0)), upper.view((0, 0))
    beside = A.widened(band, 5) & (A.as_drawn(frame) == A.FLOOR) & (A.outline(frame) == A.FLOOR) & A._clear
    assert band.sum() > 400 and beside.sum() > 300
    assert (drawn[beside] == A.FLOOR).mean() > 0.97
    assert (drawn[band] != A.WALL).mean() > 0.97
    assert (drawn == A.WALL).sum() > 2000 and (drawn == A.SOLID).sum() > 2000  # the walls of the maze are still there
    assert (above[band] == A.FLOOR).mean() > 0.85  # and the bands are the ways of the other map
    assert (above[A.outline(frame) == A.FLOOR] == A.FLOOR).mean() < 0.1
    a.save()
    b = A.Atlas(tmp_path)
    assert b.area.banded and b.areas[b.area.over].banded and b.areas[b.area.over].under is b.area


def test_a_lift_takes_him_up_to_them(sample):
    """In the middle of a hall there is only rock on the lower map: he steps into the shaft in front of it, and is on the platform around it a moment later."""
    a = A.Atlas()
    a.look(with_scene(sample("bands_low")), 0.1)
    a._uncover(a.area, True)
    low = a.area
    a._known_by = a._outline, low.id, a.pos
    for _ in range(A.SURE + 1):
        assert a.look(with_scene(sample("bands_low")), 0.1)
        assert a.area is low
    for _ in range(A.SURE + 1):
        a.look(with_scene(sample("bands_lift")), 0.1)
    assert a.sure and a.area.id == low.over
    assert any(to[0] == a.area.id for to in low.exits.values()) and any(to[0] == low.id for to in a.area.exits.values())


def test_the_lift_down_is_the_one_that_took_him_up(sample):
    """Coming down he walks on below the platform first. Only beside it he is seen to be on the lower level, and no exit is kept there."""
    a = A.Atlas()
    a.look(with_scene(sample("bands_low")), 0.1)
    a._uncover(a.area, True)
    low = a.area
    a._known_by = a._outline, low.id, a.pos
    for name in ("bands_low", "bands_lift"):
        for _ in range(A.SURE + 1):
            a.look(with_scene(sample(name)), 0.1)
    up = a.area
    assert up.id == low.over
    kept, back = dict(up.exits), dict(low.exits)
    assert len(kept) == len(back) == 1
    (lift,) = kept
    # Ground on both levels from the lift to the east, and farther on only below.
    for area, end in ((low, 60), (up, 40)):
        x, y = lift[0] + area.origin[0], lift[1] + area.origin[1]
        area.codes[y - 8 : y + 9, x - 8 : x + 90] = A.SOLID
        area.codes[y - 4 : y + 5, x - 4 : x + end] = A.FLOOR
    paint, A.Area.paint = A.Area.paint, lambda *_, **__: None  # nothing but his steps tells here
    try:
        for by in range(0, 56, 2):
            a.area, a.pos = a.area, (lift[0] + by, lift[1])
            a._by_bands(a.area, a.pos)
            a._steps = [*a._steps, a.pos] if a._steps else [a.pos]
            assert a.area is (up if by < 40 + A.OFF_IT else low) or 40 <= by < 56 and a.area in (up, low)
    finally:
        A.Area.paint = paint
    assert a.area is low and up.exits == kept and low.exits == back


def test_the_ways_above(sample):
    """The narrowest of them lies right over a wall, where each of its colours is only 1 or 2 px wide."""
    up = A.aloft(with_scene(sample("bands_up")))
    middle, side = A.HERO
    assert all((up[y, side : side + 6] == A.FLOOR).any() for y in (*range(35, middle - 10), *range(middle + 11, 160)))  # north and south of him
    assert (up[:, side + 20 : -15] != A.FLOOR).all()  # nothing east of it
    assert (up[25:70, 10:60] == A.FLOOR).any(1).sum() < 40  # and not all of the maze's walls


def test_a_way_over_nothing_stays_one(sample):
    """As long as he has only walked along the band, it may as well be a way over nothing, as on the crowns of 古藤林: what is blue beside it is no ground then."""
    a, _ = in_the_maze(sample, [(x, 0) for x in range(-40, 0, 2)])
    assert not a.area.banded
    a.area.olive = True
    a.look(with_scene(sample("bands_1")), 0.1)
    assert a.area.olive and not a.area.banded
    a.area.trail += STEPS
    a.look(with_scene(sample("bands_1")), 0.1)  # but he may turn out to walk beside it later on
    assert a.area.banded and not a.area.olive


def test_where_he_has_stood_on_olive_brown_is_such_a_way(sample):
    """In 霹雳堂总舵 he walks through yards as well, right beside the ways."""
    a = A.Atlas()
    a.look(with_scene(sample("bands_1")), 0.1)
    a.area.stood = True
    a.area.trail += STEPS
    for _ in range(A.BARES + 1):
        a.look(with_scene(sample("bands_1")), 0.1)
    assert not a.area.banded


def test_it_is_found_again_from_elsewhere(sample):
    """He comes back after a fight, or through an exit, while the program does not know yet that he is there."""
    a, frame = in_the_maze(sample, STEPS)
    maze = a.area
    other = A.Area(7, codes=np.zeros((512, 512), np.uint8))
    other.codes[200:300, 200:300] = A.FLOOR
    a.areas[7], a.area, a.pos, a.sure = other, other, (0, 0), False
    a._loads = True
    for _ in range(3):
        a.look(np.zeros((600, 800, 3), np.uint8), 0.1)
    for _ in range(A.STRANGE + 2):
        a.look(frame, 0.1)
    assert a.area is maze and max(map(abs, a.pos)) <= 2


# --- the back side of it, 20261231-121351 ----------------------------------------------------------------------------------
CORNER, ROOM = (-180, -210), 512  # the position in the corner of the sample with both maps, and px around it


def both_levels(sample) -> A.Atlas:
    """#170 and #171 around the stone dragon, as they were before he sat down on it."""
    a, codes = A.Atlas(), sample("maze_maps")
    codes = (codes[..., 0] if codes.ndim == 3 else codes) // 80
    low, up = (np.pad(m, ROOM) for m in np.split(codes, 2, 1))
    origin = ROOM - CORNER[0], ROOM - CORNER[1]
    low = A.Area(170, codes=low, origin=origin, trail=[(x, -50) for x in range(-150, -20, 2)], walked=A.YOUNG, lit=81, over=171, roofs=True, banded=True)
    up = A.Area(171, codes=up, origin=origin, trail=[(2, y) for y in range(-110, 14, 2)], walked=A.YOUNG, lit=81, olive=True, roofs=True, banded=True, under=low)
    a.areas, a.area, a.pos, a.sure = {170: low, 171: up}, up, (3, 11), True
    return a


def looks(sample) -> list[np.ndarray]:
    """The small map on the stone dragon, t=1177.6, and on the back side, t=1191.4, 1225.7 and 1252.3."""
    out = []
    for part in np.split(sample("maze_back"), 4, 1):
        f = np.full((600, 800, 3), 90, np.uint8)
        f[384:600, :224] = part
        out.append(f)
    return out


def test_on_the_back_side_he_is_on_neither_level(sample):
    """There are no brown ways on it, so of the upper level nothing but solid rock was read, and that lay well on the rock around #171: he was kept there for 200 s, and all he saw was drawn over the maze."""
    a, (front, *back) = both_levels(sample), looks(sample)
    for _ in range(3):
        assert a.look(front, 0.1) and a.area.id == 171 and math.dist(a.pos, (3, 11)) < 4
    was, a.pos = a.areas[170].codes.copy(), (10, 23)  # so it was taken to be when the small map came back
    for f in back:
        for _ in range(A.STRANGE + 1):
            a.look(f, 0.1)
        assert a.sure and a.area.id not in (170, 171), a.area.label
    assert (a.areas[170].codes == was).all()


def spoilt(sample) -> tuple[A.Atlas, np.ndarray, np.ndarray]:
    """The back side drawn over both levels, and another map of the maze that was begun after that. (the maps, the maze as it was, the ways of the back side)"""
    a = both_levels(sample)
    (low, up), by = a.areas.values(), (44, 199)
    true, ways = low.codes.copy(), np.zeros((1100, 1100), bool)
    for t, b, l, r in ((300, 308, 400, 800), (300, 700, 400, 408), (300, 700, 792, 800), (350, 430, 440, 480), (350, 370, 440, 560), (340, 430, 530, 560), (460, 475, 408, 600), (500, 620, 430, 450), (500, 520, 430, 520), (560, 620, 470, 530)):
        ways[t:b, l:r] = True
    at = lambda p: (p[0] + 404, p[1] + 600)  # noqa: E731  # position there → column and row of `ways`
    other = A.Area(174, codes=np.where(ways, A.FLOOR, np.where(widened(ways, 2), A.WALL, A.SOLID)).astype(np.uint8), origin=(404, 600), trail=[(0, y) for y in range(-290, 90, 2)], walked=A.YOUNG, lit=26, grows=True, orange=True, exits={(0, 80): (171, (4, 16))})
    other.codes[:, 700:] = other.codes[:, :330] = other.codes[:200] = other.codes[720:] = A.UNSEEN  # he has not been there yet
    lost = [(0, y) for y in range(-240, -292, -2)] + [(x, -296) for x in range(4, 390, 4)]
    for x, y in lost:
        c, r = at((x, y))
        seen = np.where(ways, A.WALL, A.SOLID)[r - A.HERO[0] : r - A.HERO[0] + A.SIZE[0], c - A.HERO[1] : c - A.HERO[1] + A.SIZE[1]]
        for area, view in ((low, seen), (up, np.full(A.SIZE, A.SOLID, np.uint8))):
            here = area.view((x + by[0], y + by[1]))
            here[A._clear] = view[A._clear]
    steps = [(x + by[0], y + by[1]) for x, y in lost]
    up.trail, low.trail = [*up.trail, (52, -24), (50, -30), (46, -36)], low.trail + steps
    up.exits, low.exits = {(4, 16): (174, (0, 80)), (46, -36): (170, steps[0])}, {(-60, -50): (168, (0, 0)), steps[0]: (171, (46, -36))}
    low.marks = {"桥": steps[-1], "圆阵": (-60, -50)}
    a.areas[174], a.area, a.pos = other, low, steps[-1]
    under = A.Area(176, codes=true.copy(), origin=(low.origin[0] + 40, low.origin[1] + 7), over=175)  # it began at (40, 7) of the first
    new = A.Area(175, codes=np.where(true == A.UNSEEN, A.UNSEEN, A.FLOOR).astype(np.uint8), origin=under.origin, trail=[(x - 40, -57) for x in range(-20, 40, 2)], walked=A.YOUNG, olive=True, under=under, marks={"桥口": (-42, -120)})
    under.trail, a.areas[175], a.areas[176] = [(-60, -57)], new, under
    return a, true, ways


def test_what_was_drawn_over_the_maze_is_taken_off_again(sample):
    a, true, ways = spoilt(sample)
    low, up, other = (a.areas[i] for i in (170, 171, 174))
    mend(a, 13)
    assert set(a.areas) == {170, 171, 174}
    r, c = low.origin[1] - ROOM - 210, low.origin[0] - ROOM - 180
    now = low.codes[r : r + true.shape[0], c : c + true.shape[1]]
    assert (now == true)[true != A.UNSEEN].mean() > 0.99  # from the map that was begun afterwards
    assert not any(t[0] > 40 for t in low.trail) and set(low.exits) == {(-60, -50)} and set(up.exits) == {(4, 16)} and (52, -24) not in up.trail
    # what he has seen of the back side for the first time is on the map of that now, and so is he
    assert a.area is other and math.dist(a.pos, (388, -296)) < 5 and set(other.marks) == {"桥"} and set(low.marks) == {"圆阵"}
    assert other.way((0, -200), (386, -296))[1]
    assert up.marks["桥口"] == (-2, -113)


def test_maps_of_the_maze_that_are_right_stay_as_they_are(sample):
    a = both_levels(sample)
    was, trails = [x.codes.copy() for x in a.areas.values()], [list(x.trail) for x in a.areas.values()]
    mend(a, 13)
    assert set(a.areas) == {170, 171} and trails == [x.trail for x in a.areas.values()]
    assert all((x.codes > 0).sum() == (w > 0).sum() for x, w in zip(a.areas.values(), was))
