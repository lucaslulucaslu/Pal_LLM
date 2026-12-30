"""Ways that were there but not seen, or not kept to: passages in a cave, a nook behind a house, the mouth of a pier; and how far he has gone."""

import math
import re

import numpy as np
import pytest
from fake_pal3 import WAYS, Pal3, place
from test_pal3_kit import HALLS, kit

from games.pal3 import atlas as A


def test_where_the_view_ends_in_a_cave_there_is_no_wall(sample):
    """璧山东部山洞, 20261229-132229, t=2410.8: the passage goes on to the west, where the last block of 5 px did not fit into the view."""
    a = A.Atlas()
    a.look(sample("cave_blank_rim"))
    assert any(p[0] < -70 and -50 < p[1] < -30 for p in a.area.open_ends(a.pos)), a.area.open_ends(a.pos)


def test_he_explores_a_cave_that_is_drawn_in_blocks(monkeypatch):
    """The walls that were drawn there stayed on the map behind him, right across the passage, and explore said that nothing was left."""
    import fake_pal3

    monkeypatch.setattr(fake_pal3, "INK", {A.FLOOR: (177, 105, 38), A.WALL: (10, 116, 121), A.SOLID: (10, 116, 121)})
    w = Pal3([place(HALLS)], (170, 285))
    real = w.capture

    def capture() -> np.ndarray:
        f = real().copy()
        part = f[A.TOP : A.TOP + A.SIZE[0], A.LEFT : A.LEFT + A.SIZE[1]]
        for i, size in enumerate(A.SIZE):
            first = round(w.at[1 - i]) - A.HERO[i]  # the row or column of the place at the side of the view
            n = np.arange(size) + first
            cut = (n // 5 * 5 < first + 2) | (n // 5 * 5 + 5 > first + size - 2)
            part[cut if i == 0 else (slice(None), cut)] = (30, 50, 100)
        return f

    w.capture = capture
    k = kit(w)
    for goal in ((0, -20), (0, -40), (0, -60), (0, -80), (0, -115), (30, -115), (60, -115), (90, -115)):
        assert k._go(goal)[0], goal
        area = k.atlas.area
        r, c = area.origin[1] - 115, area.origin[0]
        ends = area.open_ends(k.atlas.pos)
        assert ends, goal
    assert any(p[0] > k.atlas.pos[0] + 60 for p in ends) and not (area.codes[r - 10 : r + 10, c : c + 160] == A.WALL).any(), ends


def test_he_sets_out_from_ground_that_hangs_together(sample):
    """渝州西南, behind the house, 20261229-123701, t=2079.4: the cells around him lay side by side, but with walls in between."""
    area = A.Area(1, trail=[(0, 0)])
    area.view((0, 0))[:] = sample("behind_house_map")[..., 0] // 80
    line, whole = area.way((0, 0), (-22, 5))
    assert whole and len(line) > 5 and area.reachable((0, 0)).sum() > 1000 and area.open_ends((0, 0))


def test_off_the_way_he_looks_for_it_anew_and_shuts_nothing():
    """渝州北部, 20261229-123701, t=1926: he slid along the outer side of the rail and pushed against it. Then the mouth of the pier was taken
    for blocked, and there was no way onto it any more."""
    w = Pal3([place([(200, 200, 320, 240), (241, 236, 246, 330), (253, 236, 263, 262)])], (300, 220))
    k = kit(w)
    walk, slid = w._walk, []

    def slide(dt: float) -> None:
        walk(dt)
        if not slid and w.at[1] > 240:
            slid.append(tuple(w.at))
            w.at = [257.0, 250.0]

    w._walk = slide
    ok, said = k._go((-57, 100))
    assert slid and ok and "挡" not in said and math.dist(w.at, (243, 320)) < 8 and not k.atlas.area.blocked, (said, w.at)


@pytest.mark.parametrize("ends, tried, there", [((35, 66, 87, 119, 141, 165), 3, False), ((319,) * 8, 3, False), ((134, 15, 9, 35, 0), 5, True), ((283, 167, 32, 0), 4, True), ((104, 66, 0), 3, True)])
def test_other_ways_are_tried_only_as_long_as_they_lead_nearer(ends, tried, there):
    """How far from the goal each way ended in the recordings, 0: he got there. In 璧山东部山洞, 20261229-132229, t=2680, a low wall that is not
    on the map runs along the passage: he tried to cross it 5 px farther back each time, for 70 s."""
    k = kit(Pal3([place(HALLS)], (170, 285)))
    k._path, area, done = [], k.atlas.area, []
    area.way = lambda a, b, *r, **o: ([b], True)

    def on_foot(goal, start=None):
        left = ends[len(done)]
        done.append(left)
        k.atlas.pos = goal[0] - left, goal[1]
        area.blocked[len(done), 0] = 0.0
        return left == 0, f"现在离目标 {left} 格。"

    k._on_foot, k.win.capture = on_foot, lambda: None
    ok, said = k._go((500, 0))
    assert ok == there and len(done) == tried and (there or f"最近的一次离目标 {min(ends)} 格" in said), (said, done)


def test_going_to_and_fro_is_not_getting_on():
    """20261229-132229, t=2717, and 20261229-140950, t=1808: he was pushed back by 5 px time after time, for 33 and 12 s."""
    w = Pal3([place(HALLS, rocks=60)], (170, 285))
    k = kit(w)
    walk = w._walk

    def push(dt: float) -> None:
        walk(dt)
        if w.at[1] < 250:
            w.at[1] += 5

    w._walk = push
    ok, said = k._on_foot((0, -75))
    assert not ok and "来回挪" in said and w.t < 25, (said, w.t)


class Rough(Pal3):
    """He does not slide along walls and stones. An edge that he is pushed against pushes him back, and the small map goes in leaps of 5 px:
    so it was in the cave of 璧山."""

    edge, against = False, 0.0

    def _walk(self, dt: float) -> None:
        x, y = (sum(f(math.radians(WAYS[k])) for k in self.down) for f in (math.sin, math.cos))
        if math.hypot(x, y) < 0.1:
            return
        a = math.atan2(x, y) + math.radians(self.north)
        to = [self.at[0] + 40 * dt * math.sin(a), self.at[1] - 40 * dt * math.cos(a)]
        c, r = (int(round(v)) for v in to)
        beside = all(math.dist(to, p) >= 6 or math.dist(to, p) > math.dist(self.at, p) for p in self.people)
        if beside and (self.places[0][r - 2 : r + 3, c - 2 : c + 3] == A.FLOOR).all():
            self.at, self.against = to, 0.0
        elif self.edge:
            self.against += dt
            if self.against > 0.5:
                self.at[1], self.against = self.at[1] + 5, 0.0

    def capture(self) -> np.ndarray:
        at, self.at = self.at, [round(v / 5) * 5 for v in self.at]
        f = super().capture()
        self.at = at
        return f


def _in_the_cave(sample, start, goal, north, **more) -> tuple:
    codes = sample("cave_edge_map")[..., 0] // 80
    w = Rough([np.where(codes == A.UNSEEN, A.SOLID, codes)], (start[0] + 250, start[1] + 200), north=north)
    for name, value in more.items():
        setattr(w, name, value)
    k = kit(w)
    begin = w.t
    ok, said = k._go((goal[0] - start[0], goal[1] - start[1]))
    return ok, said, w.t - begin


@pytest.mark.parametrize("stone", [(-85, 1), (-87, 2), (-80, -1)])
def test_a_stone_that_is_not_on_the_map_is_passed(sample, stone):
    """20261229-140950, t=63.6: he pushed against it to the south-west, and later against the edge to the north-east for 24 s, while the way
    was free 45 degrees beside that. The keys know eight ways only."""
    ok, said, _ = _in_the_cave(sample, (-46, -4), (-130, 6), 188, people=[(stone[0] + 250, stone[1] + 200)])
    assert ok, said


def test_he_does_not_push_against_an_edge_that_is_on_the_map(sample):
    """20261229-140950, t=1774: with the key for north-west an edge pushed him back by 5 px time after time, with the one for north he came up
    again. For 32 and 40 s he did not get to where he had jumped before."""
    ok, said, took = _in_the_cave(sample, (38, -50), (34, -70), 276, edge=True)
    assert ok and took < 2, (said, took)


@pytest.mark.parametrize("lands, wanted", [((10, 0), (0, 5)), ((-60, 0), (0, -60))])
def test_of_two_exits_to_the_same_place_he_takes_the_one_on_the_shorter_way(lands, wanted):
    """20261229-140950, t=2092.9: he stood 20 px from the south exit of the cave, and went for the north one, 480 px off, as it had been noted down
    first. That one leads to an island: from there he cannot walk on."""
    k = kit(Pal3([place(HALLS)], (170, 285)))
    k._path, one = [], k.atlas.area
    two = k.atlas.areas[2] = A.Area(2, trail=[(0, 0)], marks={"存档点": (5, 5)})
    two.view((0, 0))[:] = A.FLOOR
    two.view((0, 0))[:, 40:46] = A.SOLID
    one.exits = {(0, -60): (2, (0, 0)), (0, 5): (2, lands)}
    taken = []
    k._leave = lambda p: (taken.append(p), (False, "停。"))[1]
    k._travel({"place": "存档点"})
    assert taken == [wanted]


def test_how_far_he_has_gone_is_told_from_where_the_action_began():
    """20261229-123701, t=691.2: he had gone 76 px, and was told 4, as the last part of the way was that short."""
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    go, parts = k._go, []
    k._go = lambda goal: (parts.append(goal), go(goal))[1]
    walk = w._walk

    def meet(dt: float) -> None:
        walk(dt)
        if len(parts) > 1 and not w.talk:
            w.talk = w.t + 3

    w._walk = meet
    said = k._explore({}).text
    assert "出现了对话" in said and len(parts) > 1, (said, parts)
    assert abs(int(re.search(r"走了 (\d+) 格远", said)[1]) - math.dist(w.at, (170, 285))) < 4, (said, w.at)
    assert k._start is None
