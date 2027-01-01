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


@pytest.mark.parametrize("ends, tried, there", [((35, 66, 87, 119, 141, 165), 3, False), ((319,) * 8, 2, False), ((134, 15, 9, 35, 0), 5, True), ((283, 167, 32, 0), 4, True), ((104, 66, 0), 3, True)])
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
    assert ok == there and len(done) == tried and (there or f"最近的一次离目标 {min(ends)} 格" in said or len({*ends}) == 1 and "停在同一处" in said), (said, done)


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


def _far_from_the_end(monkeypatch, longest: float, farthest: float) -> tuple:
    """A corridor that he has seen up to 320 px east of where he stands. It goes on for 80 more."""
    from games.pal3 import kit as K

    monkeypatch.setattr(K, "LONGEST", longest)
    monkeypatch.setattr(K, "FARTHEST", farthest)
    codes = place([(120, 280, 600, 310)], rocks=60)  # without them it looks the same all along, and he does not seem to get on
    w = Pal3([codes], (200, 295))
    k = kit(w)
    area = k.atlas.area
    area._room((420, 0), 100)
    x, y = area.origin
    area.codes[y - 60 : y + 60, x : x + 320] = codes[295 - 60 : 295 + 60, 200:520]
    end = max(area.open_ends(k.atlas.pos))
    assert end[0] > 300, end
    k._view({})
    (x0, y0), by = k._shown[1:]
    return k, w, {"x": (end[0] - x0 + 0.5) * by, "y": (end[1] - y0 + 0.5) * by}


def test_when_the_time_for_one_walk_is_up_he_explores_on(monkeypatch):
    """20261231-200753, t=83 to 124.7: 40 s were up halfway along a corridor, and explore said that it ends there. Sent again he went on for 235 px."""
    k, w, end = _far_from_the_end(monkeypatch, 4.0, 75.0)
    rep = k._explore(end)
    assert rep.ok and "走到头" in rep.text and w.at[0] > 500, (rep.text, w.at)  # 300 before; from the last rocks on the end is in view


def test_when_all_the_time_is_up_it_is_told_how_far_it_still_is(monkeypatch):
    k, w, end = _far_from_the_end(monkeypatch, 4.0, 6.0)
    rep = k._explore(end)
    left = int(re.search(r"还有 (\d+) 格", rep.text)[1])
    assert rep.ok and "走到头" not in rep.text and "先停一下" in rep.text and 7 < w.t < 12 and abs(left - (520 - w.at[0])) < 15, (rep.text, w.at, w.t)


@pytest.mark.parametrize("y, north", [(140, 45), (125, 0), (150, 0)])
def test_what_is_in_the_way_is_not_taken_for_the_end_of_it(sample, y, north):
    """蓬莱地下迷宫, 20261230-043433, t=1280 to 1353: two gears across a passage are not on the map. He went to and fro before them for 70 s, and
    explore said that it goes on. On this map it said that it ends there, or that it forks, or went off to somewhere else."""
    codes = sample("gears_map")[..., 0] // 80
    codes = np.pad(np.concatenate((codes[:-12], np.repeat(codes[-13:-12], 160, 0))), 100)  # it goes on to the south
    w = Pal3([np.where(codes == A.UNSEEN, A.SOLID, codes)], (195, y + 100), north=north)
    w.people = [(x, 278 + 5 * (x > 188)) for x in range(174, 206, 5)]
    k = kit(w)
    south = max(k.atlas.area.open_ends(k.atlas.pos), key=lambda p: p[1] - abs(p[0]))
    k._view({})
    (x0, y0), by = k._shown[1:]
    rep = k._explore({"x": (south[0] - x0 + 0.5) * by, "y": (south[1] - y0 + 0.5) * by})
    assert not rep.ok and "有东西挡着" in rep.text and "走到头" not in rep.text and "岔路" not in rep.text, rep.text
    assert math.dist(w.at, (190, 273)) < 25 and w.t < 45, (w.at, w.t)


def test_a_narrow_passage_goes_on_where_the_light_ends(sample):
    """草海虫洞, 20270101-000328, t=1533: only 2 px of the passage to the south-west could be read there, and explore said that it ends."""
    area = A.Area(1, trail=[(0, 0)], dark=True)
    area.view((0, 0))[:] = sample("slit_map")[..., 0] // 80
    assert any(math.dist(p, (-19, 12)) < 4 for p in area.open_ends((0, 0))), area.open_ends((0, 0))


def test_a_slit_goes_on_where_the_last_px_of_the_light_cannot_be_read(sample):
    """The same cave, t=1435.5: one px lay between the slit to the east and the dark. Where all is lit such a px is none."""
    area = A.Area(1, trail=[(0, 0)], dark=True)
    area.view((0, 0))[:] = sample("slit_at_rim_map")[..., 0] // 80
    assert any(math.dist(p, (15, -2)) < 4 for p in area.open_ends((0, 0))), area.open_ends((0, 0))
    area.dark = False
    assert all(math.dist(p, (15, -2)) > 4 for p in area.open_ends((0, 0)))


def test_where_two_walls_are_drawn_as_one_it_is_told(sample, monkeypatch):
    """… and t=1448.5, some steps farther: there the passage is so narrow that only its walls are to be seen. He went on by a click on the ground."""
    codes = sample("merged_walls_map")[..., 0] // 80
    spot = A.merged(codes)
    assert spot and math.dist(spot, (8, 9)) < 3 and A.merged(sample("slit_map")[..., 0] // 80) is None and A.merged(sample("slit_at_rim_map")[..., 0] // 80) is None
    w = Pal3([np.pad(np.where(codes == A.UNSEEN, A.SOLID, codes), 100, constant_values=A.SOLID)], (100 + A.HERO[1], 100 + A.HERO[0]), north=90)
    k, ends = kit(w), [[(0, 0)], []]
    monkeypatch.setattr(A.Area, "open_ends", lambda self, p: ends.pop(0) if len(ends) > 1 else ends[0])
    monkeypatch.setattr(A.Area, "barred_ends", lambda self, p: [])
    said = k._explore({}).text
    assert "走到头" in said and re.search(r"人的右上方 1[1-3] 格处", said), said


def test_where_two_walls_are_drawn_as_one_it_is_told_before_he_goes_far_back(sample, monkeypatch):
    """t=1451, at the same place: nothing was near him where it goes on, so he went 77 px back to two round stones. He is told once, and goes if he is asked to again."""
    codes = sample("merged_walls_map")[..., 0] // 80
    for pointed in (False, True):
        w = Pal3([np.pad(np.where(codes == A.UNSEEN, A.SOLID, codes), 100, constant_values=A.SOLID)], (100 + A.HERO[1], 100 + A.HERO[0]), north=90)
        k = kit(w)
        area = k.atlas.area
        far = max((area.centre((int(r), int(c))) for r, c in np.argwhere(area.reachable((0, 0)))), key=lambda p: math.hypot(*p))
        with monkeypatch.context() as m:
            m.setattr(A.Area, "open_ends", lambda self, p: [far])  # noqa: B023
            m.setattr(A.Area, "barred_ends", lambda self, p: [])
            k._view({})
            (x0, y0), by = k._shown[1:]
            went = []
            k._go = lambda goal: (went.append(goal), (False, "没走到：有东西挡着。"))[1]  # noqa: B023
            rep = k._explore({"x": (far[0] - x0 + 0.5) * by, "y": (far[1] - y0 + 0.5) * by} if pointed else {})
            if not pointed:
                assert not rep.ok and "近旁没有黄点" in rep.text and re.search(r"人的右上方 1[1-3] 格处", rep.text) and not went, rep.text
                rep = k._explore({})
            assert went == [far] and "近旁没有黄点" not in rep.text, (went, rep.text)


def test_to_and_fro_until_the_time_is_up_is_told_as_something_in_the_way(sample, monkeypatch):
    """草海虫洞, 20270101-000328, t=1335 to 1411: before two round stones he went to and fro over a bit more ground than all the other limits ask for. When the
    40 s were up explore sent him on for as long again, and said only that it takes long."""
    from games.pal3 import kit as K

    for name, value in {"AGAIN": 99, "CIRCLING": 99.0, "WIDELY": (20, 99.0)}.items():
        monkeypatch.setattr(K, name, value)
    codes = sample("gears_map")[..., 0] // 80
    codes = np.pad(np.concatenate((codes[:-12], np.repeat(codes[-13:-12], 160, 0))), 100)
    w = Pal3([np.where(codes == A.UNSEEN, A.SOLID, codes)], (195, 225))
    w.people = [(x, 278 + 5 * (x > 188)) for x in range(174, 206, 5)]
    k = kit(w)
    south = max(k.atlas.area.open_ends(k.atlas.pos), key=lambda p: p[1] - abs(p[0]))
    k._view({})
    (x0, y0), by = k._shown[1:]
    rep = k._explore({"x": (south[0] - x0 + 0.5) * by, "y": (south[1] - y0 + 0.5) * by})
    assert not rep.ok and "可能有东西挡着" in rep.text and "来回走" in rep.text and 40 < w.t < 60, (rep.text, w.t)  # another way is tried first, for 11 s


def _before_the_gears(sample, y: int) -> tuple:
    """He has just been held up by them on the way south. Also: where the player has to point on the map to send him on there."""
    codes = sample("gears_map")[..., 0] // 80
    codes = np.pad(np.concatenate((codes[:-12], np.repeat(codes[-13:-12], 160, 0))), 100)
    w = Pal3([np.where(codes == A.UNSEEN, A.SOLID, codes)], (195, y + 100))
    w.people = [(x, 278 + 5 * (x > 188)) for x in range(174, 206, 5)]
    k = kit(w)

    def on_map(p) -> dict:
        k._view({})
        (x0, y0), by = k._shown[1:]
        return {"x": (p[0] - x0 + 0.5) * by, "y": (p[1] - y0 + 0.5) * by}

    south = max(k.atlas.area.open_ends(k.atlas.pos), key=lambda p: p[1] - abs(p[0]))
    rep = k._explore(on_map(south))
    assert not rep.ok and "有东西挡着" in rep.text and k.atlas.area.blocked, rep.text
    return k, w, on_map


def test_what_lies_behind_something_in_the_way_is_still_told(sample, monkeypatch):
    """九龙坡, 20261229-204254, t=2054 and 2057: he was held up in the wood, and explore said that nothing was left, with two ends on the map."""
    k, w, on_map = _before_the_gears(sample, 125)
    area, at = k.atlas.area, k.atlas.pos
    barred = area.barred_ends(at)
    assert len(barred) == 1 and barred[0][1] > at[1] + 30 and not set(barred) & set(area.all_ends(at)), barred
    assert "挡住过的方向 (" in k._view({}).text
    real, rest, begin = A.Area.open_ends, area.all_ends(at), w.t  # as if he had seen all the rest
    monkeypatch.setattr(A.Area, "open_ends", lambda self, p: [e for e in real(self, p) if all(math.dist(e, q) > A.SAME_END for q in rest)])
    rep = k._explore({})
    assert not rep.ok and "还剩 1 个没看完的" in rep.text and "挡住过" in rep.text and w.t - begin < 1, rep.text


@pytest.mark.parametrize("tool", ["_explore", "_walk_on_map"])
def test_once_it_is_out_of_the_way_he_goes_there_if_he_is_sent(sample, tool):
    """The player of 蓬莱地下迷宫 opened the gears. For 20 minutes they would have been taken for shut all the same."""
    k, w, on_map = _before_the_gears(sample, 125)
    goal, w.people = on_map(k.atlas.area.barred_ends(k.atlas.pos)[0]), []
    rep = getattr(k, tool)(goal)
    assert rep.ok and w.at[1] > 300 and not k.atlas.area.blocked, (rep.text, w.at)


def test_what_is_still_in_the_way_is_said_to_be(sample):
    k, w, on_map = _before_the_gears(sample, 125)
    begin = w.t
    rep = k._walk_on_map(on_map(k.atlas.area.barred_ends(k.atlas.pos)[0]))
    assert not rep.ok and "有东西挡着" in rep.text and k.atlas.area.blocked and w.t - begin < 45, (rep.text, w.t - begin)


class Pier(Pal3):
    """渝州北部 as the game draws it, and where he could really walk on its pier: on five walks he was 2 to 3 px west of what is drawn. He does not
    slide, and stops as soon as something is in the next few px."""

    walk, ahead = None, 3

    def _walk(self, dt: float) -> None:
        x, y = (sum(f(math.radians(WAYS[k])) for k in self.down) for f in (math.sin, math.cos))
        if math.hypot(x, y) < 0.1:
            return
        a = math.atan2(x, y) + math.radians(self.north)
        by = math.sin(a), -math.cos(a)
        if all(self.walk[round(self.at[1] + by[1] * n), round(self.at[0] + by[0] * n)] for n in range(1, self.ahead + 1)):
            self.at = [self.at[i] + 25 * dt * by[i] for i in (0, 1)]


@pytest.mark.parametrize("start, goal, north, ahead", [((-100, 144), (-60, 105), 321, 3), ((-60, 105), (-103, 147), 88, 3), ((-60, 105), (-103, 147), 88, 4), ((-60, 105), (-103, 147), 20, 4)])
def test_on_a_narrow_pier_he_keeps_to_where_he_has_walked(sample, start, goal, north, ahead):
    """20261229-191043, t=274 and t=2544: he stood at the edge of the pier, or was sent off to the gate beside it, for 13 to 20 s."""
    pier, at = sample("pier"), (140, -40)
    w = Pier([pier[..., 0] // 80], (start[0] + at[0], start[1] + at[1]), north=north)
    w.walk, w.ahead = pier[..., 1] > 0, ahead
    k = kit(w)
    r, c = np.nonzero(pier[..., 2])
    k.atlas.area.trail = [(int(x) - at[0] - start[0], int(y) - at[1] - start[1]) for y, x in zip(r, c)]
    ok, said = k._go((goal[0] - start[0], goal[1] - start[1]))
    assert ok and math.dist(w.at, (goal[0] + at[0], goal[1] + at[1])) < 15 and w.t < 20, (said, w.at, w.t)


@pytest.mark.parametrize("start, north, most", [((-80, 124), 321, 9), ((-80, 124), 200, 9), ((-96, 118), 65, 14)])
def test_onto_the_pier_however_the_view_is_turned(sample, start, north, most):
    """The same pier with the map as it was after 20261229-230859, and where he walked on it in 20261229-204254 and -222113. Where its way lies
    between two of the eight that the keys know, he gave up at its mouth, or stood still every 2 px."""
    pier, at, goal = sample("pier_now"), (140, -40), (-118, 155)
    w = Pier([pier[..., 0] // 80], (start[0] + at[0], start[1] + at[1]), north=north)
    w.walk, w.ahead = pier[..., 1] > 0, 4
    k = kit(w)
    r, c = np.nonzero(pier[..., 2])
    k.atlas.area.trail = [(int(x) - at[0] - start[0], int(y) - at[1] - start[1]) for y, x in zip(r, c)]
    begin = w.t
    ok, said = k._go((goal[0] - start[0], goal[1] - start[1]))
    assert ok and math.dist(w.at, (goal[0] + at[0], goal[1] + at[1])) < 15 and w.t - begin < most, (said, w.at, w.t - begin)


class Edge(Pal3):
    """West of the square of 蜀山: the map has ground where he cannot go. He slides along that edge, down into the grass beside the slabs."""

    walk = None

    def _step(self, dt: float, a: float) -> None:
        drawn, self.places = self.places, [np.where(self.walk, A.FLOOR, A.WALL)]
        super()._step(dt, a)
        self.places = drawn


def _first_slab(sample, start, north) -> tuple:
    """The map there after 20261231-081019, and his steps in their order. `start` and what is returned: as the positions of 20261231-054847."""
    ground, steps, pad, zero = sample("first_slab"), sample("first_slab_steps")[..., :2].reshape(-1, 2), 120, (215, 95)
    at = tuple(start[i] + zero[i] + pad for i in (0, 1))
    w = Edge([np.pad(ground[..., 0] // 80, pad, constant_values=A.SOLID)], at, north=north)
    w.walk = np.pad(ground[..., 1] > 0, pad)
    k = kit(w)
    k.atlas.area.trail = [(int(x) + pad - at[0], int(y) + pad - at[1]) for x, y in steps if x or y]
    return k, w, lambda p: (p[0] - start[0], p[1] - start[1])


@pytest.mark.parametrize("start, north", [((-100, 0), 270), ((-100, 0), 0), ((-100, 0), 225), ((-124, -11), 270), ((-123, 4), 270)])
@pytest.mark.parametrize("goal", [(-197, 23), (-176, -9)])
def test_held_up_he_goes_past_it_as_he_went_before(sample, start, north, goal):
    """20261231-054847, t=63, 1275 and 1313: the slabs begin 2 px beside the way on the map. He slid off it into the grass, tried that five times and gave up, though he had walked over there before."""
    k, w, at = _first_slab(sample, start, north)
    begin = w.t
    ok, said = k._go(at(goal))
    assert ok and w.t - begin < 14, (said, k.atlas.pos, w.t - begin)


@pytest.mark.parametrize("start, north, goal", [((-100, 0), 270, (-176, -9)), ((-100, 0), 225, (-176, -9)), ((-100, 0), 0, (-197, 23)), ((-123, 4), 270, (-197, 23))])
def test_where_he_was_held_up_before_he_does_not_push_against_it_first(sample, start, north, goal):
    """The same place: only then did he go in his own steps, some 4 s later, each time he came there."""
    k, w, at = _first_slab(sample, start, north)
    begin = w.t
    ok, said = k._go(at(goal))
    assert ok and w.t - begin < 6.3, (said, k.atlas.pos, w.t - begin)  # 7.1 to 9.0 before, 3.8 to 5.3 now


def test_where_he_went_to_and_fro_he_was_held_up(sample):
    k, w, at = _first_slab(sample, (-100, 0), 270)
    area, line = k.atlas.area, [at((x, -8)) for x in range(-100, -160, -2)]
    held = area.held_up(line)
    assert at((-126, -8)) in held and at((-100, -8)) not in held and at((-158, -8)) not in held, held
    area.trail = line  # gone straight on
    assert area.held_up(line) == []


def test_only_steps_that_went_past_it_lead_on(sample):
    k, w, at = _first_slab(sample, (-129, -5), 270)
    area, line = k.atlas.area, [at((-130 - i, -8)) for i in range(20)]
    old = area.steps_past((0, 0), line)
    assert len(old) > 3 and old[0][0] >= 0 and old[-1][0] <= -8 and all(math.dist(p, q) <= A.NEAR for p, q in zip(old, old[1:])), old
    area.trail = [p for p in area.trail if p[0] >= 0]  # he has only ever stood before it
    assert area.steps_past((0, 0), line) == []
    area.trail = []
    assert area.steps_past((0, 0), line) == []


def test_somebody_stands_where_he_went_before():
    """Then his steps do not get him on either: he gives up as before."""
    w = Pal3([place([(200, 200, 360, 280), (228, 276, 235, 380), (250, 276, 270, 300)])], (300, 240))
    w.people = [(231, 288)]
    k = kit(w)
    k.atlas.area.trail += [(x - 300, 0) for x in range(296, 230, -4)] + [(-69, y - 240) for y in range(244, 372, 4)]
    ok, said = k._go((-69, 125))
    assert not ok and "有东西挡着" in said and math.dist(w.at, (231, 288)) < 16 and w.t < 32, (said, w.at, w.t)


@pytest.mark.parametrize("dx, dy", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_the_pier_hangs_together_however_the_cells_lie(sample, dx, dy):
    """The same pier on a map that begins 1 px farther to the side: the one px that two rows have in common at its bend was alone in a cell of
    2 x 2 px, and the way ended at (-94, 151)."""
    pier, start, goal = sample("pier_now")[..., 0] // 80, (-60, 105), (-118, 155)
    area = A.Area(1, codes=np.pad(pier, ((dy, 2 - dy), (dx, 2 - dx))), origin=(140 + dx, -40 + dy), trail=[start])
    for a, b in ((start, goal), (goal, start)):
        line, whole = area.way(a, b, near=3)
        assert whole, line[-1]
    assert area.reachable(start)[area.cell(goal)] and area.reachable(goal)[area.cell(start)]


def test_what_the_arrow_hides_is_not_taken_for_a_wall():
    """Only a cell with some wall in it is one that the way had better not go through: around the arrow the rest is just not seen yet."""
    area = A.Area(1, trail=[(0, 0)])
    y, x = np.mgrid[-256:256, -256:256]
    area.codes[np.hypot(x, y) > 7.5] = A.FLOOR
    assert not area._tips().any()
    area.codes[256:, 256:][:20, :20][np.add.outer(range(20), range(20)) % 9 == 0] = A.WALL  # slanting ones
    assert area._tips().any()


def test_over_the_pier_on_a_map_that_began_beside_it(sample):
    """In a trial he stopped at (-94, 148) and was told that no way leads on, though he stood on the pier."""
    pier, at, start, goal = sample("pier_now"), (140, -40), (-95, 118), (-118, 155)
    w = Pier([pier[..., 0] // 80], (start[0] + at[0], start[1] + at[1]), north=88)
    w.walk = pier[..., 1] > 0
    ok, said = kit(w)._go((goal[0] - start[0], goal[1] - start[1]))
    assert ok and math.dist(w.at, (goal[0] + at[0], goal[1] + at[1])) < 15, (said, w.at)


@pytest.mark.parametrize("leaves", [7, 99])
def test_before_the_only_way_he_waits_and_does_not_wander_off(leaves):
    """渝州西南, 20261229-191043, t=1457: held up at the mouth of the pier, he took it for closed and went to the place on the bank that was
    nearest to the goal as the crow flies, where there was no way on."""
    w = Pal3([place([(200, 200, 360, 280), (228, 276, 235, 380), (250, 276, 270, 300)])], (300, 240))
    w.people = [(231, 288)]
    k, sleep = kit(w), w.sleep

    def later(seconds: float) -> None:
        sleep(seconds)
        if w.t > leaves:
            w.people = []

    w.sleep = later
    ok, said = k._go((-69, 125))
    assert ok if leaves < 99 else not ok and "只有这一条路" in said and math.dist(w.at, (231, 288)) < 16, (said, w.at, w.t)


@pytest.mark.parametrize("holds", [0.0, 5.8])
def test_a_row_of_stumps_that_the_map_does_not_show_is_given_up_soon(holds):
    """九龙坡, 20261229-204254: played again, he pushed against such a gate for 37 to 47 s. What he touches holds him: only ways that lead off it are free."""
    w = Pal3([place([(150, 200, 260, 290), (220, 284, 240, 316), (200, 310, 330, 400)], rocks=40)], (230, 220))
    walk, stumps = w._walk, [(x, 300) for x in range(218, 244, 6)]

    def held(dt: float) -> None:
        was = tuple(w.at)
        walk(dt)
        for s in stumps:
            d = math.dist(was, s)
            if math.dist(w.at, s) < min(5.0, d) or d < holds and (was[1] - s[1]) * (w.at[1] - was[1]) <= 0:
                w.at = list(was)

    w._walk = held
    k = kit(w)
    ok, said = k._go((0, 150))
    assert not ok and w.at[1] < 300 and w.t < 14, (said, w.at, w.t)
