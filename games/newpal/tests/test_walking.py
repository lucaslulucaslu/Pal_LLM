"""Walking by the map, in a made-up game that takes keys."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from fake_newpal import H, Painted, W, painting
from test_dialogue import said

from games.newpal.atlas import STEP, Area, cell, middle
from games.newpal.kit import HEADS, Kit, _Ground

PACE = 0.035  # s for a step


class Mouse:
    """The hands of a GameWindow, as far as a button is held: while it is down he walks to that side."""

    settle = brief = 0.08

    def __init__(self, win):
        self.win, self.log = win, []

    def reach(self, x: int, y: int) -> str:
        self.log.append(("there", x, y))
        return "where it was"

    def button(self, button: str, x: int, y: int, down: bool) -> None:
        self.log.append((down, self.win.t))
        self.win.active = [["left", "right"][x > self.win.game.at[0] - self.win.game.view[0]]] if down else []

    def back(self, was: str) -> None:
        self.log.append(was)


LATE = 0.12  # s from a key to the step it makes, as recorded in the real game


class Window:
    """What the kit needs of a GameWindow. Time goes by only when somebody waits."""

    def __init__(self, game: Painted):
        self.game, self.t, self.down, self.moved, self.doors, self.black = game, 0.0, [], 0.0, [], 0.0
        self.active, self.coming, self.been = [], [], [game.at]  # keys the game knows of; those it is still to hear of; his way
        self.uneven, self.late = None, LATE  # a random.Random: each time he sets out keys are late in another way

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        end = self.t + seconds
        while self.moved + PACE <= end:
            self.moved += PACE
            while self.coming and self.coming[0][0] <= self.moved:
                self.active = self.coming.pop(0)[1]
            if self.active and self.moved >= self.black:
                self.game.walk("+".join(self.active))
                self.been.append(self.game.at)
                for door, (ground, at) in self.doors:
                    if math.dist(self.game.at, door) < 12 and self.game.ground is not ground:
                        self.game.ground, self.game.at, self.black = ground, at, self.moved + 0.5
                        break
        self.t = end

    def capture(self) -> np.ndarray:
        f = np.zeros((H, W, 3), np.uint8) if self.t < self.black else self.game.picture()
        self.sleep(0.03)  # to look at it takes time as well
        return f

    def _comes(self) -> None:
        t = self.t + self.late + (self.uneven.uniform(-0.03, 0.03) if self.uneven else 0.0)
        self.coming.append((max(t, self.coming[-1][0]) if self.coming else t, list(self.down)))

    def click(self, x: float, y: float, button: str = "left", seconds: float = 0) -> None:
        self.pressed = seconds

    def key_down(self, k: str) -> None:
        if self.uneven and not self.down:
            self.late = self.uneven.uniform(0.03, 0.2)
        self.down.append(k)
        self._comes()

    def key_up(self, k: str) -> None:
        if k in self.down:
            self.down.remove(k)
            self._comes()

    def tap(self, k: str, ms: int = 60) -> None:
        self.sleep(ms / 1000)

    def point(self, *a) -> np.ndarray:
        return self.capture()


@pytest.fixture
def play(tmp_path):
    w = Window(Painted())
    k = Kit(w, None, tmp_path)
    k.win.capture()
    return w, k


def on_map(k: Kit, w: Window, place, zero) -> dict:
    """Where on the map the player sees this place of the painting is."""
    k._view({})
    _, (x0, y0), by = k._shown
    return {"x": (place[0] - zero[0] - x0) * by, "y": (place[1] - zero[1] - y0) * by}


def test_back_along_the_way_he_came(play):
    w, k = play
    zero = w.game.view
    k.hold(["right"], 1.5)
    k.hold(["down"], 1.2)
    k.hold(["right"], 1.0)
    rep = k._walk_on_map(on_map(k, w, (445, 410), zero))
    assert rep.ok, rep.text
    assert math.dist(w.game.at, (445, 410)) < 24 and not w.down


def test_the_maps_are_told_which_way_the_keys_send_him(play):
    w, k = play
    for keys, way in ((["left", "up"], 315), (["down"], 180), (["down+right"], 135)):
        k.hold(keys, 0.4)
        assert k.atlas._told[0] == way and k.win.way is None and not w.down
    k.win.sleep(0.4)
    assert k.atlas._told[0] == 135 and w.now() - k.atlas._told[1] > 0.3


def to_and_fro(been) -> float:
    """How many px he has gone against the way he was going 0.3 s before."""
    out, n = 0.0, 8
    for i in range(n, len(been) - 1):
        (a, b), (c, d), (e, f) = been[i - n], been[i], been[i + 1]
        if (c - a) * (e - c) + (d - b) * (f - d) < 0:
            out += math.dist((c, d), (e, f))
    return out


@pytest.mark.parametrize("goal", [(405, 402), (605, 402), (661, 602), (789, 634)])
def test_he_walks_straight_and_does_not_run_past(play, goal):
    """Real: keys work 0.12 s late, and he went in snakes along every road and round and round the goal: 8 s at a bridge."""
    w, k = play
    zero = w.game.view
    k.hold(["right"], 1.7)
    k.hold(["down"], 1.0)
    k.hold(["right", "down"], 0.2)
    k.hold(["right"], 0.5)
    here, w.been, begin = w.game.at, [], w.t
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert rep.ok and math.dist(w.game.at, goal) < 24, rep.text
    dx, dy = abs(here[0] - goal[0]), abs(here[1] - goal[1])
    least = max(dx, dy) + 0.42 * min(dx, dy)
    way = sum(math.dist(a, b) for a, b in zip(w.been, w.been[1:]))
    assert way < 1.25 * least + 40 and to_and_fro(w.been) <= 16, (way, least, to_and_fro(w.been))
    assert w.t - begin < 1.5 * least / 8 * PACE + 1.5


def test_at_the_goal_he_stops_also_when_keys_work_unevenly(play):
    """Real: they work after 0 to 0.2 s. He ran past the goal, back and past it again, for 6 s."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    k.hold(["right"], 2.0)
    w.uneven = random.Random(5)
    after = []
    for i in range(16):
        goal = x + 60 + i % 2 * 300 + i, y
        w.been = []
        rep = k._walk_on_map(on_map(k, w, goal, zero))
        w.sleep(0.5)
        assert rep.ok and math.dist(w.game.at, goal) < 45, rep.text
        near = next(j for j, p in enumerate(w.been) if math.dist(p, goal) < 24)
        after.append(round(sum(math.dist(a, b) for a, b in zip(w.been[near:], w.been[near + 1 :]))))
    assert max(after) <= 150 and sum(after) <= 16 * 70, after


def test_a_long_way_round_is_told(play, monkeypatch):
    """Real: he went round and round the goal for 8 s and it said no more than that he was there: nobody could know."""
    w, k = play
    zero = w.game.view
    k.hold(["right"], 1.5)
    k.hold(["left"], 1.5)
    x, y = w.game.at
    w.game.walls[y - 200 : y + 40, x + 100 : x + 140] = w.game.walls[y - 200 : y - 160, x - 200 : x + 140] = True
    w.been = []
    rep = k._walk_on_map(on_map(k, w, (x + 240, y), zero))
    walked = sum(math.dist(a, b) for a, b in zip(w.been, w.been[1:]))
    assert rep.ok and ("绕了远路" in rep.text) == (walked > 240 * 1.6 + 150), (rep.text, walked)
    here = w.game.at
    rep = k._walk_on_map(on_map(k, w, (here[0] + 120, here[1]), zero))
    assert rep.ok and "远路" not in rep.text, rep.text


def test_a_wall_on_the_way_is_walked_round(play):
    w, k = play
    zero = w.game.view
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    w.game.walls[300:440, 520:560] = True  # it came down behind him: the trail leads through it
    rep = k._walk_on_map(on_map(k, w, (645, 402), zero))
    assert rep.ok, rep.text
    assert math.dist(w.game.at, (645, 402)) < 24


def test_where_no_way_leads_he_says_so(play):
    w, k = play
    zero = w.game.view
    k.hold(["right"], 1.0)
    x, y = w.game.at
    w.game.walls[y + 24 : y + 40, :] = True
    rep = k._walk_on_map(on_map(k, w, (x, y + 120), zero))
    assert not rep.ok and "没" in rep.text and not w.down


def test_through_doors_to_a_place_with_a_name(play):
    w, k = play
    first, second = w.game.ground, painting(1400, 1000, 9)
    w.doors = [((805, 402), (second, (301, 602)))]
    k.hold(["right"], 2.6)
    assert w.game.ground is second
    k.hold(["right"], 1.2)
    k._name({"name": "后山"})
    w.doors = [((301, 602), (first, (765, 402)))]
    k.hold(["left"], 1.8)
    assert w.game.ground is first
    k.hold(["left"], 1.0)
    w.doors = [((805, 402), (second, (325, 602)))]
    rep = k._travel({"place": "后山"})
    assert rep.ok and w.game.ground is second and "后山" in rep.text, rep.text


def test_the_player_gets_a_map(play):
    w, k = play
    k.hold(["right"], 1.0)
    rep = k._mark({"name": "树"})
    assert "树" in rep.text and k._view({}).ok and "标记“树”" in k._view({}).text and k._large.width <= 1200
    assert k.chart()[1]()[0].shape == (800, 1280, 3) and k.here()[1] == k.atlas.pos


def test_all_tools_have_a_place(play):
    names = [t.name for t in play[1].tools()]
    assert len(names) == len(set(names)) and {"view_map", "walk_on_map", "travel_to", "mark_place", "name_area"} <= set(names)


def test_somebody_who_talks_on_the_way_is_no_wall(play, monkeypatch):
    w, k = play
    zero = w.game.view
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    picture, walk, x0 = w.game.picture, w.game.walk, w.game.at[0]
    talks = lambda: w.game.at[0] > x0 + 200  # noqa: E731

    def boxed():
        f = picture().copy()
        if talks():
            f[330:470] = f[330:470] // 3 + np.uint8(int(w.t * 40) % 9)  # and the letters come one by one
        return f

    monkeypatch.setattr(w.game, "picture", boxed)
    monkeypatch.setattr(w.game, "walk", lambda way: None if talks() else walk(way))
    walls = len(k.atlas.area.blocked)
    rep = k._walk_on_map(on_map(k, w, (x0 + 400, w.game.at[1]), zero))
    assert not rep.ok and "说话" in rep.text and len(k.atlas.area.blocked) == walls, rep.text


def talks_from(w: Window, monkeypatch, begun) -> None:
    """The box is open as soon as `begun()` says so, and he does not walk then."""
    picture, walk = w.game.picture, w.game.walk
    monkeypatch.setattr(w.game, "picture", lambda: said(picture(), 9) if begun() else picture())
    monkeypatch.setattr(w.game, "walk", lambda way: None if begun() else walk(way))


@pytest.mark.parametrize("lost", [False, True])
def test_a_box_that_opens_on_the_way_is_told(play, monkeypatch, lost):
    """Real: "cannot make out the picture" was all it said, as it had lost sight of him."""
    w, k = play
    zero, x0 = w.game.view, w.game.at[0]
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    begun = lambda: w.game.at[0] > x0 + 200  # noqa: E731
    talks_from(w, monkeypatch, begun)
    look = k.atlas.look

    def loses(*a):
        look(*a)
        if lost and begun():
            k.atlas.pos = None

    monkeypatch.setattr(k.atlas, "look", loses)
    walls = len(k.atlas.area.blocked)
    rep = k._walk_on_map(on_map(k, w, (x0 + 400, w.game.at[1]), zero))
    assert not rep.ok and "对话框打开了" in rep.text and "认不出" not in rep.text, rep.text
    assert len(k.atlas.area.blocked) == walls and not w.down


@pytest.mark.parametrize("then", ["talk", "fight"])
def test_a_story_that_holds_him_first_leaves_no_walls(play, monkeypatch, then):
    """Real: he stood still for 0.8 s before the box opened, and that was put on the map as walls."""
    w, k = play
    zero, x0 = w.game.view, w.game.at[0]
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    held, picture, walk = [], w.game.picture, w.game.walk

    def walks(way):
        if w.game.at[0] <= x0 + 200:
            return walk(way)
        held.append(w.t)

    def shown():
        if not held or w.t < held[0] + 1.5:
            return picture()
        return said(picture(), 9) if then == "talk" else painting(W, H, 77)

    monkeypatch.setattr(w.game, "walk", walks)
    monkeypatch.setattr(w.game, "picture", shown)
    area = k.atlas.area
    before = set(area.blocked), set(area.refused), set(area.trail)
    rep = k._walk_on_map(on_map(k, w, (x0 + 400, w.game.at[1]), zero))
    assert not rep.ok and ("对话框打开了" if then == "talk" else "认不出") in rep.text and not w.down, rep.text
    assert (set(area.blocked), set(area.refused)) == before[:2] and before[2] <= area.trail


def test_a_black_screen_is_told_and_leaves_no_walls(play, monkeypatch):
    """Real: a fight began, he was held for 0.3 s and the screen went black: "a box lies over the picture"."""
    w, k = play
    zero, x0 = w.game.view, w.game.at[0]
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    held, picture, walk = [], w.game.picture, w.game.walk
    monkeypatch.setattr(w.game, "walk", lambda way: held.append(w.t) if w.game.at[0] > x0 + 200 else walk(way))
    monkeypatch.setattr(w.game, "picture", lambda: np.zeros((H, W, 3), np.uint8) if held and w.t > held[0] + 0.3 else picture())
    walls = set(k.atlas.area.blocked)
    area = k.atlas.area
    rep = k._walk_on_map(on_map(k, w, (x0 + 400, w.game.at[1]), zero))
    assert not rep.ok and "停下来了：画面全黑" in rep.text and set(area.blocked) == walls and not w.down, rep.text


def test_ground_that_moves_does_not_stop_him(play, monkeypatch):
    """Real: on the rocks in a lake of blood he stopped at every rock's edge, for "a box": the blood flows."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    ys, xs = np.mgrid[:1200, :1600]
    lake = ((xs // 60 + ys // 60) % 2 == 0) & (np.abs(ys - y) > 60)
    ground = w.game.ground
    w.game.walls[y - 60 : y + 30, x + 120 : x + 160] = True

    def flows():
        w.game.ground = np.where(lake[..., None], ground // 2 + np.uint8(int(w.t * 10) % 40), ground)
        return picture()

    picture = w.game.picture
    monkeypatch.setattr(w.game, "picture", flows)
    rep = k._walk_on_map(on_map(k, w, (x + 300, y), zero))
    assert rep.ok and math.dist(w.game.at, (x + 300, y)) < 24, rep.text


def test_only_where_he_has_walked_if_the_player_says_so(play):
    """Real: across the water it was nearer, and he went for it, though the way over the rocks was known."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    for way in ("down", "right", "up"):
        k.hold([way], 1.4)
    goal, w.been = w.game.at, []
    y += 80  # where he began he was not known yet
    rep = k._walk_on_map({**on_map(k, w, (x, y), zero), "walked_only": True})
    assert rep.ok and math.dist(w.game.at, (x, y)) < 24 and "相差" not in rep.text, rep.text
    assert max(b for _, b in w.been) > y + 170  # round by the way he came
    rep = k._walk_on_map({**on_map(k, w, (goal[0], goal[1] - 80), zero), "walked_only": True})
    assert rep.ok and math.dist(w.game.at, goal) < 40 and "最近的绿点，相差" in rep.text, rep.text
    k.atlas.area.trail = {c for c in k.atlas.area.trail if c[1] < cell((0, y - zero[1] + 100))[1] or c[1] > cell((0, y - zero[1] + 200))[1]}
    here = w.game.at
    rep = k._walk_on_map({**on_map(k, w, (x, y), zero), "walked_only": True})
    assert not rep.ok and "绿点没有连到" in rep.text and w.game.at == here, rep.text


def test_a_small_tear_in_his_track_does_not_keep_him(play):
    """Real: he was not seen on the way back from a chest in a cave, that bit of the track was not kept, and four times he was told that no
    green points led back to the entrance."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    for way in ("down", "right", "up"):
        k.hold([way], 1.4)
    goal, w.been = w.game.at, []
    y += 80
    whole, (_, top) = set(k.atlas.area.trail), cell((0, y - zero[1] + 100))
    k.atlas.area.trail = {c for c in whole if not top <= c[1] < top + 8}
    rep = k._walk_on_map({**on_map(k, w, (x, y), zero), "walked_only": True})
    assert rep.ok and math.dist(w.game.at, (x, y)) < 24 and "断开的地方" in rep.text, rep.text
    assert max(b for _, b in w.been) > y + 170  # and not across what lies between
    rep = k._walk_on_map({**on_map(k, w, (goal[0], goal[1] - 80), zero), "walked_only": True})
    assert rep.ok and "断开的地方" not in rep.text, rep.text  # he has been there now


def across_the_water(w: Window, k: Kit, wide: float = 0.9, deep: float = 1.4) -> tuple[int, int]:
    """He walks round a bay, so many s across and down, and stands on the other side of it. Where he began, which is returned, there is
    an exit and a mark."""
    k.hold(["right"], 0.4)
    k._mark({"name": "对岸"})
    k.atlas.area.exits[cell(k.atlas.pos)] = 2, (0, 0)
    k.atlas.areas[2] = type(k.atlas.area)(2, "外面")
    begun = w.game.at
    for way, seconds in (("down", deep), ("right", wide), ("up", deep)):
        k.hold([way], seconds)
    return begun


@pytest.mark.parametrize("place", ["对岸", "外面"])
@pytest.mark.parametrize("wide, deep", [(0.9, 1.4), (0.21, 2.4), (0.14, 2.4)])
def test_travel_goes_by_the_way_he_came_and_not_across_the_water(play, place, wide, deep):
    """Real: 6 points of blood were between a rock and the stones that lead to the exit, and travel_to went for them, twice. From the end
    of that rock it was only one point, and he would go for that even where it costs 32 times as much. The walls of a temple are thinner still:
    whoever may go two steps beside the points on both sides of one goes right through it."""
    w, k = play
    x0, y0 = across_the_water(w, k, wide, deep)
    (x, y), w.been = w.game.at, []
    w.game.walls[: y + 200, (x0 + x) // 2 - 4 : (x0 + x) // 2 + 4] = True
    k._travel({"place": place})
    there = next((i for i, p in enumerate(w.been) if math.dist(p, (x0, y0)) < 16), None)  # at the exit he then tries some ways out
    assert there and there < 200, w.been[::20]  # steps: it is 110 and 150
    assert not any(x0 + 12 < a < x - 12 and b < y + 200 for a, b in w.been[:there]), w.been[:there:20]


def test_travel_goes_where_he_once_went_hidden_and_not_through_a_wall(play):
    """Real, 20270101-071246: from the stairs of a palace to its hall, 24 steps of his track were missing behind a wall. Another wall with his
    track on both sides looked nearer, and he tried for 16 s to get through that."""
    w, k = play
    x0, y0 = across_the_water(w, k, 0.21, 2.4)
    (x, y), w.been, area = w.game.at, [], k.atlas.area
    w.game.walls[: y + 400, (x0 + x) // 2 - 4 : (x0 + x) // 2 + 4] = True
    rows = sorted({c[1] for c in area.trail})
    area.dim = {c for c in area.trail if rows[20] < c[1] < rows[44]}
    area.trail -= area.dim
    k._travel({"place": "对岸"})
    there = next((i for i, p in enumerate(w.been) if math.dist(p, (x0, y0)) < 24), None)
    assert there and there < 200, w.been[::20]
    assert not any(x0 + 12 < a < x - 12 and b < y + 400 for a, b in w.been[:there]), w.been[:there:20]


def test_to_any_point_as_well_he_goes_round_a_thin_wall_by_his_old_track(play):
    """Real: the way was 525 px long and he went 6026, up and down before a wall three steps thick, on both sides of which he had walked."""
    w, k = play
    zero = w.game.view
    x0, y0 = across_the_water(w, k, 0.14, 2.4)
    (x, y), w.been = w.game.at, []
    w.game.walls[: y + 400, (x0 + x) // 2 - 4 : (x0 + x) // 2 + 4] = True
    rep = k._walk_on_map(on_map(k, w, (x0, y0 + 80), zero))
    assert rep.ok and math.dist(w.game.at, (x0, y0 + 80)) < 24 and "远路" not in rep.text, rep.text
    assert len(w.been) < 200 and not any(x0 + 12 < a < x - 12 and b < y + 400 for a, b in w.been), w.been[::20]


def test_a_thin_wall_is_not_tried_in_one_place_after_the_other(play, monkeypatch):
    """Real: his old track was 200 steps longer than straight through a wall three steps thick, on both sides of which he had walked. He tried
    that wall for 35 s: 6183 px instead of 1453."""
    w, k = play
    zero = w.game.view
    monkeypatch.setattr("games.newpal.kit.ROUND_BY", 0)
    k.hold(["left"], 3.0)
    begun = w.game.at
    k.hold(["right"], 4.5)
    k.hold(["down"], 0.14)
    k.hold(["left"], 4.5)
    y = w.game.at[1]
    w.game.walls[(begun[1] + y) // 2 - 12 : (begun[1] + y) // 2 + 12, : begun[0] + 1000] = True
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, begun, zero))
    assert rep.ok and w.t - begin < 23, (rep.text, w.t - begin)


def test_travel_goes_on_where_the_trail_is_broken_or_somebody_stands_on_it(play):
    w, k = play
    across_the_water(w, k)
    area, (x, y) = k.atlas.area, w.game.at
    rows = sorted({c[1] for c in area.trail})
    area.trail = {c for c in area.trail if not rows[12] < c[1] < rows[20]}
    w.game.walls[y + 300 : y + 345, x - 130 : x - 85] = True
    begin = w.t
    rep = k._travel({"place": "对岸"})
    assert rep.ok and w.t - begin < 15 and not w.down, (rep.text, w.t - begin)


def test_a_wall_he_got_round_before_the_talk_stays_on_the_map(play, monkeypatch):
    w, k = play
    zero, x0 = w.game.view, w.game.at[0]
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    w.game.walls[300:440, 520:560] = True
    talks_from(w, monkeypatch, lambda: w.game.at[0] > 600)
    rep = k._walk_on_map(on_map(k, w, (x0 + 400, w.game.at[1]), zero))
    assert "对话框打开了" in rep.text and k.atlas.area.blocked, rep.text


def test_a_known_place_where_he_is_not_seen_is_not_called_unknown(play, monkeypatch):
    """Real: all ten walks that "could not make out the picture" were in a place it knew; only he was not found."""
    w, k = play
    zero, x0 = w.game.view, w.game.at[0]
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    look = k.atlas.look

    def loses(*a):
        look(*a)
        if w.game.at[0] > x0 + 200:
            k.atlas.pos = None

    monkeypatch.setattr(k.atlas, "look", loses)
    rep = k._walk_on_map(on_map(k, w, (x0 + 400, w.game.at[1]), zero))
    assert not rep.ok and "看不出人在" in rep.text and "#1" in rep.text and "认不出" not in rep.text and not w.down, rep.text


def test_with_the_box_open_no_arrow_is_pressed(play, monkeypatch):
    w, k = play
    zero, pressed = w.game.view, []
    k.hold(["right"], 1.0)
    to = on_map(k, w, (405, 402), zero)
    talks_from(w, monkeypatch, lambda: True)
    monkeypatch.setattr(w, "key_down", pressed.append)
    rep = k._walk_on_map(to)
    assert not rep.ok and "没有走：对话框开着" in rep.text and not pressed, rep.text


def test_a_box_that_opens_at_an_exit_ends_the_search_for_the_way_out(play, monkeypatch):
    w, k = play
    k.hold(["right"], 1.0)
    begun = []
    talks_from(w, monkeypatch, lambda: bool(begun))
    out = k._out

    def at_the_exit(*a):
        begun.append(w.t)
        return out(*a)

    monkeypatch.setattr(k, "_out", at_the_exit)
    ok, text = k._go(k.atlas.pos, leave=True)
    assert not ok and "对话框打开了" in text and w.t - begun[0] < 0.5 and not w.down, text


def corner_of_a_terrace(w: Window) -> None:
    """Two slanted railings that meet above him on the left, as on the terrace in the lotus pond."""
    w.game.slippery = True
    ys, xs = np.mgrid[:1200, :1600]
    x0, y0 = w.game.at
    w.game.walls |= (np.abs((xs - x0) + (ys - y0) + 100) < 14) & (ys < y0 + 60)
    w.game.walls |= (np.abs((xs - x0) - (ys - y0) + 100) < 14) & (ys >= y0) & (ys < y0 + 120)


def test_a_slanted_railing_is_a_wall_though_he_slides_along_it(play):
    """Real: on the terrace in the lotus pond he slid to and fro along the railing for 40 s."""
    w, k = play
    zero = w.game.view
    k.hold(["right"], 1.0)
    k.hold(["left"], 1.0)
    x, y = w.game.at
    corner_of_a_terrace(w)
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, (x - 200, y), zero))
    assert w.t - begin < 25, rep.text
    assert rep.ok and math.dist(w.game.at, (x - 200, y)) < 24, rep.text  # round the lower end of it


def test_going_round_in_one_spot_ends_soon(play, monkeypatch):
    w, k = play
    zero = w.game.view
    k.hold(["right"], 2.0)
    k.hold(["left"], 1.0)
    n, walk = iter(range(100_000)), w.game.walk
    monkeypatch.setattr(w.game, "walk", lambda way: walk("left" if next(n) // 4 % 2 else "right"))  # wherever he wants to go
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, (w.game.at[0] + 250, w.game.at[1]), zero))
    assert not rep.ok and w.t - begin < 15 and not w.down, rep.text


def test_back_through_a_door_he_has_only_come_in_by(play):
    """Real: seven times "it is not known how to get there", where he had just come from."""
    w, k = play
    first, second = w.game.ground, painting(1400, 1000, 9)
    k.hold(["right"], 1.0)
    k._name({"name": "山下"})
    w.doors = [((805, 402), (second, (301, 602)))]
    k.hold(["right"], 1.6)
    assert w.game.ground is second
    k.hold(["right"], 1.2)
    w.doors = [((277, 602), (first, (765, 402)))]
    assert "没试过" in k._view({}).text
    rep = k._travel({"place": "山下"})
    assert rep.ok and w.game.ground is first, rep.text
    k.hold(["left"], 0.5)
    assert not k.atlas.areas[2].back and [to for to, _ in k.atlas.areas[2].exits.values()] == [1]


@pytest.mark.parametrize("tool", ["travel_to", "walk_on_map"])
def test_behind_a_wall_he_goes_round_over_the_other_map(play, tool):
    """Real: a temple of three levels, each in parts that only the stairs of another one lead to. He went to and fro before the wall between
    him and a place where he had been, and the other exits were "not known"."""
    w, k = play
    first, second = w.game.ground, painting(1400, 1000, 9)
    w.game.walls[:, 592:624] = True  # on both sides of it he has walked, so close that his track seems to have a gap there
    stairs = [((405, 602), (second, (501, 602))), ((501, 578), (first, (405, 578))), ((901, 474), (first, (1005, 402))), ((1005, 426), (second, (901, 498)))]
    w.doors = [((x + aside, y), to) for (x, y), to in stairs for aside in (0, -16, 16)]
    zero = w.game.view
    k.hold(["left"], 0.5)
    k._mark({"name": "西边"})
    goal = w.game.at
    k.hold(["right"], 1.7)
    k.hold(["left"], 0.8)
    k.hold(["left" if w.game.at[0] > 405 else "right"], abs(w.game.at[0] - 405) / 8 * PACE)
    k.hold(["down"], 1.0)
    assert w.game.ground is second
    w.game.walls = np.zeros((1200, 1600), bool)
    k.hold(["right"], (901 - w.game.at[0]) / 8 * PACE)
    k.hold(["up"], 0.9)
    assert w.game.ground is first and w.game.at[0] > 700
    w.game.walls[:, 592:624] = True
    k.hold(["left"], 2.2)
    x, y = w.game.at
    assert 624 <= x <= 640
    w.been, begin = [], w.t
    walls = w.game.walls
    step = w.game.walk
    w.game.walk = lambda way: (setattr(w.game, "walls", walls if w.game.ground is first else np.zeros((1200, 1600), bool)), step(way))[1]
    rep = k._travel({"place": "西边"}) if tool == "travel_to" else k._walk_on_map({**on_map(k, w, goal, zero), "walked_only": True})
    assert rep.ok and w.game.ground is first and math.dist(w.game.at, goal) < 24, (rep.text, w.game.at)
    assert w.t - begin < 15 and sum(abs(a - x) < 24 and abs(b - y) < 60 for a, b in w.been[:200]) < 12, (w.t - begin, w.been[:60])


def test_a_fight_behind_the_door_does_not_mean_he_did_not_arrive(play, monkeypatch):
    """Real: "到了 客栈大堂（#3）。没走到。", where a fight began as he came in."""
    w, k = play
    first, second = w.game.ground, painting(1400, 1000, 9)
    k.hold(["right"], 1.0)
    k._name({"name": "山下"})
    w.doors = [((805, 402), (second, (301, 602)))]
    k.hold(["right"], 2.8)
    w.doors = [((277, 602), (first, (765, 402)))]
    inside, picture = [], w.game.picture

    def shown():
        if w.game.ground is first:
            inside.append(w.t)
        return painting(W, H, 77) if inside and w.t > inside[0] + 0.2 else picture()

    monkeypatch.setattr(w.game, "picture", shown)
    rep = k._travel({"place": "山下"})
    assert "到了" in rep.text and "没走到" not in rep.text and rep.ok and not w.down, rep.text


def test_a_talk_on_the_way_through_is_named_as_the_reason(play, monkeypatch):
    """Real: "到了 客栈大堂（#3）。到了 余杭镇上（#9）。没走到。", where somebody began to talk at the door."""
    w, k = play
    first, second, third = w.game.ground, painting(1400, 1000, 9), painting(1400, 1000, 10)
    k.hold(["right"], 1.0)
    k._name({"name": "山下"})
    w.doors = [((805, 402), (second, (301, 602)))]
    k.hold(["right"], 2.8)
    w.doors = [((w.game.at[0] + 120, 602), (third, (301, 402)))]
    k.hold(["right"], 2.4)
    assert w.game.ground is third
    w.doors = [((277, 402), (second, (501, 602))), ((277, 602), (first, (765, 402)))]
    inside, picture = [], w.game.picture

    def shown():
        if w.game.ground is second:
            inside.append(w.t)
        return said(picture(), 9) if inside and w.t > inside[0] + 0.1 else picture()

    monkeypatch.setattr(w.game, "picture", shown)
    rep = k._travel({"place": "山下"})
    assert not rep.ok and "对话框打开了" in rep.text and "没走到" not in rep.text and not w.down, rep.text


def test_a_door_that_does_not_open_and_the_one_beside_it(play):
    """Real: he stood 11 squares beside the door of the inn, where an exit had once been noted, and gave up."""
    w, k = play
    first, second = w.game.ground, painting(1400, 1000, 9)
    w.doors = [((805, 402), (second, (301, 602)))]
    k.hold(["right"], 2.6)
    k.hold(["right"], 1.2)
    k._name({"name": "客栈"})
    w.doors = [((277, 602), (first, (765, 402)))]
    k._travel({"place": "#1"})
    k.hold(["left"], 0.6)
    assert w.game.ground is first
    a = k.atlas.area
    right = next(iter(a.exits))
    wrong = right[0] - 14, right[1]
    a.exits, a.heads = {wrong: a.exits[right], right: a.exits[right]}, {wrong: 0, right: 90}
    w.game.walls[330:386, :] = w.game.walls[420:476, :] = True
    w.doors = [((805, 402), (second, (325, 602)))]
    rep = k._travel({"place": "客栈"})
    assert rep.ok and w.game.ground is second, rep.text


@pytest.mark.parametrize("beside", [True, False])
def test_from_a_shut_exit_he_does_not_go_a_longer_way_round(play, monkeypatch, beside):
    """Real: to the place next door the way was shut, and he went back through two others to get round to it."""
    _, k = play
    k.hold(["right"], 1.0)
    a, here = k.atlas, k.atlas.area
    for i, name in ((2, "隔壁"), (3, "后路")):
        a.areas[i] = type(here)(i, name)
    here.exits = {(10, 10): (2, (0, 0)), (40, 40): (3, (0, 0))} | ({(12, 12): (2, (0, 0))} if beside else {})
    a.areas[3].exits = {(5, 5): (2, (0, 0))}
    tried = []
    monkeypatch.setattr(k, "_go", lambda goal, leave=False: (tried.append(cell(goal)), (False, "没走到。"))[1])
    rep = k._travel({"place": "隔壁"})
    assert not rep.ok and a.area is here and "停在" in rep.text and "隔壁" in rep.text, rep.text
    assert sorted(tried) == [(10, 10), (12, 12)][: 1 + beside]


def test_over_the_railing_does_not_work_so_he_takes_the_stairs(play):
    """Real: from the gallery of the inn he tried for 36 s to get down over the railing, to a door that he had always reached by the stairs."""
    w, k = play
    zero = w.game.view
    goal = w.game.at
    k.hold(["right"], 2.0)
    k.hold(["up"], 0.7)
    k.hold(["left"], 2.0)  # above the place where he began
    ys, xs = np.mgrid[:1200, :1600]
    x, y = w.game.at
    w.game.slippery = True
    w.game.walls |= (np.abs((ys - (y + goal[1]) // 2) - (np.abs((xs - x) % 160 - 80) - 40) // 2) < 16) & (xs < x + 400)
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert rep.ok and math.dist(w.game.at, goal) < 24 and w.t - begin < 12, (rep.text, w.t - begin)


def test_from_a_wall_he_does_not_go_a_long_way_round_over_new_ground_unless_asked_again(play):
    """Real: into the hall of a temple it was 539 px; after the first wall he went off through other rooms, 5932 px, and did not arrive."""
    w, k = play
    zero = w.game.view
    goal = w.game.at
    k.hold(["right"], 2.0)
    k.hold(["up"], 0.7)
    k.hold(["left"], 2.0)
    x, y = w.game.at
    w.game.walls[(y + goal[1]) // 2 - 16 : (y + goal[1]) // 2 + 16, : x + 400] = True
    a = k.atlas.area
    middle_x = cell((x - zero[0] + 230, 0))[0]
    a.trail = {c for c in a.trail if abs(c[0] - middle_x) > 10}  # nobody knows whether there is a way
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert not rep.ok and "没走过，没有去绕" in rep.text and w.t - begin < 8 and w.game.at[1] < (y + goal[1]) // 2 and not w.down, (rep.text, w.t - begin)
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert rep.ok and math.dist(w.game.at, goal) < 24 and w.t - begin < 12, rep.text


def test_the_long_way_round_to_the_other_side_of_a_cliff_is_not_gone(play):
    """Real: a chest at the head of some stairs, 347 px away. His old trail led to a cliff above it, 10 points short: too few to count as ground
    where he had not walked, so he went 5314 px, along the chains and over five rocks, and stood on that cliff."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    k.hold(["right"], 0.3)
    k.hold(["left"], 0.3)
    for way, seconds in (("right", 3.0), ("down", 1.0), ("left", 3.0)):
        k.hold([way], seconds)
    goal = x, y + 104
    for wall in (y + 30, goal[1] + 40):
        w.game.walls[wall : wall + 30, : x + 500] = True
    begin, w.been = w.t, []
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert not rep.ok and "没走过，没有去绕" in rep.text and w.t - begin < 7 and min(b for _, b in w.been) > goal[1] + 60, (rep.text, w.t - begin)
    assert "离出发处" in rep.text and "点远" not in rep.text, rep.text


def test_what_he_has_walked_already_counts_before_a_gap_at_the_goal(play):
    """Real: a chest behind a ditch, 1184 px away. He ran into the ditch after 1100 px; his old trail to the other side of it ended 78 px before the
    chest and was 2500 px long. That is not twice 1184 and 300 more, so he went: 4049 px, and then he stood behind another ditch."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    for way, seconds in (("right", 3.0), ("down", 0.85), ("left", 3.0), ("right", 3.0), ("up", 0.85), ("left", 0.6)):
        k.hold([way], seconds)
    goal = x, y + 112
    for wall in (y + 30, goal[1] + 36):
        w.game.walls[wall : wall + 30, : x + 500] = True
    begin, w.been = w.t, []
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert not rep.ok and "没走过，没有去绕" in rep.text and w.t - begin < 12, (rep.text, w.t - begin)
    assert max(b for _, b in w.been) < goal[1], w.been[::20]


def test_a_very_long_way_round_is_told_first_even_where_he_has_walked(play):
    """Real: in a tower whose walls move it was 520 px. His old trail was 3000 px, he had walked all of it, so he went, and a new wall stood across it:
    5151 px. The player would have gone another way."""
    w, k = play
    zero, goal = w.game.view, w.game.at
    for way, seconds in (("right", 5.0), ("down", 1.6), ("left", 5.0)):
        k.hold([way], seconds)
    y = w.game.at[1]
    w.game.walls[(goal[1] + y) // 2 - 16 : (goal[1] + y) // 2 + 16, : goal[0] + 1110] = True
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert not rep.ok and "，没有去绕" in rep.text and w.t - begin < 9 and w.game.at[1] > (goal[1] + y) // 2, (rep.text, w.t - begin)
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert rep.ok and math.dist(w.game.at, goal) < 24, rep.text


@pytest.mark.parametrize("seconds, goes", [(3.5, True), (5.0, False)])
def test_a_very_long_way_round_to_an_exit_is_told_first_as_well(play, seconds, goes):
    """Real, 20270101-071246: to some stairs it was 693 px. Something was in his way, his old trail was 3900 px, and he went without a word: 6027 px, to the
    wrong side of a wall. In 20261231-214535 it was 1750 px longer than he had set out for, and he arrived."""
    w, k = play
    k.hold(["left"], 0.6)
    area, out, c = k.atlas.area, w.game.at, cell(k.atlas.pos)
    area.exits[c] = 2, (0, 0)
    k.atlas.areas[2] = Area(2, "外面")
    k.hold(["right"], seconds)
    far = w.game.at[0]
    k.hold(["down"], 1.2)
    k.hold(["left"], seconds)
    area.trail |= {(c[0], y) for y in range(c[1], cell(k.atlas.pos)[1])}  # he has gone there as well, and a wall has come down since
    w.game.walls[out[1] + 120 : out[1] + 152, : far - 60] = True
    begin, w.been = w.t, []
    rep = k._travel({"place": "外面"})
    there = lambda: any(math.dist(p, out) < 24 for p in w.been)  # noqa: E731
    assert there() is goes and ("，没有去绕" in rep.text) is not goes and not w.down, (rep.text, w.t - begin)
    assert "绕了远路" in rep.text or not goes, rep.text  # he had set out for the short way
    if not goes:
        assert w.t - begin < 9 and "都走过" in rep.text and "离出发处" in rep.text, (rep.text, w.t - begin)
        k._travel({"place": "外面"})
        assert there(), w.been[::20]


@pytest.mark.parametrize("right, aside", [(7, 0), (5, 1)])
def test_a_wall_above_the_stairs_is_noted_and_told_soon(play, right, aside):
    """Real, 20270101-071246: the exit was 64 px below him, behind a wall, with his track on both sides. He slid a step to the left or right, let go, and set out
    the same way again for 8 s, and no red point was noted; another time he tried that wall in one place after the other."""
    w, k = play
    k.hold(["right"], 1.0)
    k.hold(["left"], 0.5)
    area, (x, y), (u, v) = k.atlas.area, w.game.at, cell(k.atlas.pos)
    ys, xs = np.mgrid[:1200, :1600]
    top = y + 4 + np.maximum(0, xs - x - 16) * 0.36
    w.game.walls = (ys >= top) & (ys < top + 50)
    area.exits[u + aside, v + 8] = 2, (0, 0)
    k.atlas.areas[2] = Area(2, "外面")
    area.trail |= {(u + i, v) for i in range(-6, right)} | {(u + right + i, v + 1 + i // 3) for i in range(8)} | {(u + aside - i, v + 8) for i in range(12)}
    area.blocked |= {(u, v + 1): 0.0, (u + 2, v + 1): 0.0}
    known, begin = len(area.blocked) + len(area.refused), w.t
    rep = k._travel({"place": "外面"})
    assert not rep.ok and "次都过不去" in rep.text and "没走过" in rep.text and not w.down, rep.text
    assert len(area.blocked) + len(area.refused) >= known + 5 and w.t - begin < 13, (rep.text, w.t - begin)


@pytest.mark.parametrize("ways, here, shut", [
    (((225, 0.05), (180, 0.18)), (-1, 0), {180}),  # down all the time, and only a step to the left
    (((180, 0.25),), (1, 0), {180}),
    (((180, 0.25),), (1, 5), set()),  # he has come down
    (((225, 0.04), (180, 0.04)), (-1, 0), set()),  # too short to tell
    (((90, 0.2), (180, 0.2)), (6, 0), set()),  # round a corner: it was the second key, or it came late
])
def test_who_only_slides_along_does_not_get_on(play, ways, here, shut):
    w, k = play
    w.t, k._orders = 10.0, []
    for h, seconds in ways:
        k._orders.append((w.t, h))
        w.t += seconds
    k._orders.append((w.t, None))
    assert k._hindered((20, 20), 10.0, (20 + here[0], 20 + here[1])) == shut


def test_who_is_held_by_the_mouse_is_watched(play, monkeypatch):
    """Real: the button was held for 1.5 s, he went to the right and out, and nobody had looked: no exit, or one where he had stood before."""
    w, k = play
    first, second = w.game.ground, painting(1400, 1000, 9)
    k.hold(["left"], 0.6)
    w.doors = [((w.game.at[0] + 240, 402), (second, (301, 602)))]
    area, begun = k.atlas.area, k.atlas.pos
    w.hands, w._ready, w._own = Mouse(w), lambda: None, lambda x, y: (x, y)
    k.click(500, 250, seconds=2.0)
    k.hold(["right"], 0.5)
    there, (down, since), (up, until), back = w.hands.log
    assert w.game.ground is second and there == ("there", 500, 250) and back == "where it was" and down and not up and abs(until - since - 2) < 0.01
    ((c, (to, _)),) = area.exits.items()
    assert to == k.atlas.area.id and area.heads[c] == 90 and 200 < middle(c)[0] - begun[0] < 256, (middle(c), begun)
    k.click(500, 250)
    assert w.pressed == 0 and len(w.hands.log) == 4  # a short one as ever
    monkeypatch.setattr(w, "capture", lambda: open("no such picture"))
    with pytest.raises(OSError):
        k.win.click(500, 250, seconds=1)
    assert w.hands.log[-1][0] is False  # the button does not stay down


def exit_in_the_wrong_place(w: Window, k: Kit):
    """An exit to the second place is noted 80 px before a door that leads to the third."""
    first, second, third = w.game.ground, painting(1400, 1000, 9), painting(1400, 1000, 10)
    w.doors = [((805, 402), (second, (301, 602)))]
    k.hold(["right"], 2.8)
    k._name({"name": "后院"})
    a = k.atlas.areas[1]

    def back():
        w.game.ground, w.game.at = first, (625, 402)
        k.hold(["right"], 0.3)
        assert k.atlas.area is a

    back()
    ((c, to),) = a.exits.items()
    wrong = c[0] - 10, c[1]
    a.exits, a.heads = {wrong: to}, {wrong: 90}
    w.doors = [((805, 402), (third, (301, 602)))]
    return a, wrong, to, back, second


def test_an_exit_that_leads_elsewhere_again_and_again_is_taken_from_the_map(play):
    """Real: `travel_to` went by an exit that had been noted in the wrong place, and came to another room; and it would have done so each time."""
    w, k = play
    a, wrong, to, back, _ = exit_in_the_wrong_place(w, k)
    rep = k._travel({"place": "后院"})
    assert not rep.ok and a.exits.get(wrong) == to and "去掉" not in rep.text, rep.text  # he may have slid into the door beside it
    back()
    assert "上次前往时到了别处" in k._view({}).text
    rep = k._travel({"place": "后院"})
    assert not rep.ok and wrong not in a.exits and not a.missed and "已从图上去掉" in rep.text, rep.text


def test_after_it_has_led_elsewhere_the_other_exit_is_taken_first(play):
    w, k = play
    a, wrong, to, back, second = exit_in_the_wrong_place(w, k)
    k._travel({"place": "后院"})
    back()
    right = wrong[0] - 40, wrong[1] + 20
    a.exits[right], a.heads[right] = to, 180
    x, y = middle(wrong)
    assert k._next(to[0], set())[0] == right
    a.missed[right] = 1
    k._led(a, right, to[0])
    assert a.missed[right] == 1  # he has not gone out at all
    w.game.ground, w.game.at = second, (401, 602)
    k.hold(["right"], 0.3)
    k._led(a, right, to[0])
    assert right not in a.missed and right in a.exits


@pytest.mark.parametrize("other", [True, False])
def test_from_a_place_with_no_way_on_he_comes_back_and_takes_the_other_exit(play, other):
    """Real: an exit led into a cave with nothing but the way back, and he stopped there: the map had no other exit to where he was to go."""
    w, k = play
    a, wrong, to, back, second = exit_in_the_wrong_place(w, k)
    third = w.doors[0][1][0]
    back()
    k.hold(["up"], 1.0)
    k.win.sleep(0.3)
    if other:
        up = cell(k.atlas.pos)
        a.exits[up], a.heads[up] = to, 0
        w.doors.append(((w.game.at[0], w.game.at[1] - 24), (second, (901, 602))))
    k.hold(["down"], 1.0)
    k.hold(["right"], 0.3)
    w.doors.append(((253, 602), (w.game.ground, (701, 402))))
    assert k._next(to[0], set())[0] == wrong
    rep = k._travel({"place": "后院"})
    assert rep.ok is other and w.game.ground is (second if other else third) and "到了 #3" in rep.text, rep.text


def test_hidden_he_goes_on_at_an_exit_as_long_as_he_gets_on(play, monkeypatch):
    """Real: from where he was last seen in the hall it took 1 s along the wall until he was out."""
    w, k = play
    second, picture = painting(1400, 1000, 9), w.game.picture
    k.hold(["right"], 0.6)
    goal, x = k.atlas.pos, w.game.at[0]
    w.doors = [((x + 240, 402), (second, (301, 602)))]
    k.atlas.area.heads[cell(goal)] = 90

    def shown():
        (u, v), hides = w.game.view, w.game.ground is not second and w.game.at[0] > x + 8
        return w.game.ground[v : v + H, u : u + W].copy() if hides else picture()

    monkeypatch.setattr(w.game, "picture", shown)
    begin = w.t
    ok, text = k._go(goal, leave=True)
    assert ok and w.game.ground is second and w.t - begin < 4, text


def test_he_keeps_away_from_an_exit_that_he_is_not_to_go_out_by(play):
    """Real: on the way to a chest he stepped on some stairs, and was on another floor."""
    w, k = play
    zero, first, (x, y) = w.game.view, w.game.ground, w.game.at
    k.hold(["right"], 0.5)
    k.hold(["left"], 0.5)
    door = x + 200, y + 100
    w.doors = [(door, (painting(1400, 1000, 9), (301, 602)))]
    k.atlas.area.exits[cell((door[0] - zero[0], door[1] - zero[1]))] = 2, (0, 0)
    k.atlas.areas[2] = Area(2, "楼上")
    w.been = []
    rep = k._walk_on_map(on_map(k, w, (x + 400, y + 200), zero))
    assert rep.ok and w.game.ground is first and min(math.dist(p, door) for p in w.been) > 50, rep.text


def test_two_trails_on_both_sides_of_a_wall_are_not_one():
    """Real: in a temple the points beside a chest and those in the passage behind the wall were 4 apart, and with walked_only he tried to get
    through there for 8 s."""
    a, k = _seen(120, 80), Kit.__new__(Kit)
    a.trail = {(x, 30) for x in range(10, 19)} | {(x, 34) for x in range(10, 19)} | {(18, y) for y in range(30, 35)}
    for walked, by_trail in ((2, False), (0, True)):
        way = k._way(_Ground(a, walked=walked, by_trail=by_trail), middle((12, 30)), middle((12, 34)))
        assert any(y == 32 and x >= 16 for x, y in way), way
    a.trail -= {(18, y) for y in range(31, 34)}  # then it goes on where the gap is, all the same
    assert k._way(_Ground(a, walked=2), middle((12, 30)), middle((12, 34)))
    assert not k._way(_Ground(a, walked=1), middle((12, 30)), middle((12, 34)))


def test_a_thing_he_cannot_stand_on_is_reached_when_he_is_beside_it(play):
    """Real: a white light among vases and a screen, 26 px from where he could stand: he tried for 8 s and "did not arrive"."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    k.hold(["right"], 1.0)
    w.game.walls[y - 34 : y + 34, x + 366 : x + 434] = True
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, (x + 400, y), zero))
    assert rep.ok and "旁边" in rep.text and math.dist(w.game.at, (x + 400, y)) <= 60 and w.t - begin < 7 and not w.down, (rep.text, w.t - begin, w.game.at)


def test_to_and_fro_without_coming_anywhere_new_ends_soon(play, monkeypatch):
    """Real: 40 s among the trees, always the same 100 px to and fro."""
    w, k = play
    zero = w.game.view
    k.hold(["right"], 2.0)
    k.hold(["left"], 1.0)
    n, walk = iter(range(100_000)), w.game.walk
    monkeypatch.setattr(w.game, "walk", lambda way: walk("left" if next(n) // 20 % 2 else "right"))
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, (w.game.at[0] + 400, w.game.at[1]), zero))
    assert not rep.ok and "来回走了" in rep.text and "边过不去" in rep.text and w.t - begin < 15 and not w.down, (rep.text, w.t - begin)


def test_in_a_corner_he_does_not_swing_to_and_fro_until_the_time_is_up(play):
    """Real: between a bamboo fence and a cupboard he went 16 px to and fro, 18 times in 8 s: each time past the point where he was to turn."""
    w, k = play
    zero = w.game.view
    k.hold(["down"], 2.0)
    goal = w.game.at
    k.hold(["up"], 2.0)
    (x, _), top = w.game.at, goal[1] - 64
    w.game.walls[top : top + 24, x - 400 : x + 400] = True
    w.game.walls[top - 200 : top, x - 64 : x - 40] = w.game.walls[top - 200 : top, x + 40 : x + 64] = True
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert not rep.ok and "试了 8 次" in rep.text and "边过不去" in rep.text and w.t - begin < 9 and not w.down, (rep.text, w.t - begin)
    begin = w.t
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    assert "试了 8 次" not in rep.text, rep.text  # asked again he goes on trying


def test_over_the_maps_he_goes_where_the_pieces_of_his_track_are_nearest(play):
    """Real: from a cave to the next tree but one it was one exit less by a branch that led to nothing, 16 steps from the rest of his track there; the
    other way had gaps of 9 in all, where roots had hidden him. He stood on that branch for 8 s."""
    _, k = play
    at = k.atlas
    cave, tree, hall, end = (Area(i, n) for i, n in ((11, "树洞"), (12, "枝干"), (13, "双洞"), (14, "岔口")))
    at.areas.update({a.id: a for a in (cave, tree, hall, end)})
    at.area, at.pos = cave, middle((0, 0))
    cave.trail = {(x, 0) for x in range(-20, 21)}
    tree.trail = {(x, 0) for x in range(20)} | {(x, 30) for x in range(20)} | {(x, 30) for x in range(25, 40)}
    hall.trail = {(x, 0) for x in range(20)}
    cave.exits = {(20, 0): (12, middle((0, 0))), (-20, 0): (13, middle((0, 0)))}
    hall.exits = {(19, 0): (12, middle((0, 30)))}
    tree.exits = {(39, 30): (14, (0, 0))}
    assert k._round(end, None, set()) is None  # no way is on his track from end to end
    assert k._next(14, set()) == ((-20, 0), 13, 3)
    assert k._next(14, {(11, (-20, 0))}) == ((20, 0), 12, 2)
    tree.trail |= {(0, y) for y in range(31) if y not in (10, 11, 12, 20, 21, 22)}  # two small gaps are no reason for one exit more
    assert k._next(14, set()) == ((20, 0), 12, 2)
    assert k._next(11, set()) is None


def test_every_way_out_is_tried_from_the_exit(play):
    """Real: the exit of the inn was noted with the way along its wall; tried first, that led him away from the door."""
    w, k = play
    second = painting(1400, 1000, 9)
    k.hold(["right"], 1.0)
    exit_, at = w.game.at, k.atlas.pos
    w.doors = [((exit_[0] + 32, exit_[1] - 32), (second, (301, 602)))]
    k.atlas.area.heads[cell(at)] = 90
    begin = w.t
    ok, text = k._go(at, leave=True)
    assert ok and w.game.ground is second and w.t - begin < 15, text


def test_the_player_tells_two_places_with_one_painting_apart(play):
    """Real: "this picture is the same as that of another cave", and there was no way to say so."""
    w, k = play
    first, cave = w.game.ground, painting(1400, 1000, 9)
    k.hold(["right"], 0.5)
    k._name({"name": "山下"})
    w.doors = [((805, 402), (cave, (301, 602)))]
    k.hold(["right"], 2.4)
    assert w.game.ground is cave
    k._name({"name": "甲间"})
    w.doors = [((277, 602), (first, (765, 602)))]
    k.hold(["left"], 1.0)
    k.hold(["left"], 0.5)
    w.doors = [((821, 602), (cave, (701, 402)))]
    k.hold(["right"], 1.5)
    assert w.game.ground is cave and "甲间" in k.describe() and "画面一样" not in k.describe()
    assert not k._other({"place": "甲间"}).ok and not k._other({"place": "山下"}).ok
    assert not k._other({"place": "乙间", "exits": ["没有的地方"]}).ok and len(k.atlas.areas) == 2
    rep = k._other({"place": "乙间"})
    assert rep.ok and "乙间" in rep.text and "甲间" in rep.text and "山下" in rep.text
    assert "乙间" in k.describe() and "和 甲间（#2） 画面一样，是按走进来的出口认的" in k.describe() and "和 甲间（#2） 画面一样" in k._view({}).text
    w.doors = [((677, 402), (first, (765, 602)))]
    k.hold(["left"], 1.0)
    assert w.game.ground is first
    k.hold(["left"], 0.5)
    w.doors = [((821, 602), (cave, (701, 402))), ((805, 402), (cave, (301, 602)))]
    rep = k._travel({"place": "甲间"})
    assert rep.ok and "甲间" in k.describe() and math.dist(w.game.at, (301, 602)) < 100, (rep.text, w.game.at)


def test_an_exit_that_leads_elsewhere_than_the_last_time_is_told_once(play):
    """Real: the same exit led to one cave and then to another, and only the last was kept, without a word."""
    w, k = play
    first, second, third = w.game.ground, painting(1400, 1000, 9), painting(1400, 1000, 10)
    w.doors = [((805, 402), (second, (301, 602)))]
    k.hold(["right"], 2.8)
    assert "上次到的是" not in k.describe()
    w.doors = [((277, 602), (first, (765, 402)))]
    k.hold(["left"], 1.4)
    k.hold(["left"], 0.4)
    w.doors = [((805, 402), (third, (301, 602)))]
    k.hold(["right"], 2.0)
    assert w.game.ground is third
    told = k.describe()
    assert "这次到了 #3，上次到的是 #2" in told and "上次到的是" not in k.describe(), told


def test_a_place_that_is_worked_out_is_called_so(play, monkeypatch):
    w, k = play
    k.hold(["right"], 1.0)
    assert "推算" not in k.describe()
    x, y = w.game.view
    monkeypatch.setattr(w.game, "picture", lambda: w.game.ground[w.game.view[1] : w.game.view[1] + H, w.game.view[0] : w.game.view[0] + W].copy())
    k.hold(["right"], 0.5)
    assert w.game.view != (x, y) and "没看到人，是推算的" in k.describe()


def _seen(w: int, h: int) -> Area:
    """A place of which all has been seen, and nothing walked."""
    a = Area(1, "", np.full((h * STEP, w * STEP), 7, np.uint32), np.full((h * STEP, w * STEP), 9, np.uint8), (0, 0))
    return a


def test_he_takes_his_old_track_though_it_has_gaps_and_goes_round():
    """Real: 236 steps across a fence, he went 785; his old track beside it, with some gaps where trees had hidden him, was 380 long."""
    a, k = _seen(200, 120), Kit.__new__(Kit)
    a.trail = {(10, y) for y in range(20, 100)} | {(x, 100) for x in range(10, 90)} | {(90, y) for y in range(20, 101)}
    a.trail -= {(10, y) for y in range(50, 58)} | {(x, 100) for x in range(40, 50)}
    way = k._way(_Ground(a), middle((10, 20)), middle((90, 20)))
    assert (50, 100) in way and len(way) > 200
    a.trail -= {(x, 100) for x in range(15, 90)}  # nothing to go by there: then straight on
    assert len(k._way(_Ground(a), middle((10, 20)), middle((90, 20)))) < 100


def test_where_nothing_is_painted_is_no_ground():
    """Real: beside the path of a cave there was only black, and he felt his way along in there for 10 s."""
    a, k = _seen(120, 80), Kit.__new__(Kit)
    a.canvas[240:, 80:800] = 0  # the path goes round it
    way = k._way(_Ground(a), middle((5, 60)), middle((105, 60)))
    assert all(middle(c)[1] < 240 + STEP for c in way if 90 < middle(c)[0] < 790)  # along its edge at most
    a.canvas[:, 80:800] = 0  # but if there is nothing else, he tries
    assert k._way(_Ground(a), middle((5, 60)), middle((105, 60)))


def test_the_quick_search_keeps_to_what_a_step_costs():
    a, k = _seen(60, 60), Kit.__new__(Kit)
    a.blocked = {(30, y): 0.0 for y in range(10, 50)} | {(31, 50): 0.0}
    a.refused = {((29, 50), 90)}
    g = _Ground(a, [((29, 30), 90)], {(29, 40)}, 2)
    way = k._way(g, middle((20, 30)), middle((40, 30)))
    steps = [g.step(p, HEADS[q[0] - p[0], q[1] - p[1]]) for p, q in zip(way, way[1:])]
    assert None not in steps and not set(way) & set(a.blocked)
    assert g.step((29, 30), 90) is None and g.step((-20, 5), 270) is None


def in_at_the_edge(w: Window, k: Kit) -> np.ndarray:
    """He has been in two places, and comes back into the second one at its left edge, where the view stands still: there nothing tells who he
    is until he has walked a little. Returns that place."""
    first, second = w.game.ground, painting(1400, 1000, 9)
    k.hold(["right"], 1.0)
    k._name({"name": "山下"})
    w.doors = [((805, 402), (second, (45, 602)))]
    k.hold(["right"], 1.8)
    k.hold(["right"], 2.0)
    k._name({"name": "坟场"})
    k._mark({"name": "碑"})
    w.doors = [((21, 602), (first, (765, 402)))]
    k.hold(["left"], 4.0)
    assert w.game.ground is first
    k.hold(["left"], 0.5)
    w.doors = [((805, 402), (second, (45, 602)))]
    return second


def not_known_until(w: Window, k: Kit, monkeypatch, steps: int) -> None:
    """In the second place he is not made out before he has taken so many steps there."""
    second, look, been = painting(1400, 1000, 9), k.atlas.look, set()

    def looks(*a):
        out = look(*a)
        if w.game.ground.shape == second.shape:
            been.add(w.game.at)
            if len(been) <= steps:
                k.atlas.pos = None
        else:
            been.clear()
        return out

    monkeypatch.setattr(k.atlas, "look", looks)


def test_where_he_is_not_made_out_at_the_edge_he_takes_some_steps_first(play, monkeypatch):
    """Real: "没有走：程序不知道人在哪里", at the edge of a graveyard he had just come into, and the player had to hold an arrow for 1 s."""
    w, k = play
    second = in_at_the_edge(w, k)
    not_known_until(w, k, monkeypatch, 9)
    rep = k._travel({"place": "坟场"})
    assert rep.ok and w.game.ground is second and "先往右走了几步，好看出人在哪里" in rep.text and k.atlas.pos and not w.down, rep.text
    k.atlas.pos = None
    rep = k._travel({"place": "碑"})
    assert rep.ok, rep.text


def test_to_be_made_out_he_does_not_go_back_to_the_door(play, monkeypatch):
    """Real, 20261231-182438 action 376: out of a hole down to the left, and the same hole is left up to the left. He was sent down to the left, then up, and was
    back where he came from."""
    w, k = play
    second = in_at_the_edge(w, k)
    w.doors.append(((21, 602), (w.game.ground, (701, 402))))
    him, been = k.atlas._him, set()

    def not_seen(*a):  # so the atlas still waits to be told where he has come in
        if w.game.ground is second:
            been.add(w.game.at)
        return None if 0 < len(been) <= 9 else him(*a)

    monkeypatch.setattr(k.atlas, "_him", not_seen)
    monkeypatch.setattr(k.atlas, "_way_out", lambda: 270)
    rep = k._travel({"place": "坟场"})
    assert rep.ok and w.game.ground is second and "先往右走了几步，好看出人在哪里" in rep.text, rep.text


def test_if_these_steps_take_him_out_again_it_is_told(play, monkeypatch):
    """Real, the same: "到了 #293。……没走到：别的出口也不知道了", and he stood in #296."""
    w, k = play
    in_at_the_edge(w, k)
    first = w.game.ground
    w.doors.append(((101, 602), (first, (701, 402))))
    not_known_until(w, k, monkeypatch, 9)
    rep = k._travel({"place": "坟场"})
    assert not rep.ok and w.game.ground is first and "往右走了几步，却从 坟场（#2） 走到了 山下（#1）。停在 山下（#1），没走到" in rep.text and not w.down, rep.text


def test_who_is_never_made_out_does_not_run_about(play, monkeypatch):
    w, k = play
    second = in_at_the_edge(w, k)
    not_known_until(w, k, monkeypatch, 10_000)
    w.game.ground, w.game.at = second, (701, 602)
    k.win.capture()
    begin, here = w.t, w.game.at
    rep = k._travel({"place": "碑"})
    assert not rep.ok and "还是没看出人在哪里。没有走" in rep.text and w.t - begin < 6 and math.dist(here, w.game.at) < 400 and not w.down, rep.text


def test_he_does_not_look_for_himself_with_the_box_open(play, monkeypatch):
    w, k = play
    k.hold(["right"], 1.0)
    k._mark({"name": "树"})
    talks_from(w, monkeypatch, lambda: True)
    k.atlas.pos, pressed = None, []
    monkeypatch.setattr(w, "key_down", pressed.append)
    rep = k._travel({"place": "树"})
    assert not rep.ok and "对话框开着" in rep.text and not pressed, rep.text


def test_two_maps_become_one_on_the_way_and_the_old_names_still_work(play):
    """Real: travel_to went to and fro between two maps of one place and gave up."""
    w, k = play
    w.game.ground, w.game.walls = painting(2400, 1200, 4), np.zeros((1200, 2400), bool)
    k = Kit(w, None, None)
    k.win.capture()
    k.hold(["right"], 2.2)
    k._name({"name": "西边"})
    between, ground = painting(1400, 1000, 9), w.game.ground
    w.game.ground, w.game.at = between, (701, 498)
    k.hold(["right"], 1.0)
    w.game.ground, w.game.at = ground, (1901, 402)
    k.hold(["left"], 1.2)
    k._name({"name": "东边"})
    assert len(k.atlas.areas) == 3
    k.hold(["left"], 4.0)
    assert len(k.atlas.areas) == 2 and "是同一处，两张大地图已经并成一张" in k.describe() and "并成" not in k.describe()
    assert k._find("东边") is k._find("#3") is k._find("西边") is k.atlas.area and "并进来的有 #3、东边" in k._view({}).text
    assert k._travel({"place": "东边"}).ok


def test_beside_the_goal_he_goes_round_once_and_not_again_and_again(play):
    """Real: people stood before a stage, he was beside the place after 4 s and went round among them for 13 s more, 2094 px."""
    w, k = play
    zero, (x, y) = w.game.view, w.game.at
    k.hold(["right"], 2.0)
    k.hold(["left"], 2.0)
    goal = x + 320, y
    for dx, dy, a, b in ((0, 0, 40, 26), (-85, -45, 24, 12), (-80, 60, 20, 14), (30, -90, 26, 12), (95, 10, 14, 30), (20, 85, 28, 12)):
        w.game.walls[goal[1] + dy - b : goal[1] + dy + b, goal[0] + dx - a : goal[0] + dx + a] = True
    w.been = [w.game.at]
    rep = k._walk_on_map(on_map(k, w, goal, zero))
    far = sum(math.dist(a, b) for a, b in zip(w.been, w.been[1:]))
    assert rep.ok and "绕了一圈" in rep.text and math.dist(w.game.at, goal) <= 60 and far < 1000 and not w.down, (rep.text, far, w.game.at)
