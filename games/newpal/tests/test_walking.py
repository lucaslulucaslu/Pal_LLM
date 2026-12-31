"""Walking by the map, in a made-up game that takes keys."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from fake_newpal import H, Painted, W, painting
from test_dialogue import said

from games.newpal.atlas import cell
from games.newpal.kit import Kit

PACE = 0.035  # s for a step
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
