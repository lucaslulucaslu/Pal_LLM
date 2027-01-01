"""The maps, on a game whose paintings and whose hero's whereabouts are known."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from fake_newpal import H, Painted, W, figure, painting
from test_dialogue import said

from games.newpal import fight
from games.newpal.atlas import FEET, MANY, UNSEEN, Atlas, Prints, cell, colours, packed, prints
from games.newpal.kit import _pieces


def go(game: Painted, atlas: Atlas, way: str, n: int) -> None:
    for _ in range(n):
        game.walk(way)
        atlas.look(game.picture())


def off(game: Painted, atlas: Atlas, zero) -> float:
    """How far the map is from the truth. `zero`: where on the painting position (0, 0) of the map is."""
    return math.dist(atlas.pos, (game.at[0] - zero[0], game.at[1] - zero[1]))


def test_the_map_is_the_painting_and_he_is_where_he_is():
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    for way, n in (("right", 40), ("down", 30), ("left+up", 20), ("right", 30)):
        go(g, a, way, n)
        assert len(a.areas) == 1 and off(g, a, zero) <= 8, (way, a.pos, g.at)
    area = a.area
    x0, y0, x1, y1 = area.seen_box()
    seen = area.sure[area._part((x0, y0), x1 - x0, y1 - y0)] > 0
    truth = g.ground[y0 + zero[1] : y1 + zero[1], x0 + zero[0] : x1 + zero[0]]
    wrong = (colours(area.canvas[area._part((x0, y0), x1 - x0, y1 - y0)]) != truth).any(2) & seen
    assert seen.sum() > 600_000 and wrong.sum() < 3000  # he himself, where he stands


def test_he_is_found_where_the_view_stands_still():
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 30)
    go(g, a, "up", 40)  # to the upper edge of the painting: from there on he walks up the screen
    assert g.view[1] == 0 and g.at[1] < 200
    assert off(g, a, zero) <= 8
    go(g, a, "right", 80)  # and into the corner
    assert off(g, a, zero) <= 8


@pytest.mark.parametrize("farther", [8, 16])
def test_where_the_view_once_went_farther_he_is_still_followed_to_the_edge(monkeypatch, farther):
    """Real, 20261231-075620 t = 2559: in one visit the view had gone 8 px farther down the stairs, so it seemed not to be at the edge now, and he was said to be in
    the middle while he walked 144 px away from it. The same in a cave, 20261231-204501 t = 153, for a view that had been 1 px lower."""
    g, a, most = Painted(), Atlas(), [1600 + farther - W]
    g.ground, g.walls = painting(1600 + farther, 1200, 1), np.zeros((1200, 1600 + farther), bool)
    monkeypatch.setattr(Painted, "view", property(lambda s: (min(max(0, s.at[0] - FEET[0]), most[0]), min(max(0, s.at[1] - FEET[1]), 1200 - H))))
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 140)
    go(g, a, "left", 190)
    assert a.area.seen_box()[2] - a.area.seen_box()[0] + 2 == 1600 + farther
    most[0] = 1600 - W
    go(g, a, "right", 175)
    assert g.view[0] == most[0] and g.at[0] - g.view[0] > FEET[0]
    for i in range(20):
        go(g, a, "right" if i < 10 else "up", 1)
        assert off(g, a, zero) == 0 and a._unseen == 0, (i, a.pos, g.at)


def test_another_place_and_back():
    g, a = Painted(), Atlas()
    first, zero = g.ground, g.view
    a.look(g.picture())
    go(g, a, "right", 40)
    door = g.at
    a.look(np.zeros((H, W, 3), np.uint8))
    g.ground, g.at = painting(1400, 1000, 9), (701, 498)
    for _ in range(3):
        a.look(g.picture())
    go(g, a, "down", 12)
    assert len(a.areas) == 2 and a.area.id == 2
    a.look(np.zeros((H, W, 3), np.uint8))
    g.ground, g.at = first, door
    a.look(g.picture())
    assert a.area.id == 1 and off(g, a, zero) <= 8
    assert [i for i, _ in a.areas[1].exits.values()] == [2] and [i for i, _ in a.areas[2].exits.values()] == [1]


def test_a_room_as_large_as_the_screen():
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 40)  # what he looks like is known from here
    a.look(np.zeros((H, W, 3), np.uint8))
    g.ground, g.at = painting(W, H, 5), (301, 298)
    a.look(g.picture())
    go(g, a, "left", 10)
    assert len(a.areas) == 2 and a.pos == g.at


@pytest.mark.parametrize("size", [(1400, 1000), (W, H)])
def test_the_way_back_is_where_he_came_in_and_not_where_the_place_became_known(size):
    """Real: he came over a bridge and stood at the head of it, 190 px from there the place became known, and that was noted as the way back.
    Another time he had a look at the menu first, and stood at the next door by then: `travel_to` took him in there."""
    g, a = Painted(), Atlas()
    first = g.ground
    a.look(g.picture())
    go(g, a, "right", 40)
    door = a.pos
    g.ground, g.at = painting(*size, 9), (size[0] - 60, 410)
    a.look(g.picture())
    for i in range(20):  # the menu
        a.look(painting(W, H, 50 + i % 2))
    came = g.at
    a.look(g.picture())
    for way in ("up", "left"):
        g.at = {"up": (g.at[0], g.at[1] - 8), "left": (g.at[0] - 8, g.at[1])}[way]
        a.look(g.picture())
    go(g, a, "left+up", 20)
    assert len(a.areas) == 2 and a.area.id == 2 and g.ground is not first
    zero = g.at[0] - a.pos[0], g.at[1] - a.pos[1]
    came = came[0] - zero[0], came[1] - zero[1]
    ((c, (to, q)),) = a.areas[1].exits.items()
    assert to == 2 and c == cell(door) and math.dist(q, came) <= 8, (q, came)
    assert list(a.area.exits) == [cell(q)] and {cell(came), cell(a.pos)} <= a.area.trail


def test_a_picture_that_stands_still_is_no_place():
    a = Atlas()
    f = painting(W, H, 7)
    for i in range(12):
        shown = f.copy()
        shown[100:180, 200 + i * 4 : 260 + i * 4] = 255  # somebody in a fight
        a.look(shown)
    assert not a.areas


def test_people_who_walk_by_do_not_stay_on_the_map():
    g, a = Painted(), Atlas()
    look = Painted(3).him[0]
    a.look(g.picture())
    go(g, a, "right", 10)
    zero = g.view[0] - a.view[0], g.view[1] - a.view[1]  # where on the painting the map begins
    go(g, a, "left", 10)
    for i in range(60):
        g.others = [((420 + 6 * i, 520), look)]
        go(g, a, "right" if i % 2 else "left", 1)
    g.others = []
    for _ in range(6):
        go(g, a, "right", 1)
    s = a.area._part((0, 0))
    truth = g.ground[zero[1] : zero[1] + H, zero[0] : zero[0] + W]
    assert ((colours(a.area.canvas[s]) != truth).any(2) & (a.area.sure[s] > 0)).sum() < 4000


def test_kept_and_read_again(tmp_path):
    g, a = Painted(), Atlas(tmp_path)
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 40)
    a.area.name, a.area.marks["门"], a.area.missed[(3, 4)], a.area.dim = "山洞", a.pos, 1, {(5, 6)}
    a.save()
    b = Atlas(tmp_path)
    b.look(g.picture())
    assert b.area.name == "山洞" and b.area.marks == a.area.marks and off(g, b, zero) <= 8
    assert b.area.trail == a.area.trail and b.area.missed == {(3, 4): 1} and b.area.dim == {(5, 6)}


def test_a_fight_that_shakes_is_no_place():
    a = Atlas()
    f = painting(W, H, 7)
    for i in range(20):
        a.look(np.roll(f, ((i % 3 - 1) * 8, (i % 5 - 2) * 8), (0, 1)))
    assert not a.areas


def test_the_games_own_button_in_the_corner_is_no_part_of_the_place():
    g, a = Painted(), Atlas()
    zero = g.view

    def look():
        f = g.picture().copy()
        f[2:46, 606:] = (201, 99, 7)
        a.look(f)

    look()
    for way in ["right"] * 25 + ["down"] * 25 + ["left"] * 25:
        g.walk(way)
        look()
    assert len(a.areas) == 1 and off(g, a, zero) <= 8
    seen = a.area.sure > 0
    assert seen.sum() > 400_000 and not ((colours(a.area.canvas) == (201, 99, 7)).all(2) & seen).any()


def test_a_box_with_a_pattern_over_him_is_not_learned_as_him():
    """Real: the border of the box over the chest was taken for a part of him; in the next fight the same border was "he", twice."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 30)
    band = np.tile(np.random.default_rng(3).integers(60, 250, (16, 24, 3), np.uint8), (30, 27, 1))[:H, :W]
    x, y = a.pos[0] - a.view[0], a.pos[1] - a.view[1]
    f = g.picture().copy()
    f[y - 68 : y + 2, x - 22 : x + 22] = band[y - 68 : y + 2, x - 22 : x + 22]  # as large as he is, just where he stands
    f[20:60, 40:300] = band[20:60, 40:300]  # and the rest of the box
    a.look(f)
    a.look(np.zeros((H, W, 3), np.uint8))
    for left in (0, 48, 120):
        fight = painting(W, H, 77).copy()
        fight[200:270, 100 + left : 144 + left] = band[y - 68 : y + 2, x - 22 : x + 22]
        a.look(fight)
        assert len(a.areas) == 1 and a.pos is None or not a.sure


def test_a_fight_that_got_onto_the_map_leaves_it_again():
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 30)
    fight = a._found(*_prints(painting(W, H, 78)))
    assert a.look(painting(W, H, 78)) and a.area is fight
    a.area.trail = {(3, 3)}
    a.look(np.zeros((H, W, 3), np.uint8))
    assert len(a.areas) == 1 and not a.look(painting(W, H, 78))


def _prints(f):
    return packed(f), *prints(packed(f))


def test_a_way_out_behind_a_wall_is_found_too():
    """Real: the last pictures before the next cave showed him not at all, and the way out was forgotten."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 40)
    seen = a.pos
    for _ in range(3):  # he goes on behind the wall
        f = g.picture().copy()
        x, y = a.pos[0] - a.view[0] if a.pos else FEET[0], a.pos[1] - a.view[1] if a.pos else FEET[1]
        x0, y0 = g.view
        f[y - 90 : y + 12, x - 40 : x + 40] = g.ground[y0 + y - 90 : y0 + y + 12, x0 + x - 40 : x0 + x + 40]
        a.look(f)
    assert a.pos == seen and a.sure
    a.look(np.zeros((H, W, 3), np.uint8))
    first = a._left[0]
    g.ground, g.at = painting(1400, 1000, 9), (701, 498)
    for _ in range(8):
        go(g, a, "right", 1)
    assert a.area is not first and list(first.exits) == [cell(seen)] and first.heads[cell(seen)] == 90


@pytest.mark.parametrize(("seconds", "kept"), [(0.35, True), (0.05, False)])
def test_a_way_out_is_kept_though_a_look_came_late(seconds, kept):
    """Real: 102 px between two looks 0.34 s apart, then out: it was taken for a jump, and travel_to did not know the way back. But
    a story that puts him somewhere else at once has not made him walk."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 40)
    now = 10.0
    a.look(g.picture(), None, now)
    g.at = g.at[0] + 72, g.at[1] + 72
    for _ in range(2):
        now += seconds
        g.walk("down")
        a.look(g.picture(), None, now)
        if kept:
            break  # out at once
    if not kept:
        assert len(a._steps) == 2  # only since the jump
        return
    first = a.area
    a.look(np.zeros((H, W, 3), np.uint8), None, now + 0.05)
    g.ground, g.at = painting(1400, 1000, 9), (701, 498)
    go(g, a, "right", 8)
    assert a.area is not first and [i for i, _ in first.exits.values()] == [a.area.id]


@pytest.mark.parametrize(("seconds", "kept"), [(0.3, True), (1.5, False)])
def test_who_goes_out_while_nobody_looks_leaves_no_exit(seconds, kept):
    """Real: the mouse button was held for 1.5 s. He went to the right and out, but the exit was noted where he had stood before, to the
    left, as he had come there; `travel_to` went that way, into another room."""
    g, a, now = Painted(), Atlas(), 10.0
    a.look(g.picture(), None, now)
    for _ in range(40):
        now += 0.05
        g.walk("left")
        a.look(g.picture(), None, now)
    first, at = a.area, a.pos
    now += 60
    a.look(g.picture(), None, now)  # the player has been thinking; nothing has moved
    leave(a, g, now + seconds - 0.05)
    assert a.area is not first and list(first.exits) == ([cell(at)] if kept else [])


def test_a_little_new_ground_is_put_in_without_sorting_all_that_is_known():
    """Real: 0.15 s for each picture with new ground, with 226 000 prints of 75 places."""
    r, p = np.random.default_rng(1), Prints()
    k, x, y = r.integers(0, 2**32, 230_000), r.integers(0, 2000, 230_000), r.integers(0, 2000, 230_000)
    p.add(k, 1, x, y)
    p._merge()
    t = time.perf_counter()
    np.unique(p._all, axis=0)
    whole, t = time.perf_counter() - t, time.perf_counter()
    for i in range(5):
        p.add(np.append(k[i : i + 20], 7 + i), 1, np.append(x[i : i + 20], 3), np.append(y[i : i + 20], 4))  # 20 known, one new
        p._merge()
    assert (time.perf_counter() - t) / 5 < whole / 3
    assert len(p._all) == 230_005 and (np.diff(p._all[:, 0]) >= 0).all() and len(np.unique(p._all, axis=0)) == 230_005


def test_a_fight_before_he_is_seen_behind_an_exit_does_not_lose_it():
    """Real: from the shore to the mountain path; he was not made out there before the first fight began, and no exit was noted."""
    g, a = Painted(), Atlas()
    first, second = g.ground, painting(1400, 1000, 9)
    a.look(g.picture())
    go(g, a, "right", 40)
    door = g.at
    g.ground, g.at = second, (701, 498)
    go(g, a, "down", 12)  # known from before
    for one in a.areas.values():
        one.exits, one.heads, one.back = {}, {}, set()
    g.ground, g.at = first, (door[0] - 160, door[1])
    go(g, a, "right", 20)
    for one in a.areas.values():
        one.exits, one.heads, one.back = {}, {}, set()
    g.ground, g.at = second, (701, 498)
    a.look(hidden(g))
    assert a.area.id == 2 and a.pos is None and not a.areas[1].exits
    a.look(painting(W, H, 77))  # the fight
    a.look(hidden(g))
    go(g, a, "right", 3)
    assert [i for i, _ in a.areas[1].exits.values()] == [2] and [i for i, _ in a.areas[2].exits.values()] == [1]


def hidden(game: Painted) -> np.ndarray:
    """What is to be seen when he is behind a tree."""
    x, y = game.view
    return game.ground[y : y + H, x : x + W].copy()


def test_behind_a_tree_he_goes_on_with_the_view():
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 30)
    trodden = len(a.area.trail)
    for _ in range(15):
        g.walk("right")
        a.look(hidden(g))
        assert off(g, a, zero) <= 8
    assert len(a.area.trail) == trodden  # not before he has been seen again
    go(g, a, "right", 2)
    assert off(g, a, zero) <= 8 and len(a.area.trail) >= trodden + 16


@pytest.mark.parametrize("key", [90, None])
def test_where_a_wall_hid_him_his_track_goes_on(key):
    """Real, 20261231-214535 t = 1874 to 1900: behind the walls of a palace he came out of sight and was seen again some 40 px from where he was reckoned to
    be, so nothing was noted of the steps between. His track was in three pieces, and a day later, 20270101-071246 t = 1475, `travel_to` took the
    gap for no better than the wall beside him. If no key sends him it may be a film, and nobody knows where he was."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 30)
    go(g, a, "up", 40)
    assert g.view[1] == 0
    for i in range(15):  # along a slanted wall, at the upper edge, where the view does not go down with him
        g.walk("right+down" if i % 4 == 3 else "right")
        a.look(hidden(g), None, 0.05 * i, key)
    for i in range(3):
        g.walk("right")
        a.look(g.picture(), None, 0.75 + 0.05 * i, key)
    assert a._unseen == 0 and cell(a.pos) in a.area.trail
    assert len(set(_pieces(a.area).values())) == (1 if key else 2) and bool(a.area.dim) == bool(key)


@pytest.mark.parametrize("way", ["up", "down", "right"])
def test_somebody_else_who_leads_is_known_from_the_first_steps(way):
    """Real: 林月如 went on alone. Where nobody was made out she was painted on the map, step by step, and what was left of her there
    kept the program from ever learning what she looks like: "cannot see where he is" for 40 s."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    for w, n in (("right", 40), ("down", 25), ("up", 25)):
        go(g, a, w, n)
    a.look(np.zeros((H, W, 3), np.uint8))  # the story shows other places
    a._left, g.him = None, figure(777)
    ground = a.area is None and a.areas[1].canvas.copy()
    for _ in range(15):
        g.step += 1  # she stands and breathes
        a.look(g.picture())
    for i in range(12):
        go(g, a, way, 1)
        assert off(g, a, zero) <= 8, (i, a.pos)
    assert a.areas[1].canvas.shape != ground.shape or (a.areas[1].canvas != ground).mean() < 0.01


def leave(atlas: Atlas, game: Painted, now: float) -> None:
    """Out of this place, and a few steps into another one."""
    atlas.look(np.zeros((H, W, 3), np.uint8), None, now + 0.05)
    game.ground, game.at = painting(1400, 1000, 9), (701, 498)
    for i in range(8):
        game.walk("right")
        atlas.look(game.picture(), None, now + 0.6 + 0.05 * i)


@pytest.mark.parametrize(("keys", "kept"), [(90, True), (45, True), (None, False), (270, False)])
def test_who_walks_out_long_unseen_has_walked_out_if_the_keys_say_so(keys, kept):
    """Real: behind a rock to the way out, 17 looks without seeing him. In a film the view goes on alone like that: no key is down
    then, or one that would send him another way."""
    g, a, now = Painted(), Atlas(), 0.0
    a.look(g.picture(), None, now)
    for i in range(48):
        now += 0.05
        g.walk("right")
        a.look(g.picture() if i < 30 else hidden(g), None, now, keys)
    assert a._unseen > UNSEEN
    first, at = a.area, a.pos
    leave(a, g, now)
    assert a.area is not first and list(first.exits) == ([cell(at)] if kept else [])
    assert not kept or first.heads[cell(at)] == 90


@pytest.mark.parametrize(("keys", "steps", "kept"), [(0, 14, True), (0, 5, True), (None, 14, False), (180, 14, True)])
def test_who_slides_along_behind_a_wall_at_the_edge_has_gone_the_way_of_the_key(keys, steps, kept):
    """Real: up behind a wall and out, along the upper edge of the painting, so the view only went to the right, 90 degrees from the key: no
    exit was noted, 12 looks after he had last been seen. After fewer it would have been noted beside the door, and to the right."""
    g, a, now = Painted(), Atlas(), 0.0
    a.look(g.picture(), None, now)
    for way, head, n in (("right", 90, 30), ("left", 270, 15), ("up" if keys != 180 else "down", keys or 0, 90)):
        for _ in range(n):
            now += 0.05
            g.walk(way)
            a.look(g.picture(), None, now, head)
    edge, seen = a.view[1], a.pos
    for _ in range(steps):
        now += 0.05
        g.walk("right")
        a.look(hidden(g), None, now, keys)
    first = a.area
    assert a.view[1] == edge and a._unseen == steps
    leave(a, g, now)
    assert a.area is not first and first.heads == ({cell(seen): keys} if kept else {})


@pytest.mark.parametrize(("keys", "until", "kept"), [(90, 0.0, True), (None, 0.0, False), (90, 2.0, False)])
def test_out_after_a_single_look_the_keys_tell_which_way(keys, until, kept):
    """Real: back from the menu and out within half a second; he was seen once, so nobody knew which way he had gone, and
    travel_to not how to get there. `until`: how long the key has been up when he is gone."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 40)
    a._steps, a._left = [], None  # nothing is known of how he came here
    g.walk("right")
    a.look(g.picture(), None, 10.0, keys)
    first, at = a.area, a.pos
    leave(a, g, 10.0 + until)
    assert at and a.area is not first and first.heads == ({cell(at): 90} if kept else {})


def test_who_stands_while_a_key_is_down_has_not_walked_out():
    """A story that holds him and then shows another place."""
    g, a, now = Painted(), Atlas(), 0.0
    a.look(g.picture())
    go(g, a, "right", 40)
    for _ in range(12):
        now += 0.05
        g.step += 1
        a.look(g.picture(), None, now, 90)
    first = a.area
    leave(a, g, now)
    assert a.area is not first and not first.exits


def large(seed: int) -> list[np.ndarray]:
    """As in the caves, where they are drawn 1.5 times as large."""
    return [np.repeat(np.repeat(look, 3, 0), 3, 1)[::2, ::2] for look in figure(seed)]


def test_he_is_followed_across_the_screen_though_he_has_never_looked_like_that():
    """Real: on a bridge at the edge of the painting he was said to be 100 px from where he stood, and no way led on from there."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 20)
    go(g, a, "left+up", 25)
    go(g, a, "up", 20)
    assert g.view[1] == 0 and off(g, a, zero) <= 8
    g.him = large(555)
    for way, n in (("right", 6), ("down", 5), ("left", 8)):
        for _ in range(n):
            for _ in range(3):  # looks are 0.1 s apart
                g.walk(way)
            before = a.view
            a.look(g.picture())
            assert a.pos and off(g, a, zero) <= 16, (way, a.pos, before)


def little(seed: int) -> list[np.ndarray]:
    """As on the roofs at night, where they are drawn 49 px high."""
    return [look[np.arange(49) * 70 // 49][:, np.arange(20) * 28 // 20] for look in figure(seed)]


def with_her(game: Painted, atlas: Atlas, way: str, n: int, aside: tuple[int, int], look: list[np.ndarray]) -> None:
    """The same as `go`, and somebody walks beside him."""
    for i in range(n):
        game.walk(way)
        game.others = [((game.at[0] + aside[0], game.at[1] + aside[1]), look[i % 4])]
        atlas.look(game.picture())


def test_where_people_are_drawn_small_he_is_seen_too(tmp_path):
    """Real: on the roofs at night, 49 px high, two stood in plain sight for 100 s, and "not seen, reckoned" was all that was said; the place
    given was up to 170 px off, and another one each time they came back to the same spot."""
    g, a = Painted(), Atlas(tmp_path)
    zero, her = g.view, little(888)
    g.him = little(555)
    a.look(g.picture())
    with_her(g, a, "right", 45, (-32, 0), her)
    with_her(g, a, "left", 20, (32, 0), her)
    assert a.area.scale < 1
    a.save()
    assert Atlas(tmp_path).areas[1].scale < 1
    with_her(g, a, "up", 30, (32, 16), her)
    assert g.view[1] == 0 and g.at[1] < 200  # the view stands still, up and down
    a._maybe, a.looks = {}, type(a.looks)()  # nobody has looked like that yet
    for way, aside in (("right", (-32, 0)), ("down", (0, -32)), ("left", (32, 0))):
        for _ in range(5):
            with_her(g, a, way, 1, aside, her)
            assert a._unseen == 0 and off(g, a, zero) <= 8, (way, a.pos, g.at)


def test_people_as_large_as_everywhere_are_not_taken_for_small_ones():
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 40)
    assert a.area.small < 0 and a.area.scale == 1


def test_of_two_beside_each_other_he_is_the_one_where_the_view_keeps_him():
    """Real: at the upper edge of the roofs, 32 px apart: both were as large as he, so neither was taken for him."""
    g, a = Painted(), Atlas()
    zero, her = g.view, large(888)
    a.look(g.picture())
    for way, n in (("right", 60), ("left", 20), ("up", 25)):
        go(g, a, way, n)
    assert g.view[1] == 0 and a._holds(0, a.view)
    g.him = large(555)
    for _ in range(8):
        with_her(g, a, "down", 1, (64, 0), her)
        a._maybe, a.looks = {}, type(a.looks)()  # he has never looked like that
        assert a._unseen == 0 and off(g, a, zero) <= 16, (a.pos, g.at)


def test_of_two_who_stand_he_is_the_one_who_was_seen_there():
    """Real: they stood side by side at the right edge of the roofs, his place was right, and still it was "reckoned"."""
    g, a = Painted(), Atlas()
    zero, her = g.view, large(888)
    a.look(g.picture())
    for way, n in (("left", 45), ("down", 50), ("right", 160)):  # the painting is known from edge to edge
        go(g, a, way, n)
    go(g, a, "up", 10)
    assert g.view[0] == 1600 - W and a._unseen == 0
    a.looks = type(a.looks)()
    g.him = large(555)
    g.others = [((g.at[0] - 64, g.at[1]), her[0])]
    a.look(g.picture())  # he has turned round
    for i in range(3):
        g.others = [*g.others[:1], ((g.view[0] + 60 + 8 * i, g.view[1] + 100), her[0])]  # far off somebody walks
        a.look(g.picture())
        assert a._unseen == 0 and off(g, a, zero) <= 8, (i, a.pos, g.at)


def test_who_walks_with_him_is_not_he_while_a_foe_runs_into_him():
    """Real: a thief on the roof stood over him, both together 65 px high, and his companion, 40 px beside them, was said to be him."""
    g, a = Painted(), Atlas()
    zero, her, thief = g.view, little(888), little(999)
    g.him = little(555)
    a.look(g.picture())
    for way, n, aside in (("left", 45, 32), ("down", 50, 32), ("right", 175, -32), ("up", 10, -32)):
        with_her(g, a, way, n, (aside, 0), her)
    assert a.area.scale < 1 and g.view[0] == 1600 - W and a._held == (False, True) and a._unseen == 0
    a._maybe, a.looks = {}, type(a.looks)()  # nobody has looked like that yet
    for i in range(4):
        g.walk("up")
        x, y = g.at
        g.others = [((x - 48 + 2 * i, y), her[i]), ((x + 6, y + 16), thief[i])]
        a.look(g.picture())
        assert a._unseen == i + 1 and off(g, a, zero) <= 8, (i, a.pos, g.at)
    for i in range(4):  # the thief has gone by
        with_her(g, a, "up", 1, (-40, 16), her)
    assert a._unseen == 0 and off(g, a, zero) <= 8


@pytest.mark.parametrize("slid", [False, True])
def test_back_from_the_menu_he_is_where_he_was_if_the_view_is(slid):
    """Real: at the right edge of the roofs, after saving: he was not made out, and the first look did not say where he is."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    for way, n in (("left", 45), ("down", 50), ("right", 175), ("up", 10)):
        go(g, a, way, n)
    before = a.pos
    assert before and a.pos[0] - a.view[0] > FEET[0] + 100
    a.look(np.zeros((H, W, 3), np.uint8))
    assert not a.sure
    if slid:  # the story has put him elsewhere
        g.at = g.at[0], g.at[1] - 80
    a.look(hidden(g))
    assert a.sure and a.pos == (None if slid else before) and a._unseen == 1
    f = hidden(g)
    f[100:130, 60:90] = 255  # something far off has changed
    a.look(f)  # and the looks after it do not reckon from where he was before
    assert a.pos == (None if slid else before)
    a.look(g.picture())
    assert a._unseen == 0 and a.pos == (before[0], before[1] - 80 * slid)


def test_from_the_side_he_is_not_taken_for_who_comes_to_a_halt_beside_him():
    """Real: at the right edge of the roofs she turned to the left, 12 px wide, and her companion, 32 px to the right, was taken for her. Then
    both stood, 3 to 11 px apart, that counted as one thing too large for a person, and nobody was seen for as long as they stood."""
    g, a, now = Painted(), Atlas(), 10.0
    zero, her = g.view, little(888)
    g.him = little(555)
    a.look(g.picture())
    for way, n, aside in (("left", 45, 32), ("down", 50, 32), ("right", 175, -32), ("up", 10, -32)):
        with_her(g, a, way, n, (aside, 0), her)
    assert a.area.scale < 1 and g.view[0] == 1600 - W and a._held == (False, True) and a._unseen == 0
    a._maybe, a.looks = {}, type(a.looks)()  # nobody has looked like that yet
    a.look(g.picture(), None, now, 270)  # the key is down a moment before she goes
    g.him = [look[:, np.arange(15) * 20 // 15] for look in little(777)]
    for i in range(4):
        now += 0.1
        g.walk("left")
        g.others = [((g.at[0] + 48 - 8 * i, g.at[1]), her[i])]
        a.look(g.picture(), None, now, 270)
        assert a._unseen == 0 and off(g, a, zero) <= 8, (i, a.pos, g.at)
    g.him = little(666)  # she turns round, with 4 px between the two
    for i in range(3):
        g.others = [*g.others[:1], ((g.view[0] + 60 + 8 * i, g.view[1] + 100), her[0])]  # far off somebody walks
        a.look(g.picture(), None, now + 1 + i)
        assert a._unseen == 0 and off(g, a, zero) <= 8, (i, a.pos, g.at)
    a.look(np.zeros((H, W, 3), np.uint8))  # the menu
    a.look(g.picture(), None, now + 9)
    assert a._unseen == 0 and off(g, a, zero) <= 8


def test_who_does_not_go_with_the_view_does_not_hide_him():
    """Real: at the upper edge of a place where they are drawn small he walked along and down, and she 40 px behind him. Both were as large as
    he, so neither was taken for him, and he was said to be up to 112 px higher than he was."""
    g, a = Painted(), Atlas()
    zero, her = g.view, little(888)
    g.him = little(555)
    a.look(g.picture())
    for way, n, aside in (("right", 45, -32), ("left", 40, 32), ("up", 40, 32)):
        with_her(g, a, way, n, (aside, 0), her)
    assert a.area.scale < 1 and g.view[1] == 0 and g.at[1] < 150 and a._unseen == 0
    g.him = little(777)
    with_her(g, a, "left", 1, (40, 8), her)
    for _ in range(12):
        a._maybe, a.looks = {}, type(a.looks)()  # nobody has looked like that yet
        with_her(g, a, "left+down", 1, (40, 8), her)
        assert g.view[1] == 0 and a._unseen == 0 and off(g, a, zero) <= 8, (a.pos, g.at)


def in_the_sun(game: Painted) -> np.ndarray:
    """What is to be seen where people throw a shadow, to the lower right: it takes 8 of 32 steps from each colour of the ground."""
    f, (vx, vy) = hidden(game), game.view
    ys, xs = np.mgrid[:H, :W]
    everybody = [*game.others, (game.at, game.him[game.step % 4])]
    for (x, y), _ in everybody:
        s = ((xs - x + vx - 18) / 22) ** 2 + ((ys - y + vy - 2) / 5) ** 2 < 1
        f[s] = (np.maximum(f[s] >> 3, 8) - 8) << 3
    for (x, y), look in everybody:
        game._draw(f, (x - vx, y - vy), look)
    return f


def test_a_shadow_and_who_stands_close_do_not_move_him():
    """Real: how far his shadow reaches was learned while a companion stood close to him, and 26 px off. So he was not known at the upper edge of a
    place, though in plain sight, and was said to go on up, 40 px, along a wall that let him go to the right only."""
    g, a = Painted(), Atlas()
    zero, her = g.view, figure(888)
    a.look(in_the_sun(g))

    def walk(way: str, aside: int) -> None:
        g.walk(way)
        g.others = [((g.at[0] + aside, g.at[1]), her[g.step % 4])]
        a.look(in_the_sun(g))

    for way, n in (("right", 45), ("left", 20), ("up", 40)):
        for _ in range(n):
            walk(way, 32)
    assert g.view[1] == 0 and g.at[1] < 150 and a.area.scale == 1 and a._held[0]
    g.him = figure(555)
    for i in range(6):
        a._maybe, a.looks = {}, type(a.looks)()  # nobody has looked like that yet
        walk("down", 72)
        assert a._unseen == 0 and off(g, a, zero) <= 8, (i, a.pos, g.at)


def on_the_roofs() -> tuple[Painted, Atlas, tuple, list[np.ndarray]]:
    """Two who are drawn small, at the right edge of a place that is known from edge to edge; nobody has looked like that yet."""
    g, a = Painted(), Atlas()
    zero, her = g.view, little(888)
    g.him = little(555)
    a.look(g.picture())
    for way, n, aside in (("left", 45, 32), ("down", 50, 32), ("right", 175, -32), ("up", 30, -32)):
        with_her(g, a, way, n, (aside, 0), her)
    assert a.area.scale < 1 and g.view[0] == 1600 - W and a._held == (False, True) and a._unseen == 0
    a._maybe, a.looks = {}, type(a.looks)()
    g.him = little(777)
    return g, a, zero, her


def test_with_the_mouse_he_is_followed_as_far_as_with_the_keys():
    """Real: 64 px between two looks 0.3 s apart, by the mouse, were too far for him. His place stayed 130 px off for 7 s, and both of them were
    painted on the map where they stood."""
    g, a, zero, her = on_the_roofs()
    now = 10.0
    a.look(g.picture(), None, now)
    for i in range(3):
        now += 0.3
        for _ in range(7):
            g.walk("left+down")
        g.others = [((g.at[0] + 32, g.at[1] - 16), her[i])]
        a.look(g.picture(), None, now)
        assert a._unseen == 0 and off(g, a, zero) <= 8, (i, a.pos, g.at)


def test_where_he_was_only_reckoned_to_be_he_need_not_have_got_to():
    """Real: left and down along a wall he only went down; a moment later he was in plain sight 16 px to the right of where he was reckoned to be, and
    not believed, as the keys do not send him there."""
    g, a, zero, her = on_the_roofs()
    a._told = 225, 10.0  # the keys were down in the picture before as well
    for _ in range(3):
        g.walk("down")
    g.others = [((g.at[0] + 40, g.at[1] - 16), her[0])]
    a.look(hidden(g), None, 10.1, 225)
    assert a._unseen == 1 and off(g, a, zero) == 24, (a._unseen, a.pos, g.at, zero)
    for i in range(3):
        g.step += 1
        a.look(g.picture(), None, 10.2 + 0.1 * i, 225)
        assert a._unseen == 0 and off(g, a, zero) <= 8, (i, a.pos, g.at)


def test_who_is_known_to_lead_goes_before_who_only_looks_more_like_him(monkeypatch):
    """Real: 10 prints of a companion, 8 of his own, and for 7 s she was said to be him."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 20)
    (x, y), at = a.pos, a.view
    his, hers = list(range(11, 19)), list(range(10))
    monkeypatch.setattr(a, "_people", lambda _: [(10, (x + 24, y), hers), (8, (x, y), his)])
    monkeypatch.setattr(a, "_stands_out", lambda *_: True)
    a._last, a._held, a._whose, a._now, a._when = (a._last[0], at), (False, False), dict.fromkeys(his, 1), 1.0, 0.8
    assert a._him(a._last[0], at, (x + 8, y)) == (x, y)
    a._whose = {}
    assert a._him(a._last[0], at, (x + 8, y)) == (x + 24, y)


def test_who_turns_round_where_he_stands_is_still_he(monkeypatch):
    """Real, 20261230-223912 t = 939.9: he turned round, 30 of his prints were new and 7 known as a companion's. All became that one's, and he was
    "not seen" for as long as he stood there, in plain sight."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 20)
    p, at = a.pos, a.view
    monkeypatch.setattr(a, "_stands_out", lambda *_: True)
    now = list(range(38))
    monkeypatch.setattr(a, "_people", lambda _: [(len(now), p, now)])
    a._last, a._last_seen, a._unseen, a._held = (a._last[0], at), p, 0, (False, False)
    a._whose = {0: 1, 1: 1} | dict.fromkeys(range(2, 8), -1)
    assert a._him(a._last[0], at, p) == p
    a._whose[8] = -1
    for _ in range(3):
        assert a._him(a._last[0], at, p) == p and a._whose.get(20, 0) == 0, "what is new is not the companion's"
    now[:] = range(100, 138)  # somebody else has got there
    a._whose |= dict.fromkeys(range(100, 110), -1)
    assert a._him(a._last[0], at, p) is None and a._whose[120] == -1


def test_out_of_hiding_the_view_tells_where_he_is():
    """Real: hidden at the edge he was kept where he had vanished, and as the view slid on, that far from him all the way."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    go(g, a, "up", 40)
    assert g.view[1] == 0 and g.at[1] < 200
    for _ in range(25):
        g.walk("down")
        a.look(hidden(g))
    assert g.view[1] > 0 and off(g, a, zero) <= 8


def test_under_a_bridge_at_the_edge_the_keys_tell_how_far_he_goes_across():
    """Real: right and up at the right edge, under a bridge: only up showed, and he came out 144 px from where he was said to be, was
    not known again, and what he had walked broke off at the bridge."""
    g, a, now = Painted(), Atlas(), 0.0
    zero = g.view
    a.look(g.picture(), None, now)
    for way, n in (("left", 45), ("down", 50), ("right", 145)):  # the painting is known from edge to edge
        go(g, a, way, n)
    assert 0 < g.view[0] < 1600 - W and off(g, a, zero) <= 8
    trodden = len(a.area.trail)
    for _ in range(30):
        now += 0.05
        g.walk("right+up")
        a.look(hidden(g), None, now, 45)
        assert off(g, a, zero) <= 16, (a.pos, g.at)
    assert g.view[0] == 1600 - W and g.at[0] - g.view[0] > FEET[0] + 100
    for _ in range(3):
        now += 0.05
        g.walk("up")
        a.look(g.picture(), None, now, 0)
    assert a._unseen == 0 and off(g, a, zero) <= 8 and len(a.area.trail) >= trodden + 28


@pytest.mark.parametrize(("keys", "across"), [(45, 80), (90, 0), (0, 0), (None, 0)])
def test_only_two_keys_tell_how_far_he_goes_across(keys, across):
    """Real: with only left down he slid up along a wall at the edge, and was taken for 24 px farther to the left than he was."""
    g, a, now = Painted(), Atlas(), 0.0
    a.look(g.picture(), None, now)
    for way, n in (("left", 45), ("down", 50), ("right", 157)):
        go(g, a, way, n)
    before = a.pos
    assert g.view[0] == 1600 - W
    a.look(g.picture(), None, now, keys)
    for _ in range(10):
        now += 0.05
        g.walk("up")
        a.look(hidden(g), None, now, keys)
    assert a.pos == (before[0] + across, before[1] - 80)


def test_a_wall_that_keeps_him_out_of_sight_does_not_send_him_across():
    """Along a wall the view goes up only as well, though two keys are down, and he stays where it keeps him."""
    g, a, now = Painted(), Atlas(), 0.0
    zero = g.view
    a.look(g.picture(), None, now)
    for way, n in (("down", 50), ("right", 37)):  # not all of the painting is known: 936 px of 1600
        go(g, a, way, n)
    g.walls[:, g.at[0] + 4 : g.at[0] + 20] = True
    for _ in range(20):
        now += 0.05
        g.walk("right+up")
        a.look(hidden(g), None, now, 45)
        assert off(g, a, zero) <= 8, (a.pos, g.at)


CAVE = painting(1400, 1000, 9)


def into(atlas: Atlas, game: Painted, ground: np.ndarray, at) -> None:
    """Through a door: black, then a few steps in the place behind it."""
    atlas.look(np.zeros((H, W, 3), np.uint8))
    game.ground, game.at = ground, at
    go(game, atlas, "right", 8)


def two_caves(folder=None) -> tuple[Painted, Atlas, tuple, tuple]:
    """Two doors of one place, 480 px apart, lead to two caves with the same painting; the player has told them apart in the second."""
    g, a = Painted(), Atlas(folder)
    ground = g.ground
    a.look(g.picture())
    go(g, a, "right", 20)
    one = g.at
    into(a, g, CAVE, (701, 498))
    into(a, g, ground, one)
    go(g, a, "right", 52)
    two = g.at
    into(a, g, CAVE, (301, 298))
    assert a.area.id == 2 and len(a.areas) == 2  # by the picture they are one
    a.apart("乙间")
    return g, a, one, two


def test_two_places_with_one_painting_are_told_apart_by_the_door(tmp_path):
    """Real: a cave led to two others by the same exit. It was two caves, and all their exits were on one map."""
    g, a, one, two = two_caves(tmp_path)
    ground = Painted().ground
    assert a.area.id == 3 and a.area.name == "乙间" and not a.doubt
    assert sorted(to for to, _ in a.areas[1].exits.values()) == [2, 3]
    assert {to for to, _ in a.areas[3].exits.values()} == {1}
    a.look(painting(W, H, 77))  # a fight
    go(g, a, "right", 2)
    assert a.area.id == 3 and not a.doubt
    for _ in range(2):
        for door, cave in ((one, 2), (two, 3)):
            into(a, g, ground, (door[0] - 64, door[1]))
            into(a, g, CAVE, (701, 498))
            assert a.area.id == cave and not a.doubt, (door, a.area.id)
    a.save()
    b = Atlas(tmp_path)
    b.look(g.picture())
    assert b.doubt and len(b.twins(b.area)) == 2  # a game that is loaded: no door has been seen
    into(b, g, ground, (one[0] - 64, one[1]))
    into(b, g, CAVE, (701, 498))
    assert b.area.id == 2 and not b.doubt


def test_where_it_was_taken_for_the_wrong_one_it_can_be_put_right():
    g, a, one, _ = two_caves()
    first, second = a.areas[2], a.area
    into(a, g, Painted().ground, (one[0] - 64, one[1]))
    into(a, g, CAVE, (701, 498))
    assert a.area is first
    a.apart("", second)
    assert a.area is second and not any(to == first.id for to, _ in a.areas[1].exits.values())
    go(g, a, "right", 5)
    assert a.area is second and len(a.areas) == 3


def test_exits_of_the_other_place_go_over_to_it():
    g, a, *_ = two_caves()
    a.area = a.areas[2]
    far = type(a.area)(9, "蜂蜜台")
    a.areas[9] = far
    a.area.exits[(70, 40)], a.area.heads[(70, 40)] = (9, (5, 2)), 90
    far.exits[(0, 0)] = 2, (565, 322)
    a.apart("", a.areas[3], [far])
    assert a.areas[3].exits[(70, 40)] == (9, (5, 2)) and a.areas[3].heads[(70, 40)] == 90
    assert (70, 40) not in a.areas[2].exits and (70, 40) not in a.areas[2].heads and far.exits[(0, 0)][0] == 3


def test_who_walks_behind_him_is_not_he_though_he_has_led_before():
    """Real: 林月如 had gone on alone; when she walked behind the others again she was "he", 48 px off."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 30)
    was, g.him = g.him, figure(888)
    for i in range(12):
        g.others = [((g.at[0] - 40, g.at[1]), was[i % 4])]
        go(g, a, "right", 1)
        assert off(g, a, zero) <= 16, (i, a.pos)


def test_the_edge_of_who_walks_behind_him_is_not_learned_as_his():
    """Real: her edge, 35 px beside him, became a part of him; when she walked alone he was said to be 48 px ahead of her."""
    g, a = Painted(), Atlas()
    zero = g.view
    g.him, her = large(555), large(777)
    a.look(g.picture())
    for i in range(40):
        g.others = [((g.at[0] - 40, g.at[1]), her[i % 4])]
        go(g, a, "right", 1)
    g.others, g.him = [], her
    assert len(a.looks.of(0)) > 300
    for i in range(12):
        a._maybe = {}  # all that is known of her is what was learned while she walked behind him
        go(g, a, "right" if i < 6 else "left", 1)
        assert off(g, a, zero) <= 8 and not any(n >= 6 and abs(-x - FEET[0]) > 16 for n, _, (x, _) in a.looks.votes(*a._all, 40)), (i, a.pos)


def test_what_was_learned_of_others_before_is_forgotten(tmp_path):
    g, a = Painted(), Atlas(tmp_path)
    a.look(g.picture())
    go(g, a, "right", 30)
    own = len(a.looks.of(0))
    a.looks.add(np.arange(30), 0, np.arange(30) - 58, np.full(30, -50))
    a.save()
    kept = Atlas(tmp_path).looks.of(0)
    assert len(kept) == own and kept[:, 2].min() >= -26


def up_with_her() -> tuple[Painted, Atlas]:
    """She has led once, and now walks 48 px behind him up the screen: her head is in the box around him, in front of his legs."""
    g, a = Painted(), Atlas()
    him, her = g.him, figure(888)
    g.at = 805, 802
    a.look(g.picture())
    for look, ways in ((her, ("right", "up", "left")), (him, ("right", "up"))):
        g.him = look
        for way in ways:
            go(g, a, way, 12)
    for i in range(24):
        g.walk("up" if i < 12 else "down")
        f = g.picture()
        Painted._draw(f, (g.at[0] - g.view[0], g.at[1] + (48 if i < 12 else -48) - g.view[1]), her[i % 4])
        a.look(f)
    return g, a


def test_the_head_of_who_follows_him_up_the_screen_is_not_learned_as_his():
    """Real, from 20261231-001221 on: 1800 prints were known in two places 48 px apart, and so was he."""
    _, a = up_with_her()
    rows = a.looks.of(0)
    known = {tuple(r) for r in rows[:, [0, 2, 3]].tolist()}
    assert len(known) > 300 and sum((k, x, y + 48) in known for k, x, y in known) < 10


def learned_twice(atlas: Atlas, dx: int, dy: int) -> int:
    """How many of his prints are known in two places, so far apart."""
    known = {tuple(r) for r in atlas.looks.of(0)[:, [0, 2, 3]].tolist()}
    assert len(known) > 200
    return sum((k, x + dx, y + dy) in known for k, x, y in known)


def test_where_the_view_goes_one_way_only_he_is_not_learned_as_if_in_the_middle():
    """Real, 20261231-040317 t = 789.53: down some stairs at the left edge, 16 px to the left of where the view keeps him, and somebody to the right of him."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 25)
    go(g, a, "left", 50)
    while g.at[0] - g.view[0] != FEET[0] - 16:
        go(g, a, "right" if g.at[0] < FEET[0] - 16 else "left", 1)
    her = figure(888)
    for i in range(30):
        g.walk("down" if i < 15 else "up")
        g.others = [((g.at[0] + 40, g.at[1] - 24), her[i % 4])]
        a.look(g.picture())
        assert g.view[0] == 0 and a._unseen == 0 and a.pos[0] - a.view[0] == FEET[0] - 16, (i, a.pos, a.view)
    assert learned_twice(a, 16, 0) < 5


def test_where_the_view_keeps_him_lower_for_a_while_he_is_not_learned_anew(monkeypatch):
    """Real, 20261231-101541 t = 736 to 741: in a court his feet were 16 px lower on the screen than elsewhere, in every slide: 400 prints were learned 16 px off."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 30)
    go(g, a, "down", 20)
    monkeypatch.setattr(Painted, "view", property(lambda s: (s.at[0] - FEET[0], s.at[1] - FEET[1] - 16)))
    for way in ("left", "down", "right"):
        for _ in range(12):
            go(g, a, way, 1)
            assert a.pos and a._unseen == 0
    assert learned_twice(a, 0, 16) < 5


def test_where_the_view_keeps_him_lower_for_a_while_he_is_where_his_feet_are(monkeypatch):
    """Real, the same: he was said to be 16 px higher on the map than he was, until he turned back up and the view let him come to the middle again."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 60)
    go(g, a, "down", 50)
    go(g, a, "left", 30)
    go(g, a, "up", 30)
    assert all(a._held) and off(g, a, zero) == 0
    low = [16]
    monkeypatch.setattr(Painted, "view", property(lambda s: (s.at[0] - FEET[0], s.at[1] - FEET[1] - low[0])))
    for i, way in enumerate(["down"] * 8 + ["left"] * 4 + ["right+down"] * 6):
        go(g, a, way, 1)
        assert i < 4 or off(g, a, zero) == 0, (i, a.pos, g.at)
    for i in range(10):
        low[0] = max(0, low[0] - 8)  # the view waits for him, then goes up with him
        go(g, a, "up", 1)
        assert i < 2 or off(g, a, zero) == 0, (i, a.pos, g.at)


def both_have_led() -> tuple[Painted, Atlas, tuple, list[np.ndarray], list[np.ndarray]]:
    """He and she have both led, all around where he stands now: the game, the map, where it begins, he, she."""
    g, a = Painted(), Atlas()
    zero, him, her = g.view, g.him, figure(888)
    a.look(g.picture())
    for look in (her, him):
        g.him = look
        for way, n in (("right", 60), ("down", 50), ("left", 50), ("up", 40), ("right+down", 20)):
            go(g, a, way, n)
    return g, a, zero, him, her


def test_where_a_story_has_put_the_view_he_is_where_he_stands(monkeypatch):
    """Real, 20261231-101541 t = 681 to 737: he stood 80 px to the right of the middle and 32 px lower, and she in the middle. She went away, and he was still said to be
    there, 86 px off, until the view had come to go along with him: first up and down, and sideways only once he was in the middle."""
    g, a, zero, _, her = both_have_led()
    black(a)
    view = [g.at[0] - 381, g.at[1] - 266]
    monkeypatch.setattr(Painted, "view", property(lambda s: tuple(view)))
    for i in range(12):  # she is there, and the place is known again
        g.step, g.others = i, [((view[0] + FEET[0], view[1] + FEET[1]), her[i % 4])]
        a.look(g.picture())
        assert all(a._holds(j, a.view) for j in (0, 1))
    g.others = []
    for i in range(4):
        g.step = i
        a.look(g.picture())
        assert a._unseen == 0 and off(g, a, zero) == 0, (i, a.pos)
    for i in range(6):
        g.walk("left+down")
        view[1] += 8
        a.look(g.picture())
        assert a._unseen == 0 and off(g, a, zero) == 0, (i, a.pos, g.at)
    for i in range(12):
        g.walk("left+down")
        view[:] = min(view[0], g.at[0] - FEET[0]), view[1] + 8
        a.look(g.picture())
        assert i < 5 or off(g, a, zero) == 0, (i, a.pos, g.at)


def test_where_the_view_has_gone_with_him_he_is_in_the_middle_though_only_she_is_seen():
    """Real, 20261231-084205 t = 880.7 and 20261231-075620 t = 1053: under a gate and under the roof of a pavilion nobody was to be seen in the middle, and she came after him."""
    g, a, zero, _, her = both_have_led()
    a._whose = {}  # nothing tells whose her prints are
    go(g, a, "left", 2)
    go(g, a, "up", 2)
    for i in range(8):
        g.walk("down")
        f = hidden(g)
        Painted._draw(f, (FEET[0] + 48, FEET[1] - 48), her[i % 4])
        a.look(f)
        assert off(g, a, zero) == 0, (i, a.pos, g.at)


def test_what_was_learned_of_him_in_the_wrong_place_is_forgotten_when_he_is_seen_there():
    """Real: of 151 800 prints 3300 were known twice 16 px apart sideways, 4000 up and down and 2000 48 px apart."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 60)
    go(g, a, "down", 40)
    rows = a.looks.of(0)
    for dx, dy in ((16, 0), (0, 16), (0, -48)):
        a.looks.add(rows[:, 0], 0, rows[:, 2] + dx, rows[:, 3] + dy)
    assert len(a.looks.of(0)) > 3.9 * len(rows)
    for way in ("left", "up", "right", "down"):
        go(g, a, way, 8)
    known = {tuple(r) for r in a.looks.of(0).tolist()}
    assert learned_twice(a, 16, 0) + learned_twice(a, 0, 16) + learned_twice(a, 0, 48) < 0.1 * len(rows)
    assert sum(tuple(r) in known for r in rows.tolist()) > 0.95 * len(rows)


@pytest.mark.parametrize("beside_his_track", [False, True])
def test_an_exit_noted_where_he_has_never_been_goes_when_he_takes_the_real_one(beside_his_track):
    """Real, 20261231-182438 t = 1989.9: it was noted 130 px from where she went out. Out again by the real one, both stayed on the map, and led to the same point."""
    g, a = Painted(), Atlas()
    first = g.ground
    a.look(g.picture())
    go(g, a, "right", 40)
    door = g.at

    def out() -> None:
        a.look(np.zeros((H, W, 3), np.uint8))
        g.ground, g.at = painting(1400, 1000, 9), (701, 498)
        for _ in range(3):
            a.look(g.picture())
        go(g, a, "down", 12)
        assert a.area.id == 2

    out()
    a.look(np.zeros((H, W, 3), np.uint8))
    g.ground, g.at = first, door
    a.look(g.picture())
    go(g, a, "left", 12)
    here = a.area
    ((real, to),) = here.exits.items()
    here.shut(real)
    wrong = (real[0] - 14, real[1]) if beside_his_track else (real[0], real[1] - 16)
    here.exits[wrong], here.heads[wrong] = to, 90
    go(g, a, "right", 12)
    out()
    assert set(here.exits) == ({real, wrong} if beside_his_track else {real}) and here.exits[real][0] == 2


def test_who_touches_her_at_a_slant_does_not_hide_her():
    """Real, 20261231-182438 t = 1989.5: 阿奴 had just begun to lead, and went down to the left along the lower edge. He behind her touched her, both were one thing 135 px
    high; so her place stayed at the height where that began, and the exit was noted 130 px from where she went out."""
    g, a = Painted(), Atlas()
    him, her = large(888), large(777)
    g.at, g.him = (805, 802), him
    zero = g.view
    a.look(g.picture())
    for way in ("right", "left", "down"):  # he leads, and is known from then
        go(g, a, way, 15)
    g.him = large(555)
    for i in range(20):
        g.others = [((g.at[0] - 64, g.at[1]), him[i % 4])]
        go(g, a, "right", 1)
    go(g, a, "down", 9)
    assert g.view[1] == 1200 - H
    g.him, g.others = her, []
    for i in range(14):
        g.walk("left+down")
        f = g.picture()
        Painted._draw(f, (g.at[0] + 32 - g.view[0], g.at[1] - 56 - g.view[1]), him[i % 4])
        a.look(f)
        assert i < 3 or off(g, a, zero) <= 16, (i, a.pos, g.at)


def test_who_is_known_in_two_places_by_the_same_points_is_in_the_better_one():
    """Real, 20261231-165123 t = 240.07: 48 prints where he stood, 32 of them nearly the same 48 px above, and it was not known where he was."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 30)
    rows = a.looks.of(0)
    wrong = rows[np.arange(len(rows)) % 5 > 0]  # four of five, learned wrong as well
    a.looks.add(wrong[:, 0], 0, wrong[:, 2], wrong[:, 3] + 48)
    b = Atlas()
    b.looks = a.looks
    g.ground, g.at = painting(W, H, 5), (301, 298)
    f = packed(g.picture())
    b._all = prints(f, MANY)
    assert b._him(f, (0, 0), None) == g.at
    b.looks = Prints()
    g.others = [((501, 298), figure(888)[0])]  # somebody else who is known as well: two at once
    f = packed(g.picture())
    b._all = k, x, y = prints(f, MANY)
    for u in (301, 501):
        one = (abs(x - u) < 20) & (abs(y - 260) < 40)
        b.looks.add(k[one], 0, x[one] - u, y[one] - 298)
    assert b._him(f, (0, 0), None) is None


def test_what_was_learned_wrong_of_who_walks_behind_is_not_who_leads():
    """Real, 20261231-071025 t = 1580.71: she led up some stairs with 62 prints at (421, 250), he was 48 px lower with 56, and 35 of his were known 48 px higher as well.
    He was left out as one who walks after her, that other place was not, and as it was nearer to where she had just been it was taken for her."""
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "down", 30)
    go(g, a, "up", 25)
    him, her = np.arange(56, dtype=np.uint32) + 1000, np.arange(62, dtype=np.uint32) + 2000
    spot = lambda k: (k.astype(int) % 20 - 10, k.astype(int) % 7 * 8 - 60)  # noqa: E731
    a.looks = Prints()
    for k, lower in ((him, 0), (her, 0), (him[:35], -48)):
        a.looks.add(k, 0, spot(k)[0], spot(k)[1] - lower)
    a._whose = {}
    at = a.view[0], a.view[1] - 8  # the view slides up, and he leads who is at this height
    a._all = tuple(np.concatenate(v) for v in zip(*((k, spot(k)[0] + x, spot(k)[1] + y) for k, x, y in ((him, FEET[0] + 24, 298), (her, FEET[0] - 16, 250)))))
    f = packed(g.picture())
    found = {(p[0] - at[0], p[1] - at[1]) for _, p, _ in a._people(at)}
    assert found == {(FEET[0] + 24, 298), (FEET[0] - 16, 250), (FEET[0] + 24, 250)}
    a._held = False, True
    a._stands_out = lambda *_: True
    assert a._him(f, at, (at[0] + FEET[0] + 8, at[1] + 258)) == (at[0] + FEET[0] - 16, at[1] + 250)


def test_who_shares_half_of_what_is_known_with_a_better_one_is_still_somebody():
    """Real, 20261231-071025 t = 1581.26: of 57 prints of who walked behind 33 were on her as well; 20261231-134047 t = 204.19: 23 against 24 on the same man, and the 23 were right."""
    one = lambda keys, p: (len(keys), p, list(keys))  # noqa: E731
    best, half = one(range(81), (0, 0)), one(range(48, 105), (0, 48))
    assert Atlas._once([best, half]) == [best, half]
    close = one(range(1, 24), (24, 0))
    assert Atlas._once([one(range(24), (0, 0)), close])[1:] == [close]
    assert Atlas._once([best, one(range(30), (0, 48))]) == [best]


@pytest.mark.parametrize(("different", "there"), [(1, None), (8, (109, 306))])
def test_one_print_of_his_that_repeats_itself_is_not_he(different, there):
    """Real, 20261231-071025 t = 563: the edge of a carpet had one of them 8 times, and that was noted as the place where he had come in."""
    a = Atlas()
    k, x, y = np.arange(8, dtype=np.uint32) % different + 5, np.arange(8) * 5 + 90, np.arange(8) ** 2 + 240
    a.looks.add(k, 0, x - 109, y - 306)
    a._all = k, x, y
    assert a._him(np.zeros((H, W), np.uint32), (0, 0), None) == there


def test_who_is_ahead_of_him_where_the_view_goes_on_is_not_he():
    """Real: three stood side by side and turned to the right; one who had led before was 32 px ahead, and was "he"."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    go(g, a, "right", 40)
    go(g, a, "left", 35)
    was, g.him = g.him, figure(888)
    for i in range(12):  # all of this is known, so the view is not at the edge
        g.others = [((g.at[0] + 40, g.at[1]), was[i % 4])]
        go(g, a, "right", 1)
        assert off(g, a, zero) <= 16, (i, a.pos)


def test_while_he_stands_he_is_not_taken_for_who_stands_beside_him():
    """Real: he stood at the edge of a stone and could not go on. 林月如, 36 px beside him, had led before and was known better in every
    other picture: he was said to go to and fro, and the program tried for 5 s."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    him, her = g.him, figure(888)
    g.him = her
    go(g, a, "right", 20)  # she leads
    g.him = him
    for i in range(24):  # she walks after him
        g.others = [((g.at[0] - 40, g.at[1]), her[i % 4])]
        go(g, a, "right", 1)
    half = [np.where(np.arange(70)[:, None, None] < 45, figure(5)[0], look).astype(np.uint8) for look in him]  # as he has not been seen much
    g.others = [((g.at[0] - 16, g.at[1] + 32), her[1])]
    for i in range(12):
        g.him, g.step = half if i % 2 else him, i
        a.look(g.picture())
        assert off(g, a, zero) <= 8, (i, a.pos)


@pytest.mark.parametrize("name", ["fight_three_waits", "fight_one_waits"])
def test_a_fight_is_known_by_its_buttons(sample, name):
    assert fight.waits(sample(name))
    assert not any(fight.waits(sample(n)) for n in ("fight_three_magic", "fight_three_later", "town_three", "talk_none_day"))


def test_the_ground_of_a_fight_is_no_place_though_he_seems_to_walk_in_it(sample, monkeypatch):
    """Real: two of the party were taken for him, one after the other, and the fight became map #111."""
    a = Atlas()
    where = iter([(580, 261), (549, 330)] * 9)
    monkeypatch.setattr(a, "_him", lambda *x: next(where))
    a.fight(sample("fight_three_waits"))
    for _ in range(3):
        for name in ("fight_three_magic", "fight_three_later"):
            assert not a.look(sample(name))
    assert not a.areas


def test_a_fight_kept_as_a_place_before_is_dropped_and_a_real_place_is_not(sample):
    a = Atlas()
    town = a._found(*_prints(sample("town_three")))
    old = a._found(*_prints(sample("fight_three_later")))
    old.trail, old.exits, old.heads = {(68, 41), (72, 32)}, {(72, 32): (town.id, (5, 5))}, {(72, 32): 0}
    town.trail, town.exits, town.heads = {(1, 1), (2, 2)}, {(3, 3): (old.id, (580, 261))}, {(3, 3): 180}
    a.fight(sample("fight_three_waits"))
    assert list(a.areas.values()) == [town] and not town.exits and not town.heads and not a.sure
    a.look(sample("town_three"))
    assert a.area is town


def test_blood_that_flows_is_no_box_and_a_box_over_it_is(sample):
    """Real, 20261230-215143 t = 2249: "a box lies over the picture", 21 times in two runs, and there was none."""
    a, still, later = Atlas(), sample("blood_flows"), sample("blood_flows_on")
    lake = a._found(*_prints(still))
    lake.sure[lake.sure > 0] = 3  # seen often, as on a map that was kept
    a.look(later)
    assert a.sure and a.area is lake and lake.differs(packed(later), a.view).mean() > 0.2 and not a.covered()
    a.look(said(later, 9))
    assert a.sure and a.area is lake and a.covered()


def test_where_only_the_view_went_he_has_not_been():
    g, a = Painted(), Atlas()
    a.look(g.picture())
    go(g, a, "right", 30)
    trodden, stood = set(a.area.trail), g.at
    for _ in range(12):  # a film: the view goes on alone …
        g.walk("down")
        a.look(hidden(g))
    g.at = stood  # … and comes back
    go(g, a, "right", 1)
    assert not {c for c in a.area.trail - trodden if c[1] > max(v for _, v in trodden) + 1}


def from_two_sides(ground: np.ndarray) -> tuple[Painted, Atlas, tuple, tuple]:
    """He has been in the left part of a large place, and has come into it from the right as well: the game, two maps, and where they begin."""
    g, a = Painted(), Atlas()
    g.ground, g.walls = ground, np.zeros(ground.shape[:2], bool)
    g.at = 405, 402
    first = g.view
    a.look(g.picture())
    go(g, a, "right", 60)
    a.area.name, a.area.marks["树"] = "石滩", a.pos
    black(a)
    g.ground, g.at = painting(1400, 1000, 9), (701, 498)
    a.look(g.picture())
    go(g, a, "right", 20)
    black(a)
    g.ground, g.at = ground, (1901, 402)
    second = g.view
    a.look(g.picture())
    go(g, a, "left", 30)
    a.area.marks["桥"] = a.pos
    assert len(a.areas) == 3 and a.area.id == 3
    return g, a, first, second


def black(atlas: Atlas) -> None:
    atlas.look(np.zeros((H, W, 3), np.uint8))


def test_two_maps_that_turn_out_to_be_of_one_place_become_one(tmp_path):
    """Real: the east of a lake of blood had a map of its own, and he was now on one, now on the other, with eight exits between them."""
    g, a, first, second = from_two_sides(painting(2400, 1200, 4))
    a.folder = tmp_path
    second_trail = {(x + (second[0] - first[0]) // 8, y + (second[1] - first[1]) // 8) for x, y in a.area.trail}
    bridge, a.area.dim = a.area.marks["桥"], {(7, 7)}
    go(g, a, "left", 110)
    one = a.areas[1]
    assert set(a.areas) == {1, 2} and a.area is one and off(g, a, first) <= 8, (a.areas, a.pos)
    assert a.joined == (one, "#3") and one.also == ["3"] and one.name == "石滩"
    assert (7 + (second[0] - first[0]) // 8, 7 + (second[1] - first[1]) // 8) in one.dim
    assert second_trail <= one.trail and one.marks["桥"] == (bridge[0] + second[0] - first[0], bridge[1] + second[1] - first[1])
    assert {to for to, _ in one.exits.values()} == {2} and all(to == 1 for to, _ in a.areas[2].exits.values()) and len(a.areas[2].exits) >= 1
    x0, y0, x1, y1 = one.seen_box()
    p = one._part((x0, y0), x1 - x0, y1 - y0)
    truth = packed(g.ground[y0 + first[1] : y1 + first[1], x0 + first[0] : x1 + first[0]])
    assert x1 - x0 > 1500 and ((one.canvas[p] != truth) & (one.sure[p] > 0)).sum() < 5000
    go(g, a, "right", 100)  # over all of it, and it stays the one
    assert a.area is one and off(g, a, first) <= 8 and len(a.areas) == 2
    a.save()
    b = Atlas(tmp_path)
    assert b.areas[1].also == ["3"] and b._next_id() == 4, "the player may have noted the number"


def test_places_of_which_only_a_part_looks_the_same_stay_two():
    """Real: two parts of the lake of blood have 38 squares in common and nothing else."""
    left, other = painting(2400, 1200, 4), painting(2400, 1200, 5)
    g, a, _, _ = from_two_sides(left)
    three = a.area
    x0, y0 = g.view
    other[:, :1000] = left[:, :1000]
    b = Atlas()
    g.ground, g.at = other, (1901, 402)
    b.look(g.picture())
    go(g, b, "left", 30)
    here = b.area
    here.id = 1
    # The same two maps as before, only that the one on the right is of the other painting
    a.areas.pop(3)
    a.places.drop(3)
    a.areas[3] = here
    here.id = 3
    rows = b.places.of(1)
    a.places.add(rows[:, 0], 3, rows[:, 2], rows[:, 3])
    a.area, a._last, a._steps = None, None, []
    a.look(g.picture())
    assert a.area is here and three is not here
    go(g, a, "left", 150)
    assert set(a.areas) == {1, 2, 3} and a.joined is None


def test_behind_a_high_wall_he_is_not_taken_for_a_companion_who_can_be_seen_better():
    """Real: in the corridors of a temple the walls hid all of him but the head. His place jumped by 56 px to that of a companion and back,
    the green points went through the wall, and he tried for 38 s to follow them. Away from the edges the view tells where he is."""
    g, a = Painted(), Atlas()
    zero = g.view
    a.look(g.picture())
    him, her = g.him, figure(888)
    for look in (her, him):  # both have led, over all of this ground
        g.him = look
        for way, n in (("right", 60), ("down", 40), ("left", 60), ("up", 40)):
            go(g, a, way, n)
    go(g, a, "right+down", 30)
    a.area.trail.clear()
    for i, way in enumerate(["down"] * 6 + ["up"] * 12 + ["down"] * 6):
        g.walk(way)
        g.others = [((g.at[0] + 56, g.at[1] - 8), her[i % 4])]
        (x, y), (vx, vy) = g.at, g.view
        f = g.picture()
        f[y - vy - 60 : y - vy + 12, x - vx - 28 : x - vx + 28] = g.ground[y - 60 : y + 12, x - 28 : x + 28]  # the wall
        a.look(f, now=i * 0.04, way=180 if way == "down" else 0)
        assert off(g, a, zero) <= 8, (i, a.pos)
    assert all(abs(x - cell((g.at[0] - zero[0], 0))[0]) <= 1 for x, _ in a.area.trail), sorted(a.area.trail)
