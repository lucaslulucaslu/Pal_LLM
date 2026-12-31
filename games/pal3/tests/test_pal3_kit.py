"""The maps and the way he walks by them, on a made-up place and on pictures of the real game."""

import math
from pathlib import Path

import numpy as np
import pytest
from fake_pal3 import SPEED, Pal3, place

from games.pal3 import atlas as A
from games.pal3.kit import NOWHERE, Kit


HALLS = [(150, 150, 420, 190), (380, 150, 420, 420), (150, 380, 420, 420), (150, 150, 190, 300), (230, 230, 330, 330), (270, 180, 290, 240)]  # a ring with a gap, and a hall inside


MAZE = [(150, 150, 340, 170), (320, 150, 340, 250), (150, 150, 170, 310), (150, 290, 250, 310), (230, 150, 250, 240), (230, 220, 290, 240)]


def kit(win, tmp_path=None) -> Kit:
    k = Kit(win, None, tmp_path)
    k.win.capture()
    return k


def off(k: Kit, w: Pal3, start) -> float:
    """How far the map is wrong about where he is."""
    return math.dist(k.atlas.pos, (w.at[0] - start[0], w.at[1] - start[1]))


@pytest.mark.parametrize("north", [290])
def test_he_walks_round_corners_whatever_way_the_view_looks(north):
    w = Pal3([place(HALLS)], (170, 285), north)
    k = kit(w)
    assert not k._go((0, 115))[0]  # behind two walls, and the way round was never in view
    for goal in ((0, -115), (110, -115), (230, -115), (230, 0), (230, 115), (110, 115), (0, 115)):
        ok, said = k._go(goal)
    assert ok and "走到了" in said and math.dist(w.at, (170, 400)) < 8, (said, w.at)
    assert off(k, w, (170, 285)) < 1.6 and len(k.atlas.areas) == 1 and not w.down


@pytest.mark.parametrize("north", [0, 135, 200])
def test_the_keys_are_right_for_every_view(north):
    w = Pal3([place(HALLS)], (170, 285), north)
    assert kit(w)._go((0, -60))[0] and math.dist(w.at, (170, 225)) < 8


@pytest.mark.parametrize("name, lies", [("cursor_on_map", True), ("cursor_on_map_later", True), ("cave", False), ("street", False), ("castle_gate", False), ("nine_lit", False)])
def test_the_cursor_is_seen_on_the_small_map(sample, name, lies):
    assert A.pointed_at(sample(name)) is lies


@pytest.mark.parametrize("walk", [lambda k: k._go((0, -60)), lambda k: k.hold(["up"], 0.5)])
def test_the_cursor_is_taken_off_the_small_map_wherever_we_have_sent_it(walk):
    """After a fight the game had it at (88, 405) again, while the last click was at (213, 155)."""
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    k.win.click(213, 155)
    w.cursor = 88, 405
    assert A.pointed_at(w.capture())
    walk(k)
    assert w.cursor == NOWHERE and not A.pointed_at(w.capture())
    k.win.click(300, 200)  # where it is in nobody's way it stays
    walk(k)
    assert w.cursor == (300, 200)


def test_the_map_shows_what_is_walkable_and_where_it_goes_on():
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    area = k.atlas.area
    assert area.codes[area.origin[1] + 0, area.origin[0] + 15] == A.FLOOR and area.codes[area.origin[1], area.origin[0] + 23] == A.WALL
    k._go((0, -110))
    assert any(p[0] > 60 and -140 < p[1] < -90 for p in area.open_ends(k.atlas.pos))  # the hall goes on to the east
    said = k._view({}).text
    assert "你在" in said and "还没看完的方向" in said and k._large.width > 300


@pytest.mark.parametrize("before", [False, True])
def test_a_maze_that_is_dark_at_first_is_seen_to_its_end(before):
    """`before`: he has been there already, but we have no map of it; then we find out as he goes on."""
    maze = place(MAZE, rocks=70)
    w = Pal3([maze], (160, 160), 30, dark=[0])
    if before:
        w.lit[0][100:320, 100:260] = True
    k = kit(w)
    area = k.atlas.area
    assert area.dark is not before
    if not before:
        assert (area.codes[:, area.origin[0] + 30 :] == A.UNSEEN).all()  # dark, not ground
    said = [k._explore({})]
    while said[-1].ok and len(said) < 12:
        said.append(k._explore({}))
    texts = [r.text for r in said]
    assert "没有还没看完的方向" in texts[-1] and (before or len(said) >= 4) and len(said) <= 9 and any("走到头" in t for t in texts), texts
    assert max(len(r.pages) for r in said) > 3 and all(len(r.pages) <= 6 for r in said)
    assert area.dark and len(k.atlas.areas) == 1 and off(k, w, (160, 160)) < 2
    y, x = np.nonzero(maze == A.FLOOR)
    seen = area.codes[y - 160 + area.origin[1], x - 160 + area.origin[0]]
    assert (seen == A.FLOOR).mean() > 0.9, (seen == A.FLOOR).mean()
    assert k._go((0, 0))[0]


@pytest.mark.parametrize(("glow", "least", "most"), [(18, A.LEAST, 17), (25, 20, A.MOST)])
def test_a_dark_place_may_light_up_less_around_him(glow, least, most):
    """What is still dark must not be taken for ground: the same place looked different each time he came back, and became seven maps."""
    maze = place(MAZE, rocks=70)
    w = Pal3([maze], (160, 160), dark=[0], glow=glow)
    k = kit(w)
    area = k.atlas.area
    for _ in range(3):
        k._explore({})
    w.dark = w.t + 3  # a fight
    k.win.sleep(4)
    assert k.atlas.sure and list(k.atlas.areas.values()) == [area] and area.dark and least <= area.lit <= most, area.lit
    y, x = np.nonzero(area.codes == A.FLOOR)
    assert w.lit[0][y - area.origin[1] + 160, x - area.origin[0] + 160].mean() > 0.99


def test_flickering_walls_do_not_make_the_light_around_him_larger():
    """In 九龙坡 he went back along a way that was lit before the map was begun, and single px at the walls there were taken for the rim of
    the light. So what was still dark was kept as ground, and when it lit up he was found nowhere: one place became five maps."""
    w = Pal3([place(MAZE, rocks=70)], (160, 160), dark=[0], glow=17)
    w.flicker, w.lit[0][140:245, 130:190] = 0.02, True
    k = kit(w)
    area = k.atlas.area
    for goal in ((0, 80), (0, 130), (70, 140), (0, 140), (0, 0), (100, 0)):
        ok, said = k._go(goal)
        assert ok and list(k.atlas.areas.values()) == [area] and area.dark and area.lit <= 17, (goal, said, area.lit)
    y, x = np.nonzero(area.codes == A.FLOOR)
    assert w.lit[0][y - area.origin[1] + 160, x - area.origin[0] + 160].mean() > 0.99


@pytest.mark.parametrize("name", ["dark_part_seen", "dark_wood", "nine_dark_seen"])
def test_a_place_that_is_partly_lit_is_seen_to_be_dark_at_the_first_look(sample, name):
    """He had walked there before a map was begun: until he went on, all that was still dark was kept as ground."""
    a, view = A.Atlas(), A.read(sample(name))
    a.look(sample(name))
    assert a.sure and a.area.dark and (view > A.FLOOR)[~A._wide].any()
    assert (a.area.view((0, 0))[A._far > A.LEAST] != A.FLOOR).all()
    for _ in range(8):
        a.look(sample(name))
    assert a.area.dark and len(a.areas) == 1


@pytest.mark.parametrize("name", ["street", "north", "bar", "west_end", "next_place", "south_bank", "north_bank", "nine_lit", "cave", "castle_gate"])
def test_a_place_that_is_lit_is_not_taken_for_dark(sample, name):
    a = A.Atlas()
    a.look(sample(name))
    assert not A.cut_off(A.read(sample(name))) and a.sure and not a.area.dark


@pytest.mark.parametrize("black", [True, False])  # nobody may have seen the picture go black
def test_a_place_we_know_that_is_dark_again_keeps_its_walls_even_if_much_of_it_is_lit(black):
    """璧山: too much was in view for a dark place, so it was taken for lit, and the walls of our map were painted over with ground."""
    maze, a = place(MAZE, rocks=70), A.Atlas()
    for x in range(160, 331, 2):
        a.take(view(maze, x, 160))
    marked = (a.area.codes > A.FLOOR).sum()
    lit = np.zeros_like(maze, bool)
    lit[60:190, 230:480] = True  # by himself, when he was here before
    if black:
        a.take(None)
    for x in [330] * 9 + list(range(330, 250, -2)):
        seen = view(np.where(lit, maze, A.FLOOR), x, 160)
        a.take(seen)
    assert not A.cut_off(view(np.where(lit, maze, A.FLOOR), 330, 160))
    assert len(a.areas) == 1 and a.area.dark and a.pos == (252 - 160, 0) and (a.area.codes > A.FLOOR).sum() > 0.97 * marked


def test_a_loaded_game_shows_the_whole_maze_and_he_is_still_found_on_our_map(tmp_path):
    maze = place(MAZE, rocks=70)
    w = Pal3([maze], (160, 160), dark=[0])
    k = kit(w, tmp_path)
    k._go((60, 0))
    k.remember()
    lit, w.lit = w.lit, {}
    k = kit(w, tmp_path)
    assert k.atlas.sure and len(k.atlas.areas) == 1 and not k.atlas.area.dark and off(k, w, (160, 160)) < 2
    k._go((80, 60))
    w.lit = lit
    k.win.sleep(0.5)
    assert k.atlas.sure and len(k.atlas.areas) == 1 and k.atlas.area.dark and off(k, w, (160, 160)) < 2
    assert k._go((0, 0))[0]


def test_a_place_we_know_is_dark_again_and_then_lit_once_more(sample):
    """九龙坡, known all over: nothing in view was new on our map when a loaded game had lit it, so it stayed dark there."""
    a, black = A.Atlas(), np.zeros((600, 800, 3), np.uint8)
    for name, dark in (("nine_lit", False), ("nine_dark", True), ("nine_lit", False), ("nine_dark", True)):
        for f in (black, *[sample(name)] * 8):
            a.look(f)
        assert a.sure and len(a.areas) == 1 and a.area.dark is dark and math.dist(a.pos, (0, 0)) < 3, name


def test_where_it_was_seen_to_light_up_as_he_went_it_is_dark_until_a_saved_game_is_loaded(sample):
    """In 大渡口 he only saved, and what was dark became ground. The lists are open to save, too, and to look at them."""
    a, black = A.Atlas(), np.zeros((600, 800, 3), np.uint8)
    a.look(sample("nine_lit"))
    a.area.dark = a.area.dim = True
    for between, dark in ((black, True), ("saves_save", True), ("saves_load", True), ("load_asks", False)):
        for f in (sample(between) if isinstance(between, str) else between, *[sample("nine_lit")] * 8):
            a.look(f)
        assert a.sure and len(a.areas) == 1 and a.area.dark is dark


@pytest.mark.parametrize(("name", "wanted"), [("load_asks", True), ("saves_title", True), ("saves_load", False), ("saves_save", False), ("menu", False), ("choice_yes", False), ("room", False), ("nine_lit", False)])
def test_a_saved_game_is_loaded_before_the_title_or_when_the_box_has_asked(sample, name, wanted):
    assert A.loads(sample(name)) is wanted and not A.loads(np.zeros((600, 800, 3), np.uint8))


def test_by_ship_it_lights_up_much_farther_off():
    """On the river 53 to 77 px on each side: one bank became three maps, as what was still dark there had been kept as ground."""
    river = place([(150, 150, 260, 600), (150, 500, 560, 600), (120, 300, 160, 340), (240, 380, 290, 420)], rocks=70)
    w = Pal3([river], (200, 170), dark=[0], glow=62)
    k = kit(w)
    for keys, seconds in ((["down"], 9), (["down", "left"], 1), (["down"], 5), (["right"], 9)):
        for _ in range(int(seconds * 2)):
            k.hold(keys, 0.5)
            assert k.atlas.sure and len(k.atlas.areas) == 1 and off(k, w, (200, 170)) < 3, (w.at, k.atlas.pos)
    area = k.atlas.area
    y, x = np.nonzero(area.codes == A.FLOOR)
    assert area.dark and area.lit == A.ABOARD and w.lit[0][y - area.origin[1] + 170, x - area.origin[0] + 200].mean() > 0.99


def test_what_he_has_lit_without_our_knowing_does_not_make_a_dark_place_lit(sample):
    a = A.Atlas()
    a.look(sample("nine_dark_seen"))
    a.area.dark = True
    for _ in range(8):
        a.look(sample("nine_dark_seen"))
    assert a.sure and a.area.dark and 1000 < a.area.unwalked(A.read(sample("nine_dark_seen")), a.pos) < A.BRIGHT


def _in_town(sample) -> A.Atlas:
    """In the south of 渝州北部, with the map as it was kept there: outlines are 1 or 2 px off, and the edge of the game's map is in view."""
    a = A.Atlas()
    a.look(sample("town_south"))
    a.area.view((0, 0))[:] = sample("town_south_map")[..., 0] // 80
    a.area.trail = [(x, y) for x in range(-80, 81, 20) for y in range(-60, 41, 20)]  # he has been nearly everywhere
    return a


def test_he_is_followed_where_the_map_is_a_bit_off(sample):
    """0.79 of all agreed, 0.94 of the walls: he was lost there, and then the town was taken for dark."""
    a = _in_town(sample)
    view = A.read(sample("town_south"))
    assert a.area.fit(view, (0, 0), A.NEAR, False)[1] < A.SAME
    for _ in range(6):
        assert a.look(sample("town_south")) and not a.area.dark and math.dist(a.pos, (0, 0)) < 3


def test_a_lit_place_does_not_become_dark_because_he_is_lost(sample):
    a = _in_town(sample)
    town, here, view = a.area, a.area.view((0, 0)), A.read(sample("town_south"))
    false = (here == A.FLOOR) & ~A._wide & ~A.widened(view > A.FLOOR, 3)
    false[:, np.arange(A.SIZE[1]) % 20 > 0] = False
    here[false] = A.WALL  # so many walls are wrong that he is lost; no matter if it were dark
    (_, lit, _), (p, dark, _) = (town.fit(view, (0, 0), A.NEAR, d) for d in (False, True))
    assert lit < A.SAME < dark and town.walls(view, (0, 0), False) < A.LINED < town.walls(view, p, True)
    assert not A.is_dark(view) and not town.darkened(view, p)
    assert all(A.is_dark(A.read(sample(name))) for name in ("nine_dark", "nine_dark_seen", "dark_wood"))
    for _ in range(12):
        a.look(sample("town_south"))
        assert not town.dark


def view(place: np.ndarray, x: int, y: int) -> np.ndarray:
    return np.where(A._clear, place[y - A.HERO[0] : y - A.HERO[0] + A.SIZE[0], x - A.HERO[1] : x - A.HERO[1] + A.SIZE[1]], A.UNSEEN).astype(np.uint8)


@pytest.mark.parametrize("by", [(0, 1), (0, -2), (1, 0), (-2, 1)])
def test_the_map_does_not_slide_along_when_he_is_placed_a_bit_beside(sample, by):
    """渝州北部, 20261229-191043: as he walked the walls were drawn anew 1 px beside where they were, again and again. In half an hour the map had
    slid by 10 px, and its marks lay beside the places they were made for."""
    a, seen = A.Area(1), A.read(sample("town_south"))
    a.paint(seen, (0, 0))
    a.trail.append((0, 0))
    was = a.view((0, 0)).copy()
    for _ in range(3 * A.SURE):
        a.paint(seen, by)
    here = a.view((0, 0))
    both = (was != A.UNSEEN) & (here != A.UNSEEN)  # a row of ground at the edge of the game's map may be taken away, see `beyond`
    assert (here == was)[both].all() and both.sum() > 0.99 * (was != A.UNSEEN).sum() and a.fit(seen, by, A.NEAR, False)[0] == (0, 0)


@pytest.mark.parametrize("wide", [3, 4, 6, 12])
def test_a_way_that_opens_in_a_wall_is_drawn_in_full(wide):
    shut = np.full(A.SIZE, A.FLOOR, np.uint8)
    shut[:40], shut[40:43] = A.SOLID, A.WALL
    bridge = shut.copy()
    bridge[10:40, 57 : 63 + wide] = A.WALL
    bridge[10:43, 60 : 60 + wide] = A.FLOOR
    a = A.Area(1)
    for seen in (shut, *[bridge] * (A.SURE + 1)):
        a.paint(seen, (0, 0))
        a.trail.append((0, 0))
    assert (a.view((0, 0))[20:43, 60 : 60 + wide] == A.FLOOR).all()


def test_after_a_while_without_a_look_the_walls_say_how_far_he_has_come():
    """大渡口: most of what was in view was solid ground, which fits nearly everywhere. He was taken to be 17 px behind."""
    nooks = [(x, 200 - up, x + 14, 240 + down) for x, up, down in ((200, 12, 0), (236, 0, 14), (275, 16, 0), (330, 0, 10), (352, 14, 12), (410, 0, 16))]
    hall, a = place([(150, 200, 550, 240), *nooks], rocks=60), A.Atlas()
    for x in range(250, 300, 2):
        a.take(view(hall, x, 220))
    a.take(view(hall, 325, 220))
    assert a.sure and len(a.areas) == 1 and a.pos == (75, 0)


def beach(gap: int) -> np.ndarray:
    """Two shores with nothing between them for `gap` px."""
    codes = np.full((500, 1100), A.FLOOR, np.uint8)
    for left in (150, 400 + gap):
        for i in range(5):
            codes[150 + 40 * i : 170 + 40 * i, left + 50 * i % 170 : left + 60 + 50 * i % 170] = A.WALL
    return codes


@pytest.mark.parametrize("every", [0.06, 0.15])
def test_he_is_followed_across_an_open_beach(every):
    """蓬莱: it is wider than the small map, and for half a second there was nothing in view. The other side became a map of its own."""
    w, a, x, t = beach(200), A.Atlas(), 250.0, 0.0
    empty = 0
    while x < 700:
        v = view(w, round(x), 250)
        empty += (v > A.FLOOR).sum() < A.ENOUGH
        assert a.take(v, dt=every, walking=True)
        t, x = t + every, x + 54 * every
    assert empty and len(a.areas) == 1 and abs(a.pos[0] - (x - 54 * every - 250)) <= 4 and abs(a.pos[1]) <= 2


def test_it_is_not_guessed_how_far_he_is_if_the_keys_did_not_send_him_on():
    w, a = beach(200), A.Atlas()
    for x in range(250, 360, 3):
        a.take(view(w, x, 250), dt=0.06, walking=True)
    at = next(x for x in range(360, 900) if not (view(w, x, 250) > A.FLOOR).any())
    for x in range(360, at, 3):
        a.take(view(w, x, 250), dt=0.06, walking=True)
    assert a.sure and not a.take(view(w, at, 250), dt=0.06)
    b = A.Atlas()
    for x in range(250, at, 3):
        b.take(view(w, x, 250), dt=0.06, walking=True)
    for _ in range(int(A.BLIND / 2 / 0.06)):
        assert b.take(view(w, at, 250), dt=0.06, walking=True)
    assert not all(b.take(view(w, at, 250), dt=0.06, walking=True) for _ in range(int(A.BLIND / 0.06)))


def test_the_kit_tells_the_map_whether_he_is_being_sent_on():
    k = kit(Pal3([place(HALLS)], (170, 285)))
    told, take = [], k.atlas.take
    k.atlas.take = lambda *a: told.append(a[2:]) or take(*a)
    k.win.key_down("up")
    k.win.capture()
    for _ in range(3):
        k.win.sleep(0.05)
        k.win.capture()
    k.win.key_up("up")
    k.win.capture()
    k.win.sleep(0.05)
    k.win.capture()
    assert [w for _, w in told] == [False, True, True, True, False, False]
    assert told[1][0] == pytest.approx(0.05, abs=0.03)


def test_where_walls_come_into_view_as_he_goes_it_stays_dark_whatever_was_lit_before():
    """大渡口: a story had lit a large part of it before he could walk there; the rest was then taken for ground."""
    w = Pal3([place(MAZE)], (160, 160), dark=[0])
    w.lit[0][300:, 400:] = True
    k = kit(w)
    k._go((60, 0))
    assert k.atlas.area.dark and k.atlas.area.dim
    w.lit[0][60:140, 200:400] = True  # comes into view from afar, and that is a lot
    k._go((90, 0))
    assert k.atlas.area.dark and off(k, w, (160, 160)) < 2


def test_maps_are_compared_only_while_the_game_is_held():
    """It takes a second or more, and he would walk on unseen."""
    other = place([(300, 300, 520, 340), (300, 300, 340, 520)])
    w = Pal3([place(HALLS), other], (170, 285), exits={(0, (150, 150, 190, 156)): (1, (320, 480))})
    k, asked = kit(w), []
    find = k.atlas._looked_up
    k.atlas._looked_up = lambda *a: asked.append(w.t) or find(*a)
    k.hold(["up"], 7)
    k.win.sleep(1)
    assert len(k.atlas.areas) == 2
    asked.clear()
    k._go((0, -100))
    assert not asked and k.atlas._due
    k.idle()
    assert len(asked) == 1 and not k.atlas._due


def test_two_maps_become_one_while_the_small_map_is_gone():
    """蓬莱: he stepped onto the ship just when the beach turned out to be one we knew. Where he had been did not exist any more."""
    hall, a, b = place([(150, 200, 550, 240), (200, 160, 220, 200), (330, 240, 350, 300)], rocks=60), A.Atlas(), A.Atlas()
    for x in range(250, 300, 2):
        a.take(view(hall, x, 220))
    for x in range(290, 320, 2):
        b.take(view(hall, x, 220))
    old, new = a.area, b.area
    new.id, a.areas[2], a.area, a.pos = 2, new, new, b.pos
    a.take(None)
    a.unite(old, new, (40, 0))
    assert a.take(view(hall, 318, 220)) and list(a.areas) == [1] and a.pos == (68, 0)


def test_a_map_on_which_he_took_no_step_is_not_kept(tmp_path):
    """On the river, with hardly a wall in view, ten maps of one step each began one after the other."""
    one, two = place(HALLS), place([(300, 300, 520, 340), (300, 300, 340, 520)])
    flash = place([(200, 200, 260, 300), (240, 180, 330, 215), (120, 250, 210, 270)])
    a = A.Atlas(tmp_path)
    for y in range(300, 160, -2):
        a.take(view(one, 170, y))
    for _ in range(9):
        a.take(view(flash, 230, 250))
    assert len(a.areas) == 2 and a.area.empty
    a.save()
    assert len(A.Atlas(tmp_path).areas) == 2  # he is there
    for y in [480] * 9 + list(range(480, 460, -1)):
        a.take(view(two, 320, y))
    assert len(a.areas) == 2 and a.area.id == 3
    assert [i for i, _ in a.areas[1].exits.values()] == [3] and [i for i, _ in a.area.exits.values()] == [1]
    a.areas[7] = A.Area(7, trail=[(0, 0)], exits={(0, 0): (1, (5, 5))}, passing=True)
    a.areas[1].exits[(5, 5)] = 7, (0, 0)
    a.areas[8] = A.Area(8, "渡口", trail=[(0, 0)], passing=True)  # the player has given it a name
    a.areas[9] = A.Area(9, trail=[(0, 0)])  # a place that he came to through a black picture, and stood still
    for i in (7, 8, 9):
        a.areas[i].view((0, 0))[60:100, 60:100] = A.WALL
    a.save()
    b = A.Atlas(tmp_path)
    assert set(b.areas) == {1, 3, 8, 9} and [i for i, _ in b.areas[1].exits.values()] == [3]


def test_past_the_edge_of_the_games_map_there_is_no_ground():
    w = Pal3([place(HALLS)[:, :460]], (400, 285))  # the solid ground ends 60 px east of him
    k = kit(w)
    k.win.sleep(1)
    area = k.atlas.area
    assert (area.view((0, 0))[:, A.HERO[1] + 62 :] == A.UNSEEN).all() and area.view((0, 0))[A.HERO[0], A.HERO[1] + 50] == A.SOLID


def test_a_passage_across_the_whole_view_is_not_the_edge_of_the_games_map():
    """蓬莱: whenever he went away from it, it lay along the side of the view, and the part he had seen was taken off the map."""
    nooks = [(230, y, 240 + y % 13, y + 12) for y in range(110, 600, 41) if not 280 < y < 335]  # they tell how far he has come
    maze, a = place([(200, 100, 230, 600), (100, 300, 600, 330), *nooks]), A.Atlas()
    for y in (*range(500, 160, -3), *range(160, 500, 3)):
        assert a.take(view(maze, 215, y))
    assert not a.area.dark and (a.area.view((10, -185))[70:98, 20:150] == A.FLOOR).mean() > 0.95


def test_he_finds_a_way_from_a_place_that_is_drawn_as_a_wall():
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    area = k.atlas.area
    r, c = area.origin[1], area.origin[0]
    area.codes[r - 12 : r + 13, c - 9 : c + 10] = A.WALL
    area.codes[r - 1 : r + 2, c - 2 : c + 2] = A.FLOOR
    line, whole = area.way((0, 0), (0, -60))
    assert whole and len(line) > 10 and area.open_ends((0, 0))


def test_a_talk_stops_him_and_is_no_door():
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    w.talk = 0.0
    real = w.sleep

    def sleep(s):
        real(s)
        if w.t > 1.5 and not w.talk:
            w.talk = w.t + 2

    w.sleep = sleep
    ok, said = k._go((0, -110))
    assert not ok and "出现了对话" in said and not w.down
    k.win.sleep(3)
    k.win.capture()
    assert k.atlas.sure and not k.atlas.area.doors


def test_a_box_that_opens_does_not_wipe_out_the_map_but_a_fallen_wall_is_gone():
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    area, real = k.atlas.area, w.capture
    before = area.codes.copy()

    def opening():  # it grows from the bottom and has not reached the frame of the small map yet
        f = real().copy()
        f[A.TOP + 110 : 560, A.LEFT + 2 : A.LEFT + 170] = (12, 14, 40)
        return f

    w.capture = opening
    for _ in range(3):
        k.win.capture()
    w.capture = real
    k.win.sleep(0.3)
    assert (area.codes == before).all()
    w.places[0][240:260, 184:200] = A.FLOOR
    k.win.sleep(1)
    r, c = area.origin[1] - 35, area.origin[0] + 23
    assert before[r, c] == A.WALL and area.codes[r, c] == A.FLOOR


def test_a_room_is_marked_as_a_door_and_he_is_found_again_outside():
    w = Pal3([place(HALLS)], (170, 285), doors=[(160, 150, 180, 162)])
    k = kit(w)
    k._go((0, -131))
    assert w.indoors
    k.win.sleep(2)
    w.indoors, w.doors, w.at = False, (), [170.0, 170.0]
    k.win.sleep(0.5)
    assert k.atlas.sure and len(k.atlas.areas) == 1 and off(k, w, (170, 285)) < 2 and len(k.atlas.area.doors) == 1


def test_somebody_in_the_way_is_walked_round():
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    w.people = [(170, 230)]
    ok, said = k._go((0, -110))
    assert ok, said


def test_two_places_are_two_maps_and_he_knows_the_way_back(tmp_path):
    other = place([(300, 300, 520, 340), (300, 300, 340, 520), (420, 330, 440, 420)])
    exits = {(0, (150, 150, 190, 156)): (1, (320, 480)), (1, (300, 500, 340, 520)): (0, (170, 170))}
    w = Pal3([place(HALLS), other], (170, 285), exits=exits)
    k = kit(w, tmp_path)
    k._mark({"name": "起点"})
    k.hold(["up"], 7)
    k.win.sleep(1)
    assert w.i == 1 and len(k.atlas.areas) == 2 and k.atlas.area.id == 2
    said = k._travel({"place": "起点"})  # the way out of the second place was never walked, but it must be where he came in
    assert said.ok and w.i == 0 and math.dist(w.at, (170, 285)) < 8, said
    assert k.atlas.area.id == 1 and off(k, w, (170, 285)) < 2 and len(k.atlas.areas) == 2
    assert k._travel({"place": "#2"}).ok and w.i == 1
    assert k._travel({"place": "起点"}).ok and math.dist(w.at, (170, 285)) < 8
    k.remember()
    again = kit(w, tmp_path)
    assert again.atlas.sure and again.atlas.area.id == 1 and again.atlas.area.marks == {"起点": (0, 0)} and "起点" in again.opening()


def test_he_is_known_again_beyond_an_exit_even_if_nobody_saw_the_picture_go_black():
    a = A.Atlas()
    one, two = place(HALLS), place([(300, 300, 520, 340), (300, 300, 340, 520)])
    for y in range(300, 160, -2):
        a.take(view(one, 170, y))
    a.take(None)
    for y in range(480, 470, -1):
        a.take(view(two, 320, y))
    a.take(None)
    for _ in range(9):
        a.take(view(one, 170, 160))
    assert a.area.id == 1 and len(a.areas) == 2
    a._known = lambda *_: None  # too little in view to be found among all maps
    for _ in range(9):
        a.take(view(two, 320, 480))
    assert a.area.id == 2 and len(a.areas) == 2 and math.dist(a.pos, (0, 0)) <= 3  # the arrow hides a bit of a wall


def test_a_place_that_is_entered_from_another_side_becomes_one_map_again():
    """He is somewhere else on it, where he has not been: only when he walks on into what we know do both maps become one."""
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    k._mark({"name": "起点"})
    k._go((0, -110))
    w.dark, w.at = w.t + 1, [400.0, 400.0]
    k.win.sleep(1.5)
    assert len(k.atlas.areas) == 2 and k.atlas.area.id == 2
    for _ in range(5):
        k._go((k.atlas.pos[0], k.atlas.pos[1] - 60))
        k.idle()
    assert w.at[1] < 200 and len(k.atlas.areas) > 1 or k.atlas.area.id == 1
    for _ in range(4):
        k._go((k.atlas.pos[0] - 60, k.atlas.pos[1]))
        k.idle()
    assert len(k.atlas.areas) == 1 and off(k, w, (170, 285)) < 2 and k.atlas.area.marks == {"起点": (0, 0)}
    assert k._travel({"place": "起点"}).ok


@pytest.mark.parametrize("refused", [3, 30])
def test_maps_are_kept_though_another_program_has_the_old_file_open(tmp_path, monkeypatch, refused):
    """20261230-052023, t=2055.8: Windows did not let the new file take its place, and the next action, a walk, was not done for it. What could
    not be saved was not tried again either until the map had changed once more."""
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w, tmp_path)
    left, real = [refused], Path.replace

    def replace(self, to):
        if Path(to).name == "atlas.json" and left[0]:
            left[0] -= 1
            raise PermissionError(13, "Access is denied")
        return real(self, to)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    k._mark({"name": "起点"})
    k.idle()
    assert (tmp_path / "maps/atlas.json").exists() == (refused == 3)
    k.idle()  # nothing has changed since
    assert not left[0] and A.Atlas(tmp_path / "maps").areas[1].marks == {"起点": (0, 0)}


def test_it_says_so_when_there_is_no_small_map(tmp_path):
    w = Pal3([place(HALLS)], (170, 285))
    w.indoors = True
    k = kit(w)
    assert k._go((0, 5))[1].startswith("没有走") and k._view({}).ok is False and k._walk_on_map({"x": 1, "y": 1}).ok is False and k.chart() is None
    assert k._mark({"name": "x"}).ok is False and k.fresh() and "司南" not in k.describe()
    w.indoors, w.shut = False, True
    k.win.capture()
    assert "司南能打开" in k.describe() and k._explore({}).ok is False


def test_the_recording_gets_a_map_with_him_in_the_middle():
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    k.hold(["up"], 2)
    key, draw = k.chart()
    picture, info = draw()
    assert picture.shape == (640, 960, 3) and info["area"] == 1 and min(math.dist(p, (480, 320)) for p in info["walked"]) <= 4 and k.here() == (1, k.atlas.pos)
    assert abs(math.dist(k.atlas.pos, (0, 0)) - 2 * SPEED) < 4 and key == k.chart()[0]


@pytest.mark.parametrize("name, wanted", [("street", (True, False, 90)), ("north", (True, False, 0)), ("talk", (False, True, None)), ("room", (False, False, None)), ("menu", (False, False, None))])
def test_what_is_on_the_real_screen(sample, name, wanted):
    f = sample(name)
    assert (A.is_open(f), A.talks(f)) == wanted[:2]
    at = A.heading(f)
    assert at is None if wanted[2] is None else abs((at - wanted[2] + 180) % 360 - 180) < 12


@pytest.mark.parametrize("name", ["frame_in_leaves", "frame_stopped"])
def test_the_small_map_is_seen_with_dark_leaves_beside_its_frame(sample, name):
    """In the window twice as large the light line of its frame is more blue there. 古藤林, 20261230-162859, t=1152: the map was missed every other look, so his
    steps had gaps and the program did not see that he had gone in below. In 20261230-135817, t=109, a flower had sent him elsewhere, and the player was told
    that the map was gone, though that of the new place was there."""
    assert A.is_open(sample(name))


def test_the_sliding_bar_is_no_wall(sample):
    view = A.read(sample("bar"))
    assert (view[24:30, 20:140] == A.WALL).mean() < 0.1 and (view == A.WALL).sum() > 300 and np.unique(view).tolist() == [0, 1, 2, 3]
