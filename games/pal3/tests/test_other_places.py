"""Places where the ground is orange, and coming to another place: through an exit, by loading a saved game, and onto maps that an
earlier program has spoiled."""

import json
import math

import numpy as np
import pytest
from fake_pal3 import Pal3, place
from test_pal3_kit import HALLS, MAZE, kit, off

from games.pal3 import atlas as A
from games.pal3.mend import mend

BLACK = np.zeros((600, 800, 3), np.uint8)
OTHER = [(300, 300, 520, 340), (300, 300, 340, 520), (420, 330, 440, 420)]


def looks(a: A.Atlas, *frames, times: int = 8) -> A.Atlas:
    for f in frames:
        for _ in range(times):
            a.look(f)
    return a


@pytest.mark.parametrize("name", ["cave", "castle_gate"])
def test_ground_that_is_orange_all_over_can_be_walked(sample, name):
    a = looks(A.Atlas(), sample(name))
    assert a.sure and a.area.reachable(a.pos).sum() > 1000 and a.area.open_ends(a.pos)
    view = a.area.view(a.pos)
    assert (view == A.SOLID).sum() > 3000 and 100 < (view == A.WALL).sum() < 3000


def test_walls_that_are_lines_stay_walls(sample):
    for name in ("street", "north", "bar", "west_end", "next_place"):
        codes = A.read(sample(name))
        assert (A.plain(codes) == codes).all(), name


@pytest.mark.parametrize("name", ["cave_borders_hall", "cave_borders_chair", "cave_borders_north", "cave_borders_nook", "river_borders"])
def test_broad_walls_are_no_ground(sample, name):
    """The cave behind the hut in 九龙坡, 20261229-154200, and the river: walls two or three blocks broad were taken for ground that is orange all
    over, and the ground for blank. With every few steps it was the other way round, so he was lost and another map began."""
    f = sample(name)
    part = f[A.TOP : A.TOP + A.SIZE[0], A.LEFT : A.LEFT + A.SIZE[1]].astype(int)
    orange = (np.abs(part - (177, 105, 38)) <= 12).all(2) & A._clear
    codes = A.read(f)
    assert orange.sum() > 2000 and (codes[orange] == A.WALL).mean() > 0.95 and (codes == A.FLOOR).sum() > 4000


@pytest.mark.parametrize("name", ["narrow_orange_dark", "narrow_orange", "orange_square"])
def test_narrow_orange_ground_is_still_ground(sample, name):
    """The secret passage and a spot in 蓬莱, of which hardly anything is lit yet: no broader than such walls, but it lies between teal."""
    codes = A.read(sample(name))
    assert (codes[A._ring] == A.FLOOR).mean() > 0.4 and (codes == A.UNSEEN).sum() > 5000


def test_maps_that_are_inside_out_become_part_of_the_right_one(sample, tmp_path):
    """#9 and #10 as they were kept after 20261229-154200, with three exits between them, though he had never left the cave."""
    a = A.Atlas(tmp_path)
    for i, corner, trail in ((9, (-320, -454), [(0, 0), (-186, -107)]), (10, (-99, -90), [(0, 0), (5, -9)])):
        codes = sample(f"turned_{i}")[..., 0] // 80
        a.areas[i] = A.Area(i, trail=trail, codes=np.pad(codes, 200), origin=(200 - corner[0], 200 - corner[1]), grows=i == 10, wide=True)
    nine, ten = a.areas[9], a.areas[10]
    nine.exits, ten.exits, ten.marks = {(-166, -69): (10, (-5, 0)), (-186, -107): (10, (-5, -9)), (-132, -107): (10, (5, -9))}, {(5, -9): (9, (-132, -107))}, {"床": (-5, 0)}
    a.area, a.pos, walls = ten, (-5, 0), (nine.codes == A.WALL).sum()
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 6}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert set(b.areas) == {9} and b.area is b.areas[9] and not b.area.exits and (b.area.codes == A.WALL).sum() == walls
    assert math.dist(b.pos, (-181, -93)) < 6 and b.area.marks == {"床": b.pos} and not b.area.wide


def test_he_walks_and_explores_where_the_ground_is_orange(monkeypatch):
    import fake_pal3

    # The place as the game draws such ones: the ground orange up to the teal, no lines.
    monkeypatch.setattr(fake_pal3, "INK", {A.FLOOR: (177, 105, 38), A.WALL: (10, 116, 121), A.SOLID: (10, 116, 121)})
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    said = k._explore({})
    assert said.ok and math.dist(w.at, (170, 285)) > 40, said.text
    ok, text = k._go((0, -115))
    assert ok and off(k, w, (170, 285)) < 2 and len(k.atlas.areas) == 1, text


def test_ways_that_are_olive_can_be_walked(sample):
    """霹雳堂总舵, 20261230-095811, t=411 to 418: they were taken for solid ground with a bar across. He went on by 36 px, as the end of the way
    shows, and was thought to stand still, as teal fits anywhere; and there was no way to go on."""
    a = looks(A.Atlas(), sample("olive_way_0"))
    assert a.area.all_ends(a.pos)
    for i in range(1, 5):
        looks(a, sample(f"olive_way_{i}"))
    assert a.sure and len(a.areas) == 1 and 33 <= a.pos[0] <= 38 and abs(a.pos[1]) <= 1 and a.area.all_ends(a.pos), a.pos


def test_ways_go_on_past_the_edge_of_what_is_below(sample):
    """霹雳堂总舵, 20261230-104508, t=1228 to 1237: south of the yards nothing lies below the ways, and they are brown there. Neither they nor their
    sides were on the map, only the blue of an empty one. He came down such a way and went 60 px east on the next."""
    a = looks(A.Atlas(), sample("bare_way_0"))
    assert A.on_bare(sample("bare_way_0")) and not A.on_bare(sample("olive_way_0")) and not A.on_bare(sample("olive_bar_on_orange"))
    looks(a, sample("bare_way_1"), sample("bare_way_2"))
    assert a.sure and len(a.areas) == 1 and a.area.olive and 59 <= a.pos[0] <= 61 and abs(a.pos[1]) <= 1, a.pos
    assert a.area.way(a.pos, (86, 0), near=4)[1] and a.area.way(a.pos, (0, -40), near=4)[1]
    assert a.area.reachable(a.pos).sum() < 1500 and not a.area.way(a.pos, (60, 25))[1]  # not all that is blue


def test_only_ways_are_olive_ground(sample):
    """Bars lie across orange ground as well, and a quay in 宾化 is olive, but too short to take all that is olive there for ground."""
    assert A.on_olive(sample("olive_way_0")) and not A.on_olive(sample("olive_way_yard"))
    assert not A.on_olive(sample("olive_bar_on_orange")) and not A.on_olive(sample("olive_bar_on_orange_ship"))
    a = looks(A.Atlas(), sample("olive_quay"), times=30)
    assert a.sure and not a.area.olive


def test_a_map_that_holds_such_ways_as_solid_ground_is_used_on(sample):
    """#54 and #57 as they were kept until then: he is found there, and what he sees again becomes ground."""
    a, f = A.Atlas(), sample("olive_way_north")
    for _ in range(8):
        a.take(A.read(f))
    a.area.marks["岔口"] = a.pos
    before = a.area.reachable(a.pos).sum()
    a.take(None)
    looks(a, f, times=12)
    assert a.sure and set(a.areas) == {1} and math.dist(a.pos, (0, 0)) <= 1 and a.area.reachable(a.pos).sum() > before + 40


class Bridged(Pal3):
    """Lines lie across the ways, but he walks on over them."""

    LINE = 8

    def _step(self, dt, a):
        drawn, self.places = self.places, [np.where(p == self.LINE, A.FLOOR, p) for p in self.places]
        super()._step(dt, a)
        self.places = drawn


def test_he_explores_olive_ways_over_a_bridge(monkeypatch, tmp_path):
    """The lines at both ends of a bridge come into view before the way behind them does, and were kept as walls."""
    import fake_pal3

    night = 9
    teal = (10, 116, 121)
    monkeypatch.setattr(fake_pal3, "INK", {A.FLOOR: (129, 120, 63), A.WALL: teal, A.SOLID: teal, Bridged.LINE: (218, 118, 26), night: (30, 50, 100)})
    ways = place([(200, 200, 340, 208), (332, 200, 340, 330), (332, 322, 470, 330)])
    for y in (250, 256):
        ways[y : y + 2, 322:350] = Bridged.LINE
    for x in (236, 281, 402, 447):  # a wall of the yards below shows here and there: in a way of 130 px with nothing beside it he would be thought to stand still
        ways[(214 if x < 340 else 308) :, x : x + 2][:8] = Bridged.LINE
    w = Bridged([ways], (206, 204), dark=[0], glow=22)
    w.night = night
    k = kit(w, tmp_path)
    k.win.sleep(0.5)
    for _ in range(12):
        if not k._explore({}).ok:
            break
    assert math.dist(w.at, (468, 326)) < 12 and len(k.atlas.areas) == 1 and k.atlas.area.olive and off(k, w, (206, 204)) < 4, (w.at, k.atlas.pos)
    ok, text = k._go((0, 0))
    assert ok and math.dist(w.at, (206, 204)) < 12, text
    k.atlas.save()
    assert A.Atlas(k.atlas.folder).area.olive


def _cave(monkeypatch) -> tuple:
    """Orange ground, of which only what he has been near is drawn; the rest is bluish."""
    import fake_pal3

    night = 9
    monkeypatch.setattr(fake_pal3, "INK", {A.FLOOR: (177, 105, 38), A.WALL: (10, 116, 121), A.SOLID: (10, 116, 121), night: (30, 50, 100)})
    nooks = [(x, 224, x + 14, 230 + x % 9) for x in range(240, 430, 37)] + [(x, y, x + 6 + y % 9, y + 14) for x in (224, 460) for y in range(240, 390, 37)]
    w = Pal3([place([(200, 200, 224, 400), (200, 200, 460, 224), (436, 200, 460, 420), *nooks])], (212, 380), dark=[0], glow=28)
    w.night = night
    k = kit(w)
    k.win.sleep(0.5)
    return k, w


def test_a_cave_with_orange_ground_that_is_not_lit_yet_is_explored(monkeypatch):
    """The secret passage in 蓬莱: only a strip was drawn at first, the rest was bluish. That was taken for ground and the orange for walls,
    and later for the edge of the game's map: there was no way to go on."""
    k, w = _cave(monkeypatch)
    area = k.atlas.area
    assert area.grows and not area.dark and len(area.all_ends(k.atlas.pos)) == 1
    for _ in range(12):
        if not k._explore({}).ok:
            break
    assert len(k.atlas.areas) == 1 and off(k, w, (212, 380)) < 4 and max(p[0] for p in area.trail) > 220, area.trail


def test_what_the_cursor_has_hidden_is_not_taken_for_newly_lit(sample):
    """The maze under 蓬莱, all of it lit: the map slid on below the cursor. Three such looks, and the edge of the game's map was no edge."""
    a = A.Atlas()
    a.look(sample("cursor_on_map"))
    a.look(sample("cursor_on_map_later"))
    assert a.sure and len(a.areas) == 1 and math.dist(a.pos, (0, 0)) >= 2 and a.area.grew == 0


@pytest.mark.parametrize("hidden, grew", [((20, 50), 0), ((95, 30), 0), (None, 1)])
def test_only_large_blanks_light_up(hidden, grew):
    """The cursor hides so much of the map, also right beside what is really blank; or 12 px more are lit as he goes on."""
    place = np.full((168, 300), A.FLOOR, np.uint8)
    place[:, 40:60] = place[30:50] = A.SOLID
    place[:, 120:] = A.UNSEEN
    one, two = place[:, 10:182].copy(), place[:, 18:190].copy()  # he has gone 8 px to the east
    if hidden:
        x, y = hidden
        for view in (one, two):
            for i in range(30):  # it lies aslant
                view[y + i, x + i // 2 : x + i // 2 + 14] = A.UNSEEN
    else:
        two[:, 102:114] = A.FLOOR
    area = A.Area(1)
    area._grow(one, (0, 0))
    area._grow(two, (8, 0))
    assert area.grew == grew


def test_a_cave_that_is_all_lit_later_is_known_again(monkeypatch):
    """The first court of the maze in 蓬莱: he came back to it when all was lit, of which our map knew only a little."""
    k, w = _cave(monkeypatch)
    k._go((0, -165))
    k._go((40, -165))  # round a corner, so that it does not look the same everywhere
    w.lit[0][:] = True
    view = A.read(w.capture())
    assert k.atlas.area.covers(view, k.atlas.pos) < A.COVERED
    area, p = k.atlas._known(view, list(k.atlas.areas.values()))
    assert area is k.atlas.area and math.dist(p, k.atlas.pos) <= 2


def test_the_next_place_is_not_taken_for_more_of_this_one(sample):
    """The west end of 渝州西南 and 璧山 beyond it: so much teal lies alike that 0.86 of all agreed, but only 0.17 of the walls."""
    a = looks(A.Atlas(), sample("west_end"), BLACK, sample("next_place"))
    assert a.sure and a.area.id == 2 and a.areas[1].exits == {(0, 0): (2, (0, 0))}
    looks(a, BLACK, sample("west_end"), BLACK, sample("next_place"))
    assert a.area.id == 2 and len(a.areas) == 2


def test_the_other_bank_is_not_taken_for_this_one(sample):
    """By raft from 渝州西南 to 渝州北部, with the first map taken for dark: 0.91 of all agreed, but only 0.12 of the walls."""
    a = looks(A.Atlas(), sample("south_bank"))
    a.area.dark = True
    looks(a, BLACK, sample("north_bank"))
    assert a.sure and a.area.id == 2 and a.areas[1].exits == {(0, 0): (2, (0, 0))}


def test_a_dark_place_is_not_taken_for_this_one_gone_dark(sample):
    """From 宾化 to 大渡口, where it is dark: 0.98 of all fitted 宾化 as if that were dark now, but 0.67 at most of the walls."""
    a = looks(A.Atlas(), sample("before_ferry"), BLACK, sample("ferry_dark"))
    assert a.sure and a.area.id == 2 and a.area.dark and not a.areas[1].dark and a.areas[1].exits == {(0, 0): (2, (0, 0))}
    looks(a, BLACK, sample("before_ferry"))  # nor is this one taken for that, all of it lit: 0.96 of all, 0.62 of the walls
    assert a.area.id == 1 and not a.area.dark and len(a.areas) == 2


def test_he_is_known_again_beyond_an_exit_where_hardly_a_wall_is_lit(sample):
    """大渡口: the light had just reached a wall, 3 px of which could be read and 0.08 agreed. 0.97 of all did, and it was the exit we knew."""
    a = looks(A.Atlas(), sample("before_ferry"))
    two = a.areas[2] = A.Area(2, "大渡口", exits={(0, 0): (1, (0, 0))}, trail=[(0, 0)], dark=True)
    two.view((0, 0))[:] = sample("ferry_map")[..., 0] // 80
    a.areas[1].exits = {(0, 0): (2, (0, 0))}
    view = A.read(sample("ferry_thin"))
    assert two.walls(view, two.fit(view, (0, 0), A.FAR, True)[0], True) < 0.2
    looks(a, BLACK, sample("ferry_thin"))
    assert a.sure and a.area is two and len(a.areas) == 2 and math.dist(a.pos, (0, 0)) < 3
    looks(a, BLACK, sample("before_ferry"))
    two.exits, a.areas[1].exits = {}, {(0, 0): (3, (0, 0))}  # no exit we know leads there: then so little does not tell
    a.areas[3] = A.Area(3, trail=[(0, 0)], dark=True)
    a.areas[3].view((0, 0))[40:120, 20:60] = A.WALL
    assert looks(a, BLACK, sample("ferry_thin")).area not in (two, a.areas[3])


def test_the_bow_is_not_taken_for_the_stern_beyond_an_exit(sample, monkeypatch):
    """He went below at the stern of the ship and came out at the bow. An exit led from the stern to another map of it, and 0.85 of all agreed there."""
    monkeypatch.setattr(A, "bordered", lambda codes: False)  # so the map was drawn then: inside out
    a = looks(A.Atlas(), sample("stern"))
    two = a.areas[2] = A.Area(2, trail=[(30, 12)])
    two.view((68, -1))[:] = sample("stern_map")[..., 0] // 80
    a.areas[1].exits = {(0, 0): (2, (30, 12))}
    view = A.read(sample("bow"))
    at, same, _ = two.fit(view, (30, 12), A.FAR, False)
    assert same >= A.KNOWN + A.AHEAD and two.walls(view, at, False) >= A.WALLS
    assert looks(a, BLACK, sample("bow")).area is not two


def test_a_scrap_that_lies_alike_does_not_hide_the_place_he_is_in(sample):
    """镇江 was on a map of its own, but a stretch of the river, 0.41 of what was in view, was as much like it: so another map was begun."""
    a, view = looks(A.Atlas(), sample("quay")), A.read(sample("quay"))
    scrap = a.areas[2] = A.Area(2, trail=[(0, 0)])
    scrap.view((0, 0))[100:] = view[100:]
    assert scrap.find(view)[1] > a.areas[1].find(view)[1] - A.AHEAD and not scrap.knows(view, (0, 0))
    for dark, trail in ((False, [(0, 0)]), (True, [(0, 150)])):  # of a dark place it knows no more, but he was never there
        scrap.dark, scrap.trail = dark, trail
        a.area, a._loads = None, True
        looks(a, sample("quay"))
        assert a.area is a.areas[1] and len(a.areas) == 2 and math.dist(a.pos, (0, 0)) < 3
    scrap.trail = [(0, 20)]
    assert scrap.knows(view, (0, 0))
    # One look at rocks in the river, 1340 px of it alike, was taken for a cave of 九顶山 in 20261230-065301.
    less = A.Area(3, trail=[(0, 0)], dark=True)
    less.view((0, 0))[152:] = view[152:]
    assert 500 < (less.codes > A.FLOOR).sum() < 2000 and not less.knows(view, (0, 0)) and less.knows(np.where(less.view((0, 0)) > 0, view, 0).astype(np.uint8), (0, 0))
    # If none knows much of the view, all count: a rock in the sea was taken for one in the river, as maps that were more like it had been left out.
    one = a.areas[1]
    one.codes[:] = A.UNSEEN
    one.view((0, 0))[95:] = view[95:]
    assert scrap.find(view) and one.find(view) and one.covers(view, (0, 0)) < A.COVERED and a._known(view, [one, scrap]) is None
    assert a._known(view, [scrap]) == (scrap, (0, 0))


def test_a_scrap_that_is_far_worse_when_looked_at_closely_does_not_hide_the_place(sample):
    """A pearl took him back to the hills behind 蜀山, 20270101-004943, t=1295. On the grid of 2 px a scrap of one step was as good as the map of the hills: another map was begun, and he was not led to his bed."""
    f = np.zeros((600, 800, 3), np.uint8)
    f[384:600, :224] = sample("back_in_the_hills")
    a, view, by = A.Atlas(), A.read(f), 13
    hills, scrap = (A.Area(i + 1, codes=part[..., 0] // 80, origin=(A.HERO[1] + by, A.HERO[0] + by), trail=[(0, 0)]) for i, part in enumerate(np.split(sample("back_in_the_hills_maps"), 2, 1)))
    hills.olive = hills.thin = True
    a.areas = {1: hills, 2: scrap}
    good, bad = (x.find(view)[1] for x in (hills, scrap))
    assert abs(good - bad) < A.AHEAD and scrap.covers(view, (0, 0)) > A.SCRAP
    area, at = a._known(view, [hills, scrap])
    assert area is hills and math.dist(at, (0, 0)) <= 3


def test_nor_does_one_that_knows_nearly_all_of_the_view(sample):
    """Flown to the front of 蜀山, 20270101-052653, t=519: #7 knew 0.92 of what was in view and was as good on that grid, so a second map was begun, and travel_to knew no way to the marks."""
    f = np.zeros((600, 800, 3), np.uint8)
    f[384:600, :224] = sample("flown_to_the_hills")
    a, view, by = A.Atlas(), A.read(f), 13
    hills, other = (A.Area(i, codes=part[..., 0] // 80, origin=(A.HERO[1] + by, A.HERO[0] + by), trail=[(0, 0)]) for i, part in zip((160, 7), np.split(sample("flown_to_the_hills_maps"), 2, 1)))
    hills.olive = hills.thin = True
    a.areas = {160: hills, 7: other}
    good, bad = (x.find(view)[1] for x in (hills, other))
    assert abs(good - bad) < A.AHEAD and other.covers(view, (0, 0)) > 0.9
    area, at = a._known(view, [hills, other])
    assert area is hills and math.dist(at, (0, 0)) <= 3


def test_a_map_without_doors_takes_in_one_with_doors():
    one, two = A.Area(1), A.Area(2, doors=[(10, 0), (40, 0)])
    one.absorb(two, (5, 5))
    assert one.doors == [(15, 5), (45, 5)]
    one.absorb(two, (7, 5))
    assert one.doors == [(15, 5), (45, 5)]


@pytest.mark.parametrize("name, wanted", [("saves_title", True), ("saves_load", True), ("saves_save", True), ("menu", True), ("room", False), ("talk", False), ("blue_page", False), ("cave", False)])
def test_the_list_of_saved_games(sample, name, wanted):
    assert A.lists_saves(sample(name)) is wanted and not A.lists_saves(BLACK)


def test_a_loaded_game_makes_no_exit(sample):
    for loaded in (False, True):
        a = looks(A.Atlas(), sample("west_end"), sample("saves_title") if loaded else BLACK, sample("next_place"))
        assert a.area.id == 2 and bool(a.areas[1].exits) is bool(a.areas[2].exits) is not loaded
        looks(a, BLACK, sample("west_end"))  # and what comes after it is an exit again
        assert a.area.id == 1 and a.areas[2].exits


def test_a_scene_that_takes_him_elsewhere_makes_no_exit(sample):
    """He lay down in 永安当, and after a scene in which the screen turned black six times he was in 渝州西南."""
    before, after, talk, room = map(sample, ("west_end", "next_place", "talk", "room"))
    a = looks(A.Atlas(), before, room, talk, BLACK, talk, BLACK, talk, after)
    assert a.area.id == 2 and not a.areas[1].exits and not a.areas[2].exits
    looks(a, BLACK, before)  # and what comes after it is an exit again
    assert a.area.id == 1 and a.areas[2].exits and a.areas[1].exits
    for way in ([talk, BLACK, talk], [BLACK, room, BLACK]):  # by raft, and through a hall
        a = looks(A.Atlas(), before, *way, after)
        assert a.area.id == 2 and a.areas[1].exits == {(0, 0): (2, (0, 0))}


def test_where_he_was_caught_and_sent_back_is_no_exit(sample):
    """The store of 永安当, 20261230-060621, t=1919 to 1924: the screen turned black only once, but with the portrait and the small map still there."""
    seen, fades, dark, out = map(sample, ("store_seen", "store_fades", "sent_out_dark", "sent_out"))
    a = looks(A.Atlas(), seen, fades, BLACK, dark, out)
    assert a.sure and a.area.id == 2 and not a.areas[1].exits and not a.areas[2].exits
    looks(a, BLACK, seen)  # and what comes after it is an exit again
    assert a.area.id == 1 and a.areas[1].exits and a.areas[2].exits


@pytest.mark.parametrize("seconds, exits", [(8, True), (30, False)])
def test_where_he_was_not_seen_for_long_he_has_not_gone_through_an_exit(sample, seconds, exits):
    """From the back door into the store: neither the portrait nor the small map was there for 85 s and more, while he crept past the guards."""
    a = looks(A.Atlas(), sample("west_end"))
    for _ in range(2 * seconds):
        a.look(BLACK, 0.5)
    looks(a, sample("next_place"))
    assert a.area.id == 2 and bool(a.areas[1].exits) is bool(a.areas[2].exits) is exits


def test_in_a_dark_cave_no_ground_is_kept_that_he_has_not_been_near():
    """九顶山, 20261230-065301, t=2646: 37 px light up on each side of him there. It was taken for 50 as on the river, and the strip between was kept as
    ground, with yellow points behind the walls."""
    w = Pal3([place(MAZE, rocks=70)], (160, 160), dark=[0], glow=37)
    a = looks(A.Atlas(), w.capture())
    area = a.area
    area.dark, area.view((0, 0))[:] = False, A.read(w.capture())  # taken for lit at first, as there
    for _ in range(12):  # he goes in leaps of 6 px
        w.at[1] += 6
        a.look(w.capture(), 0.2)
    assert area is a.area and a.pos == (0, 72) and area.dark and A.MOST < area.lit <= 37, area.lit
    far = np.full(area.codes.shape, 999)
    for t in area.trail:
        r, c = area._corner(t)
        far[r : r + A.SIZE[0], c : c + A.SIZE[1]] = np.minimum(far[r : r + A.SIZE[0], c : c + A.SIZE[1]], A._far)
    assert not ((area.codes == A.FLOOR) & (far > 39)).any()


def test_a_place_is_still_dark_when_its_map_becomes_part_of_another():
    """The cave of 九顶山 once more: without that all of it was taken for lit after two fights, and what was only dark was kept as ground."""
    a = A.Atlas()
    for i in (1, 2):
        _walked(a.areas.setdefault(i, A.Area(i, dark=True)), place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -60)))
    a.area, a.pos = a.areas[2], (0, -60)
    a.area.dim, a.area.glowed = True, 5
    a.unite(a.areas[1], a.areas[2], (0, 0))
    assert a.area is a.areas[1] and a.area.dim and a.area.glowed == 5


def _forest(kind: str) -> A.Atlas:
    """Two parts of a dark place, between which he has been sent. On the second, what he had lit on the first is drawn too, as far as it is in view."""
    rocks = np.random.default_rng(3).random((20, 20)) < 0.4
    if kind == "all alike":  # the same every 48 px
        rocks = np.tile(np.array([[1, 0], [0, 0]], bool), (10, 10))
    world = np.where(rocks.repeat(24, 0).repeat(24, 1), A.SOLID, A.FLOOR).astype(np.uint8)
    world[A.widened(world == A.SOLID, 2) & (world == A.FLOOR)] = A.WALL
    a = A.Atlas()
    before = np.zeros(world.shape, bool)
    for i, (x, y) in ((1, (100, 130)), (2, (150, 210))):
        steps = [(x + d, y) for d in range(0, 120, 2)]
        near, seen = np.zeros(world.shape, bool), np.zeros(world.shape, bool)
        for p, q in steps:
            near[q - 17 : q + 18, p - 17 : p + 18] = True
            seen[q - 80 : q + 81, p - 80 : p + 81] = True
        area = a.areas[i] = A.Area(i, trail=[(p - x, q - y) for p, q in steps], dark=True, lit=17, origin=(200 + x, 200 + y))
        if kind == "another floor" and i == 2:
            world = world[::-1, ::-1]
        area.codes = np.pad(np.where(near, world, np.where(before & seen & (world > A.FLOOR), world, A.UNSEEN)), 200).astype(np.uint8)
        before |= near
    if kind != "no way there":
        a.areas[1].exits, a.areas[2].exits = {(110, 0): (2, (0, 0))}, {(0, 0): (1, (110, 0))}
    a.area, a.pos = a.areas[2], (118, 0)
    return a


@pytest.mark.parametrize("kind, one", [("forest", True), ("all alike", False), ("another floor", False), ("no way there", False)])
def test_where_he_is_sent_about_in_the_dark_the_parts_become_one_map(kind, one):
    """The forest of 安宁村, 20261230-131231: flowers sent him from one part to another, and each was on a map of its own, though what he had lit
    before was in view."""
    a = _forest(kind)
    assert a.join(a.area, a.pos, a.area.view(a.pos).copy()) is one
    if one:
        assert set(a.areas) == {1} and a.pos == (168, 80) and not a.area.exits
        assert [(x.start, x.end, x.how) for x in a.area.links] == [((110, 0), (50, 80), "gate")]


def test_parts_of_a_dark_place_that_were_kept_apart_are_put_together(tmp_path):
    a = _forest("forest")
    a.folder = tmp_path
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 9}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert set(b.areas) == {1} and b.area is b.areas[1] and b.pos == (168, 80) and len(b.area.links) == 1


def test_what_is_lit_for_the_first_time_was_not_lit_before():
    w = Pal3([place(MAZE, rocks=70)], (160, 160), dark=[0], glow=20)
    a = looks(A.Atlas(), w.capture())
    a.area.dark = True
    for _ in range(20):
        w.at[1] += 4
        a.look(w.capture(), 0.2)
    assert a.area.dark and not a.area.lit_before().any()


@pytest.mark.parametrize("wide, off, one", [(9, 0, False), (40, 0, True), (40, 20, False)])
def test_two_maps_that_share_little_become_one_only_if_all_of_it_agrees(monkeypatch, wide, off, one):
    """20261230-065301, t=2337: the cave of 九顶山 became one with a look at another place, by 928 px of which 0.81 agreed."""
    a = A.Atlas()
    old, new = (a.areas.setdefault(i, A.Area(i, trail=[(0, 0)])) for i in (1, 2))
    for area, x in ((old, 0), (new, off)):
        area.codes[200:300, 200 : 200 + wide] = A.SOLID
        area.codes[200:230, 200 : 200 + wide] = A.WALL
        area.codes[300 - x : 300, 200 : 200 + wide] = A.FLOOR
    monkeypatch.setattr(a, "_looked_up", lambda view, areas: [])
    monkeypatch.setattr(a, "_surely", lambda view, found: (old, (0, 0)))
    alike, n = old.alike(new, (0, 0)), A._agree(*old._beside(new, (0, 0)))[1]
    assert alike >= A.KNOWN and n == 100 * wide < A.MUCH
    a.area, a.pos = new, (0, 0)
    assert a.join(new, (0, 0), new.view((0, 0)).copy()) is one


def test_travelling_waits_until_it_is_seen_where_he_is():
    exits = {(0, (150, 150, 190, 156)): (1, (320, 480)), (1, (300, 500, 340, 520)): (0, (170, 170))}
    w = Pal3([place(HALLS), place(OTHER)], (170, 285), exits=exits)
    k = kit(w)
    k.hold(["up"], 7)
    k.win.sleep(1)
    assert w.i == 1 and k.atlas.area.id == 2
    k.hold(["down"], 0.5)
    while w.i == 1:
        k.hold(["down"], 0.1)
    assert w.t < w.dark and k.atlas.area.id == 2  # he has just left it, and the screen is still black
    said = k._travel({"place": "#2"})
    assert said.ok and w.i == 1 and "走出去了" in said.text, said.text
    w.indoors = True
    before = list(w.log)
    said = k._travel({"place": "#2"})
    assert not said.ok and said.text.startswith("没有走") and "不知道人现在在哪里" in said.text and w.log == before


def _quick(to) -> tuple:
    """Two places that do not look alike, the next one there at once, where the keys that led him out lead him back. `to`: where he comes in,
    6 px before the way out if it is (320, 312)."""
    hall = place([(250, 300, 380, 345), (250, 300, 275, 460), (355, 300, 380, 400), (300, 370, 330, 460)])
    exits = {(0, (150, 150, 190, 156)): (1, to), (1, (300, 300, 340, 306)): (0, (170, 170))}
    w = Pal3([place(HALLS), hall], (170, 285), exits=exits)
    w.load = 0.0
    return kit(w), w


def test_he_does_not_walk_back_out_of_a_place_that_is_there_at_once():
    """20261229-123701, t=2487.8: the small map was open all the time, and 0.45 s later he was on the way back."""
    k, w = _quick((320, 312))
    k.hold(["up"], 4.9)
    while w.i == 0:
        k.hold(["up"], 0.05)
    k.win.sleep(1)
    assert k.atlas.area.id == 2 and w.visits == [0, 1]
    k.hold(["up"], 0.3)
    k.win.sleep(1)
    assert w.i == 0 and k.atlas.area.id == 1
    w.visits = [0]
    said = k._travel({"place": "#2"})
    assert said.ok and w.visits == [0, 1] and k.atlas.area.id == 2, (said.text, w.visits)


def test_nor_when_he_did_not_know_of_the_exit():
    """20261228-194018, t=64.3, and 20261228-211726, t=800.1: so it was with explore."""
    k, w = _quick((320, 312))
    k._go((0, -133))
    k.win.sleep(1)
    assert w.visits == [0, 1] and k.atlas.area.id == 2 and not w.down, w.visits


def test_it_says_so_if_he_came_back_all_the_same(monkeypatch):
    k, w = _quick((320, 312))
    k._go((0, -133))
    k.win.sleep(1)
    k.hold(["up"], 0.3)
    k.win.sleep(1)
    assert w.visits == [0, 1, 0] and k.atlas.area.id == 1

    def taken_back() -> bool:
        w.i, w.at = 0, [170.0, 170.0]
        k.win.sleep(1)
        return k.atlas.sure

    monkeypatch.setattr(k, "_found", taken_back)
    ok, said = k._leave(next(iter(k.atlas.area.exits)))
    assert not ok and w.visits == [0, 1, 0, 1] and "可能出去又回来了" in said, said


def test_an_exit_with_a_choice_is_kept_as_one(sample, tmp_path):
    """The raft of 渝州: a box asks whether he wants to go. If the next time none comes up, it is an exit like others."""
    south, north, asks = map(sample, ("south_bank", "north_bank", "choice_yes"))
    a = looks(A.Atlas(tmp_path), south, asks, BLACK, north)
    assert a.area.id == 2 and all(x.by_choice(p) for x in a.areas.values() for p in x.exits)
    a.save()
    b = A.Atlas(tmp_path)
    assert b.areas[1].chosen == a.areas[1].chosen != set()
    looks(b, north, BLACK, south)
    assert b.area.id == 1 and not b.areas[1].chosen and not b.areas[2].chosen
    c = looks(A.Atlas(), south, asks, south, BLACK, north)  # he said no, and went on foot
    assert c.area.id == 2 and not c.areas[1].chosen


@pytest.mark.parametrize("chosen", [False, True])
def test_where_a_choice_took_him_over_it_says_so(sample, chosen):
    """20261229-191043, t=2592.7: it only said that no side led out."""
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    area = k.atlas.area
    k.atlas.areas[2], area.exits = A.Area(2, trail=[(0, 0)]), {(0, -40): (2, (0, 0))}
    area.chosen = {(0, -40)} if chosen else set()
    ok, said = k._leave((0, -40))
    assert not ok and "都没有换地方" in said and ("出现过选项" in said) is chosen, said
    assert ("经过选项" in k._draw(area)[1]) is chosen
    real = w.capture
    w.capture = lambda: sample("choice_yes") if w.at[1] < 247 else real()
    k._go((0, 0))
    ok, said = k._leave((0, -40))
    assert not ok and "出现了选项，没有去选" in said and ("上次" in said) is chosen, said


def test_beside_the_way_in_it_says_how_to_go_on_all_the_same():
    k = kit(Pal3([place(HALLS)], (170, 285)))
    k.atlas.area.exits = {p: (1, p) for p in k.atlas.area.open_ends(k.atlas.pos)}
    said = k._explore({})
    assert not said.ok and "填了 x、y 才去" in said.text


# --- maps that an earlier program has kept -----------------------------------------------------------------------------------------
def _walked(area: A.Area, codes: np.ndarray, start, steps, by=(0, 0)) -> None:
    """Paint the place onto the map as he goes along these steps; `start` is where (0, 0) of the map lies in the place."""
    full = np.pad(codes, 200, constant_values=A.SOLID)
    for x, y in steps:
        r, c = y + start[1] + 200 - A.HERO[0], x + start[0] + 200 - A.HERO[1]
        view, at = full[r : r + A.SIZE[0], c : c + A.SIZE[1]], (x + by[0], y + by[1])
        area.view(at)[:] = view
        area.trail.append(at)


def _line(*points) -> list:
    out = []
    for (x, y), (x2, y2) in zip(points, points[1:]):
        n = max(abs(x2 - x), abs(y2 - y)) // 3
        out += [(x + (x2 - x) * i // n, y + (y2 - y) * i // n) for i in range(n)]
    return out


def _spoiled() -> A.Atlas:
    """Two places; he left the first at (0, -130) and the second was drawn onto its map there as well, 5 px off."""
    one, two = place(HALLS, rocks=70), place([(380, 150, 420, 420), (150, 150, 420, 190), (250, 250, 420, 270)], rocks=70)
    a = A.Atlas()
    first, second = a.areas.setdefault(1, A.Area(1, "甲")), a.areas.setdefault(2, A.Area(2, "乙"))
    _walked(first, one, (170, 285), _line((230, 115), (230, -115), (0, -115), (0, -130)))
    _walked(second, two, (400, 400), _line((0, 0), (0, -100)))
    _walked(first, two, (400, 400), _line((0, 0), (0, -230), (-200, -230)), (5, -130))
    first.exits, second.exits = {(0, -130): (2, (0, 0))}, {(0, 0): (1, (0, -130))}
    first.marks = {"甲的": (230, 0), "乙的": (-195, -360)}
    a.area, a.pos = first, first.trail[-1]
    return a


def test_a_place_that_was_drawn_onto_another_map_is_taken_off_it():
    a = _spoiled()
    was = a.areas[1].codes.copy(), a.areas[1].origin
    mend(a)
    one, two = a.areas[1], a.areas[2]
    assert a.area is two and math.dist(a.pos, (-198, -230)) < 4
    assert set(one.marks) == {"甲的"} and math.dist(two.marks["乙的"], (-200, -230)) < 3
    assert (one.view((-100, -360))[60:100, 60:110] == A.UNSEEN).mean() > 0.9 and two.codes[two.origin[1] - 230, two.origin[0] - 150] == A.FLOOR
    y, x = was[1][1], was[1][0] + 230  # what is of the first place is as it was
    assert (one.view((230, 0)) == was[0][y - A.HERO[0] : y - A.HERO[0] + A.SIZE[0], x - A.HERO[1] : x - A.HERO[1] + A.SIZE[1]]).mean() > 0.9
    assert one.exits == {(0, -130): (2, (0, 0))} and two.exits == {(0, 0): (1, (0, -130))}


def test_a_place_is_taken_off_another_map_even_if_he_was_there_only_briefly():
    """Of 2237 steps on the map of the south bank of 渝州 80 were on the north bank: too few of the steps that were looked up."""
    a = _spoiled()
    one = a.areas[1]
    one.trail = [t for t in one.trail if t[0] > 150] * 70 + one.trail  # far from the exit
    mend(a)
    assert a.area is a.areas[2] and not any(t[1] < -200 for t in one.trail) and any(math.dist(t, (110, -115)) < 4 for t in one.trail)


def test_a_map_that_was_wrongly_taken_for_dark_is_lit_again():
    a = A.Atlas()
    one = a.areas.setdefault(1, A.Area(1, dark=True))
    _walked(one, place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -115), (230, -115)))
    k = kit(Pal3([place(MAZE, rocks=70)], (160, 160), dark=[0]))  # and one that is dark
    k._go((60, 0))
    two = a.areas[2] = k.atlas.area
    assert two.dark
    mend(a)
    assert not one.dark and two.dark


def test_maps_of_the_last_program_are_only_lit_again(tmp_path):
    """A town was taken for dark by the last program. The rest it had right, and to go through all of it once more took 51 s."""
    a = A.Atlas(tmp_path)
    one, two = a.areas.setdefault(1, A.Area(1, dark=True)), a.areas.setdefault(2, A.Area(2))
    _walked(one, place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -115), (230, -115)))
    two.view((0, 0))[60:100, 60:100], two.trail = A.WALL, [(0, 0), (2, 0)]  # hardly seen yet
    a.area = one
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 4}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert not b.areas[1].dark and not b.areas[2].dark and b.changed
    assert all((b.areas[i].view((0, 0)) == a.areas[i].view((0, 0))).all() for i in (1, 2))
    seen = np.zeros(one.codes.shape, bool)  # and a dark place, of which a story had lit a part, stays dark
    for x, y in one.trail:
        seen[y + one.origin[1] - A.GLOW : y + one.origin[1] + A.GLOW, x + one.origin[0] - A.GLOW : x + one.origin[0] + A.GLOW] = True
    one.codes[(one.codes == A.FLOOR) & ~seen] = A.UNSEEN
    one.dark = True
    a.save()
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 4}), encoding="utf-8")
    assert A.Atlas(tmp_path).areas[1].dark


def test_a_dark_place_that_was_kept_as_lit_becomes_one_with_the_map_begun_after_a_scene(sample, tmp_path):
    """大渡口: #17 had two steps and 14000 px of ground that was only dark; after the scene #18 was begun, with an exit to the same spot."""
    a = looks(A.Atlas(tmp_path), sample("before_ferry"), BLACK, sample("ferry_dark"))
    one, two = a.areas[1], a.areas[2]
    two.dark, two.view((0, 0))[:], two.name = False, A.read(sample("ferry_dark")), "大渡口"  # as it was kept
    for i, name in ((3, "ferry_again"), (4, "nine_dark")):  # and another dark place with an exit there, which is none of this
        b = looks(A.Atlas(), sample(name))
        b.area.id, a.areas[i] = i, b.area
        b.area.trail, b.area.exits = [(0, 0), (2, 0), (4, 0)], {(0, 0): (1, (10, 0))}
        one.exits[10 * i, 0] = i, (0, 0)
    a.area, a.pos = two, (1, 1)
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 4}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert sorted(b.areas) == [1, 3, 4] and b.areas[3].name == "大渡口" and b.areas[3].dark and not b.areas[1].dark
    assert b.area is b.areas[3] and math.dist(b.pos, (9, 6)) < 3 and b.changed
    assert [i for i, _ in b.areas[1].exits.values()] == [3, 4] and len(b.areas[3].exits) == 1
    seen, there = b.areas[3].view((0, 0)), a.areas[3].view((0, 0))
    assert (seen == there)[there != A.UNSEEN].all() and (seen == A.FLOOR).sum() < 4000


def test_a_lit_map_with_few_steps_is_not_taken_for_dark():
    """Little is drawn far from him on it, as on that of a dark place, but nowhere does the light end."""
    codes = np.full((700, 700), A.FLOOR, np.uint8)
    codes[340:380, 440:480], codes[343:377, 443:477] = A.WALL, A.SOLID
    a = A.Atlas()
    one = a.areas.setdefault(1, A.Area(1))
    _walked(one, codes, (400, 400), _line((0, 0), (12, 0)))
    was = one.codes.copy()
    mend(a)
    assert not one.dark and (one.codes == was).all()


def test_scraps_of_another_place_are_swept_off_a_map():
    a = A.Atlas()
    one = a.areas.setdefault(1, A.Area(1, "甲"))
    _walked(one, place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -115), (230, -115)))
    own = list(one.trail)
    one.view((-240, 40))  # room for them
    codes = one.codes.copy()
    r, c = one.origin[1] + 40, one.origin[0] - 240
    one.codes[r : r + 12, c : c + 30], one.codes[r + 12 : r + 14, c : c + 30] = A.SOLID, A.FLOOR
    one.trail += _line((-235, 60), (-235, 90))
    mend(a)
    assert (one.codes[r - 5 : r + 20, c - 5 : c + 40] == A.UNSEEN).all() and one.trail == own
    assert (one.codes == codes).mean() > 0.99


def _town() -> np.ndarray:
    """Open ground with houses on it, but not on the way he takes."""
    out = np.full((700, 700), A.FLOOR, np.uint8)
    out[:60] = out[560:] = out[:, :60] = out[:, 560:] = A.SOLID
    rng = np.random.default_rng(3)
    for _ in range(90):
        (x, y), (w, h) = rng.integers(60, 520, 2), rng.integers(14, 40, 2)
        if not (x - 12 < 400 < x + w + 12 and y + h > 150 or y - 12 < 170 < y + h + 12 and x < 420):
            out[y : y + h, x : x + w] = A.WALL
            out[y + 4 : y + h - 4, x + 4 : x + w - 4] = A.SOLID
    return out


def test_it_is_taken_off_a_map_that_was_taken_for_dark_as_well():
    """There no ground was drawn over the teal, as with the north bank of 渝州 on the map of the south bank."""
    a, next_place = A.Atlas(), _town()
    one, two = a.areas.setdefault(1, A.Area(1, "甲")), a.areas.setdefault(2, A.Area(2, "乙"))
    _walked(one, place(HALLS, rocks=70), (170, 285), _line((230, 115), (230, -115), (0, -115), (0, -130)))
    one.view((5, -360)), one.view((-200, -360))  # room for it
    one.codes[one.codes == A.UNSEEN] = A.SOLID
    _walked(two, next_place, (400, 400), _line((0, 0), (0, -230), (-200, -230)))
    two.exits = {(0, 0): (1, (0, -130))}
    full = np.pad(next_place, 200, constant_values=A.SOLID)
    for t in [(x + 5, y - 130) for x, y in two.trail]:
        r, c = t[1] + 130 + 400 + 200 - A.HERO[0], t[0] - 5 + 400 + 200 - A.HERO[1]
        view, here = full[r : r + A.SIZE[0], c : c + A.SIZE[1]], one.view(t)
        here[view != A.FLOOR] = view[view != A.FLOOR]
        one.trail.append(t)
    one.exits, one.dark = {(0, -130): (2, (0, 0))}, True
    a.area, a.pos = one, one.trail[-1]
    mend(a)
    assert a.area is a.areas[2] and math.dist(a.pos, (-198, -230)) < 4
    assert not any(t[1] < -200 for t in one.trail) and any(math.dist(t, (110, -115)) < 4 for t in one.trail)


def _in_the_dark(area: A.Area, codes: np.ndarray, start, steps) -> None:
    """As a dark place was kept when it was taken for one that is lit: ground wherever he had not been near."""
    _walked(area, codes, start, steps)
    near = np.zeros(area.codes.shape, bool)
    for x, y in steps:
        r, c = y + area.origin[1], x + area.origin[0]
        near[r - 17 : r + 18, c - 17 : c + 18] = True
    area.codes[(area.codes > A.FLOOR) & ~near] = A.FLOOR


def test_maps_of_a_dark_place_that_were_kept_as_lit_become_one_with_the_lit_one():
    """九龙坡 had the maps #7 to #15, and the mark was on #9, to which no way led: all agreed by 0.01 to 0.20 with #15, the lit one."""
    a = A.Atlas()
    one, two, three, four, five = (a.areas.setdefault(i, A.Area(i, n)) for i, n in ((1, "甲"), (2, "九龙坡"), (3, ""), (4, ""), (5, "")))
    _walked(one, place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -115), (230, -115)))
    _in_the_dark(two, _town(), (300, 300), _line((0, 0), (60, 0)))
    _in_the_dark(three, _town(), (480, 250), _line((0, 0), (0, 80)))
    _walked(four, _town(), (400, 380), _line((-60, -60), (60, -60), (60, -210)))
    _walked(four, _town(), (400, 380), _line((60, -210), (-200, -210)), (1, 1))  # he was lost by 1 px on the way
    _in_the_dark(five, place(MAZE, rocks=70), (160, 160), _line((0, 0), (0, 140), (80, 140)))  # another place
    two.marks, one.exits = {"圆阵": (30, 0)}, {(230, -115): (2, (0, 0))}
    two.exits, three.exits = {(0, 0): (1, (230, -115)), (57, 0): (3, (0, 0))}, {(0, 0): (2, (57, 0))}
    a.area, a.pos = three, (0, 30)
    known, origin = four.codes.copy(), four.origin
    assert max(four.alike(two, (-100, -80)), four.alike(three, (80, -130))) < 0.3 and not two.dark
    mend(a)
    assert sorted(a.areas) == [1, 4, 5] and four.name == "九龙坡" and not four.dark and five.dark
    assert math.dist(four.marks["圆阵"], (-70, -80)) < 3 and a.area is four and math.dist(a.pos, (80, -100)) < 3
    (i, p), = one.exits.values()
    (q, to), = four.exits.items()
    assert i == 4 and math.dist(p, (-100, -80)) < 3 and math.dist(q, (-100, -80)) < 3 and to == (1, (230, -115))
    r, c = four.origin[1] - origin[1], four.origin[0] - origin[0]
    now = four.codes[r : r + known.shape[0], c : c + known.shape[1]]
    assert (now == known)[known != A.UNSEEN].mean() > 0.99  # what was seen in the light stays
    r, c = five.origin[1], five.origin[0]
    assert five.codes[r, c - 40] == A.UNSEEN and (five.codes[r - 8 : r + 9, c - 8 : c + 9] != A.UNSEEN).all()


def test_ground_past_the_edge_of_the_games_map_is_taken_away_and_a_court_stays():
    codes = np.pad(place(HALLS)[:, :460], ((0, 0), (0, 240)), constant_values=A.FLOOR)
    a = A.Atlas()
    one = a.areas.setdefault(1, A.Area(1))
    _walked(one, codes, (400, 285), _line((0, 0), (0, -115), (-100, -115)))
    r, c = one.origin[1], one.origin[0]
    assert one.codes[r - 50, c + 75] == A.FLOOR
    court = one.codes[r - 125 : r - 105, c - 100 : c].copy()
    mend(a)
    assert (one.codes[r - 100 : r + 30, c + 64 : c + 80] == A.UNSEEN).all() and (one.codes[r - 125 : r - 105, c - 100 : c] == court).all()


def test_where_the_games_map_ends_it_does_not_go_on():
    """The way runs out of the map beyond an exit, with no wall across it."""
    k = kit(Pal3([place(HALLS)[:, :350]], (320, 170)))
    k.win.sleep(1)
    ends = k.atlas.area.open_ends(k.atlas.pos)
    assert ends and all(p[0] < 20 for p in ends), ends


# --- exploring where the player points ----------------------------------------------------------------------------------------------
def _on_map(k, p) -> dict:
    """The point of the large map that stands for this place."""
    k._view({})
    _, (x0, y0), by = k._shown
    return {"x": (p[0] - x0 + 0.5) * by, "y": (p[1] - y0 + 0.5) * by}


def test_he_does_not_explore_away_from_where_the_player_points():
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    ends = k.atlas.area.open_ends(k.atlas.pos)
    assert ends and all(p[1] < -40 for p in ends)
    said = k._explore(_on_map(k, (0, 60)))
    assert not said.ok and "那个方向没有黄点" in said.text and w.at == [170, 285], said.text
    assert math.dist(w.at, (170, 285)) == 0 and k._explore(_on_map(k, ends[0])).ok


def _goals(k, monkeypatch) -> list:
    out, go = [], k._go
    monkeypatch.setattr(k, "_go", lambda goal: (out.append(goal), go(goal))[1])
    return out


def test_he_does_not_explore_out_through_an_exit_he_knows(monkeypatch):
    k = kit(Pal3([place(HALLS)], (170, 285)))
    goals = _goals(k, monkeypatch)
    k._explore({})
    first, then = goals[0], next(g for g in goals if math.dist(g, goals[0]) > 45)

    w = Pal3([place(HALLS)], (170, 285))  # there on the way
    k = kit(w)
    k.atlas.area.exits = {then: (1, then)}
    goals = _goals(k, monkeypatch)
    said = k._explore(_on_map(k, first))
    assert goals[0] == first and all(math.dist(g, then) > A.SAME_EXIT for g in goals) and "已知的出口" in said.text, (goals, said.text)

    k = kit(Pal3([place(HALLS)], (170, 285)))  # there from the start
    ends = k.atlas.area.open_ends(k.atlas.pos)
    k.atlas.area.exits = {p: (1, p) for p in ends}
    beside = max(((ends[0][0] + x, ends[0][1] + y) for x in (-50, 0, 50) for y in (-50, 0, 50)), key=lambda p: min(math.dist(p, q) for q in ends))
    goals = _goals(k, monkeypatch)
    assert k._explore(_on_map(k, beside)).text.startswith("没有走") and not goals
    k._explore(_on_map(k, ends[0]))  # the player points right at it
    assert goals


def test_the_exit_where_a_saved_game_began_is_removed():
    a = A.Atlas()
    one, two = a.areas.setdefault(1, A.Area(1, "甲")), a.areas.setdefault(2, A.Area(2, "乙"))
    _walked(one, place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -115), (230, -115)))
    _walked(two, place(MAZE, rocks=70), (160, 160), _line((0, 0), (0, 140), (80, 140)))
    one.exits = {(230, -115): (2, (0, 0)), (110, -115): (2, (80, 140))}
    two.exits = {(0, 0): (1, (230, -115)), (80, 140): (1, (110, -115))}
    mend(a)
    assert one.exits == {(230, -115): (2, (0, 0))} and two.exits == {(0, 0): (1, (230, -115))}


def test_the_exit_where_a_scene_took_him_is_removed():
    """Both places were known before, by another way, and he has walked along the road far past where the scene ended."""
    a = A.Atlas()
    one, two, three = (a.areas.setdefault(i, A.Area(i, n)) for i, n in ((1, "甲"), (2, "乙"), (3, "丙")))
    _walked(one, place(MAZE, rocks=70), (160, 160), _line((0, 0), (0, 140), (80, 140)))
    _walked(two, place(OTHER, rocks=70), (320, 480), _line((0, 0), (0, -160), (180, -160)))
    _walked(three, place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -115), (230, -115)))
    one.exits = {(80, 140): (2, (0, 0)), (0, 0): (3, (110, -115))}
    two.exits = {(0, 0): (1, (80, 140)), (180, -160): (3, (0, 0))}
    three.exits = {(0, 0): (2, (180, -160)), (110, -115): (1, (0, 0))}
    mend(a)
    assert one.exits == {(80, 140): (2, (0, 0))} and two.exits == {(0, 0): (1, (80, 140)), (180, -160): (3, (0, 0))}
    assert three.exits == {(0, 0): (2, (180, -160))}


def test_the_exits_to_a_place_he_was_only_sent_to_are_removed(tmp_path):
    """永安当: #1 had two exits to #41, one look at its store, and he had walked on across both spots. An exit at the end of a way stays."""
    a = A.Atlas(tmp_path)
    one, two, three = (a.areas.setdefault(i, A.Area(i)) for i in (1, 2, 3))
    _walked(one, place(HALLS, rocks=70), (170, 285), _line((0, 0), (0, -115), (230, -115)))
    for area in (two, three):
        _walked(area, place(OTHER, rocks=70), (320, 480), [(0, 0)])
    one.exits, two.exits, three.exits = {(0, -60): (2, (0, 0)), (110, -115): (2, (0, 0)), (230, -115): (3, (0, 0))}, {(0, 0): (1, (110, -115))}, {(0, 0): (1, (230, -115))}
    a.area = one
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": 7}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    assert b.areas[1].exits == {(230, -115): (3, (0, 0))} and not b.areas[2].exits and b.areas[3].exits and b.changed


def _kept(area: A.Area, picture: np.ndarray) -> None:
    """A map as it was kept: its codes, and beside them where he has walked."""
    area.codes, area.origin = picture[..., 0] // 80, (0, 0)
    area.doubts = np.zeros_like(area.codes)
    area.trail = [(int(x), int(y)) for y, x in np.argwhere(picture[..., 1])]
    area.dark, area.lit = True, A.ABOARD


@pytest.mark.parametrize("known", [7, 8])
def test_ground_that_was_only_dark_is_taken_off_the_map_of_a_cave(sample, tmp_path, known):
    """九顶山, 20261230-082526: #50 was kept as if the light reached as far as on a river, with ground all around it behind the solid ground. #12 is
    a stretch of a river, where it does."""
    a = A.Atlas(tmp_path)
    cave, river = a.areas.setdefault(50, A.Area(50)), a.areas.setdefault(12, A.Area(12))
    _kept(cave, sample("cave_far_lit_map"))
    _kept(river, sample("river_far_lit_map"))
    a.area = cave
    a.save()
    file = tmp_path / "atlas.json"
    file.write_text(json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"mended": known}), encoding="utf-8")
    b = A.Atlas(tmp_path)
    one, two = b.areas[50], b.areas[12]
    off = lambda m, by: np.array([[p[0] + by[0], p[1] + by[1]] for p in m.trail])  # noqa: E731
    ys, xs = np.nonzero(one.codes == A.FLOOR)
    steps = off(one, one.origin)
    far = np.array([np.abs(steps - (x, y)).max(1).min() for y, x in zip(ys[::7], xs[::7])])
    assert 30 <= one.lit <= 37 and far.max() <= 37 and b.changed, (one.lit, far.max())
    part = one.codes[one.origin[1] :, one.origin[0] :][: cave.codes.shape[0], : cave.codes.shape[1]]
    assert (part == cave.codes)[cave.codes > A.FLOOR].all(), "walls and solid ground stay"
    assert two.lit == A.ABOARD and (two.codes == A.FLOOR).sum() == (river.codes == A.FLOOR).sum()


def test_maps_are_mended_once(tmp_path):
    a = _spoiled()
    a.folder = tmp_path
    a.save()
    file = tmp_path / "atlas.json"
    about = json.loads(file.read_text(encoding="utf-8"))
    assert about.pop("mended") and A.Atlas(tmp_path).area.id == 1  # not touched
    file.write_text(json.dumps(about), encoding="utf-8")  # as the earlier program kept it
    a = A.Atlas(tmp_path)
    assert a.area.id == 2 and a.changed
    a.save()
    assert A.Atlas(tmp_path).area.id == 2 and not A.Atlas(tmp_path).changed
    about = json.loads(file.read_text(encoding="utf-8"))
    file.write_text(json.dumps(about | {"mended": True}), encoding="utf-8")  # by the first mend.py, which knew less
    assert A.Atlas(tmp_path).changed


def _glimpse(codes: np.ndarray, x: int, y: int) -> np.ndarray:
    return codes[y - A.HERO[0] : y - A.HERO[0] + A.SIZE[0], x - A.HERO[1] : x - A.HERO[1] + A.SIZE[1]].copy()


def _store() -> np.ndarray:
    """Rooms and passages in solid ground."""
    ground, rng = np.zeros((700, 700), bool), np.random.default_rng(4)
    for _ in range(70):
        (x, y), (w, h) = rng.integers(60, 560, 2), rng.integers(16, 70, 2)
        ground[y : y + h, x : x + w] = True
    return np.where(ground, A.FLOOR, np.where(A.widened(ground, 5), A.WALL, A.SOLID)).astype(np.uint8)


def test_glimpses_of_one_place_become_one_map():
    """In the store of 永安当 there is no small map but for a moment each time he is caught: 20 maps of a few rooms, as two of the same room
    hid each other from then on."""
    a, codes = A.Atlas(), _store()
    first, far, between = (300, 170), (380, 170), (340, 170)
    for x, y in (first, far, between, first, far):
        for _ in range(6):
            a.take(_glimpse(codes, x, y))
        a.settle()
        for _ in range(9):
            a.take(None)
        if (x, y) == far and len(a.areas) == 2:
            assert not a.areas[1].knows(_glimpse(codes, *far), (80, 0))
    assert len(a.areas) == 1 and a.area is a.areas[1] and a.pos == (80, 0) and not a.area.exits


def test_he_is_not_taken_to_be_where_the_search_ends():
    """He is 44 px from where he was last seen, a bit farther than is searched: 40 px off fitted well enough, and the map was spoiled."""
    a, codes = A.Atlas(), _store()
    for x in (300, 388, 344, 300):
        for _ in range(6):
            a.take(_glimpse(codes, x, 170))
        a.settle()
        for _ in range(9):
            a.take(None)
    assert (a.area.id, a.pos) in ((1, (0, 0)), (2, (-88, 0)))


def test_two_places_with_a_room_alike_stay_two():
    """Both maps show what he sees equally well, but around it they differ: then it is not clear where he is, and they are not one."""
    here = _town()
    there = np.rot90(_town()).copy()
    room = slice(170 - A.HERO[0], 170 - A.HERO[0] + A.SIZE[0]), slice(300 - A.HERO[1], 300 - A.HERO[1] + A.SIZE[1])
    there[room] = here[room]
    a = A.Atlas()
    for i, codes in ((1, here), (2, there)):
        a.areas[i] = A.Area(i)
        _walked(a.areas[i], codes, (300, 170), [(x, y) for x in range(-80, 90, 20) for y in range(-60, 70, 20)])
    view = _glimpse(here, 300, 170)
    assert min(a.areas[i].find(view)[1] for i in (1, 2)) > A.TWINS
    assert a._known(view, list(a.areas.values())) is None and len(a.areas) == 2


def _meadow(monkeypatch) -> tuple:
    """九顶山: open ground with trees on it, of which a large square is drawn around him; the rest is bluish."""
    import fake_pal3

    night = 9
    monkeypatch.setattr(fake_pal3, "INK", {A.FLOOR: (177, 105, 38), A.WALL: (10, 116, 121), A.SOLID: (10, 116, 121), night: (30, 50, 100)})
    codes, rng = place([(120, 120, 580, 560)]), np.random.default_rng(6)
    for _ in range(34):
        (x, y), (w, h) = rng.integers(140, 550, 2), rng.integers(8, 20, 2)
        if math.dist((x + w / 2, y + h / 2), (330, 330)) > 25:
            codes[y : y + h, x : x + w] = codes[y + 3 : y + h + 3, x - 3 : x + w // 2] = A.SOLID
    w = Pal3([codes], (330, 330), dark=[0], glow=50)
    w.night = night
    k = kit(w)
    k.win.sleep(0.5)
    return k, w


def test_open_ground_that_lights_up_as_he_goes_is_explored(monkeypatch):
    """More than the caves show was drawn at first, so it was taken for all there is: no way to go on, and a new map after each fight."""
    k, w = _meadow(monkeypatch)
    a = k.atlas
    assert a.area.grows and a.area.wide and not a.area.dark and a.area.all_ends(a.pos)
    for n in range(6):
        if not k._explore({}).ok:
            break
        for _ in range(12):
            a.take(None)
        a.look(w.capture())
        assert a.sure and len(a.areas) == 1 and off(k, w, (330, 330)) < 7, (n, a.pos, w.at)
    assert not a.area.dark and 40 <= a.area.lit <= 50 and max(math.dist(p, (0, 0)) for p in a.area.trail) > 80


def test_in_a_winding_cave_he_is_found_by_its_walls(monkeypatch):
    """The long cave of 蓬莱: how far it is drawn is much the same all the way. He was found by that, as on open ground, and lost 80 px."""
    import fake_pal3

    night = 9
    monkeypatch.setattr(fake_pal3, "INK", {A.FLOOR: (177, 105, 38), A.WALL: (10, 116, 121), A.SOLID: (10, 116, 121), night: (30, 50, 100)})
    winds = [(x, 300 + round(7 * math.sin(x / 28)), x + 4, 346 + round(7 * math.sin(x / 33))) for x in range(100, 420, 4)]
    w = Pal3([place([(100, 300, 152, 420), *winds])], (126, 400), dark=[0], glow=28)
    w.night = night
    k = kit(w)
    k.win.sleep(0.5)
    for _ in range(2):
        k._explore({})
    assert w.at[0] > 250 and off(k, w, (126, 400)) < 3 and len(k.atlas.areas) == 1, (k.atlas.pos, w.at)
    assert k.atlas.area.grows and not k.atlas.area.wide


def test_a_town_is_not_taken_for_ground_that_lights_up(sample):
    for name in ("street", "north", "bar", "west_end", "cave", "castle_gate", "quay", "town_south"):
        assert not A.lit_square(A.read(sample(name))), name


def test_going_to_and_fro_a_new_map_is_still_looked_up_later(monkeypatch):
    """The beach of 蓬莱, 20261230-052023, t=1029: in its first corner it was like other places. There he went to and fro for a minute, and when he
    came to where it could be told it was no longer looked up, so it had two maps for good."""
    place_ = np.pad(place(HALLS, rocks=70), 200, constant_values=A.SOLID)

    def view(x: int, y: int) -> np.ndarray:
        r, c = y + 485 - A.HERO[0], x + 370 - A.HERO[1]
        return place_[r : r + A.SIZE[0], c : c + A.SIZE[1]].copy()

    a, tried = A.Atlas(), []
    a.areas[1] = A.Area(1, "旧图", trail=[(0, 0)])
    monkeypatch.setattr(a, "join", lambda area, p, view: tried.append(p))
    monkeypatch.setattr(a, "_known", lambda view, areas: None)
    for _ in range(30):
        for p in (*_line((0, 0), (0, -30)), *_line((0, -30), (0, 0))):
            assert a.take(view(*p))
            a.settle()
    assert a.area.id == 2 and a.area.walked < 50 and len(tried) < 3
    del tried[:]
    for p in _line((0, 0), (0, -115), (230, -115)):
        assert a.take(view(*p))
        a.settle()
    assert len(tried) > 8 and tried[-1][0] > 180


def test_teal_upon_teal_does_not_make_two_places_one(monkeypatch):
    """A ledge of 九顶山, 20261230-065301, t=2094, was to become one with the passage behind the beach of 蓬莱: they agreed by 0.99 on 6500 px, as
    nearly all of it was teal, with hardly a wall."""
    a = A.Atlas()
    for i in (1, 2):
        area = a.areas[i] = A.Area(i, trail=[(0, 0)])
        area.codes[200:300, 200:300] = A.SOLID
        area.codes[298:300, 200:230] = A.WALL
    old, new = a.areas[1], a.areas[2]
    monkeypatch.setattr(a, "_looked_up", lambda view, areas: [(0.9, 1, (0, 0), 0.8, 0.9)])
    monkeypatch.setattr(a, "_surely", lambda view, found: None)
    a.area, a.pos = new, (0, 0)
    assert old.alike(new, (0, 0)) > 0.99 and A._agree(*old._beside(new, (0, 0)))[1] > A.MUCH and not a.join(new, (0, 0), new.view((0, 0)).copy())
    for area in (old, new):  # with walls it is another matter
        area.codes[200:206, 200:300] = A.WALL
    assert a.join(new, (0, 0), new.view((0, 0)).copy()) and list(a.areas) == [1]


@pytest.mark.parametrize("twice", [False, True])
def test_a_new_map_becomes_one_with_the_old_one_when_one_look_does_not_tell(monkeypatch, twice):
    """The beach of 蓬莱 once more: in every single look it was like the bow of a ship as well. All of the new map was like one of the old ones only."""
    halls, other = place(HALLS, rocks=70), place(MAZE, rocks=70)
    a = A.Atlas()
    for i, codes, start in ((1, halls, (170, 285)), (2, other, (160, 160)), *([(3, halls, (170, 285))] if twice else [])):
        _walked(a.areas.setdefault(i, A.Area(i)), codes, start, _line((0, 0), (0, -115), (230, -115)))
    new = a.areas[4] = A.Area(4, marks={"箱子": (0, -20)})
    _walked(new, halls, (170, 200), _line((0, 0), (0, -30), (40, -30)))
    a.area, a.pos = new, (40, -30)
    monkeypatch.setattr(a, "_surely", lambda view, found: None)
    assert a.join(new, a.pos, new.view(a.pos).copy()) is not twice
    if twice:
        assert sorted(a.areas) == [1, 2, 3, 4]
    else:
        assert sorted(a.areas) == [1, 2] and a.area.id == 1 and math.dist(a.pos, (40, -115)) < 3 and math.dist(a.area.marks["箱子"], (0, -105)) < 3


def test_a_way_across_teal_does_not_make_two_places_one(sample):
    """霹雳堂总舵, 20261230-095811, t=1651: he came into the eastern part, which begins like the western one with a way across teal, and was thought to
    be back at the start of that. Of all in view 0.89 was the same, but the way there is broader, and of the walls it was 0.62."""
    a = looks(A.Atlas(), *(sample(f"olive_way_{i}") for i in range(5)))
    first = a.area
    for _ in range(3):
        a.look(BLACK)
    looks(a, sample("olive_way_east"))
    assert a.sure and a.area is not first and len(a.areas) == 2
