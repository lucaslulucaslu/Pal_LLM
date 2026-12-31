"""From one level to another: where he has jumped, climbed or gone through a house once, the program finds the way again."""

import math

import numpy as np
import pytest
from fake_pal3 import FLOOR, WALL, Pal3, place
from test_on_the_way import Pier

from games.pal3 import atlas as A
from games.pal3.kit import Kit

LEVELS = [(150, 150, 260, 200), (150, 214, 260, 270), (150, 284, 260, 330)]  # one below the other, with an edge in between


def world(**more) -> tuple[Kit, Pal3]:
    w = Pal3([place(LEVELS)], (170, 175), **more)
    w.jumps = {(0, (225, 185, 260, 200)): (240, 224), (0, (150, 255, 190, 270)): (170, 294)}
    k = Kit(w)
    k.win.capture()
    return k, w


def jump(k: Kit) -> None:
    k.win.click(400, 400, "right")
    k.win.sleep(1.5)
    k.idle()


def test_where_he_has_jumped_once_he_goes_by_himself():
    k, w = world()
    top, middle, bottom = (0, 0), (40, 65), (60, 135)
    assert "没有路" in k._go(bottom)[1]
    k._go((70, 20))
    jump(k)
    k._go((0, 90))
    jump(k)
    links = k.atlas.area.links
    assert [x.how for x in links] == ["jump", "jump"] and w.at[1] > 284, (links, w.at)
    w.at = [170.0, 175.0]  # up again, by the menu for all we care
    k.atlas.pos, k._path = top, []
    k.win.sleep(0.5)
    w.log.clear()
    ok, said = k._go(bottom)
    assert ok and said.count("跳过去了") == 2 and w.log.count("right button") == 2 and w.at[1] > 284, (said, w.at)
    assert k._go(bottom) == (True, "走到了，就在目标上。")
    text = k._view({}).text
    assert "跨层" in text and text.count("跳") == 2


def test_the_other_way_round_is_tried_once_and_then_left_alone():
    k, w = world()
    k._go((70, 20))
    jump(k)
    ok, said = k._go((0, 0))
    assert not ok and "以前只从对面过来过" in said and w.at[1] > 214, said
    w.log.clear()
    ok, said = k._go((0, 0))
    assert not ok and "没有路" in said and "right button" not in w.log, said


def test_a_jump_that_fails_is_tried_again_and_he_says_so_in_the_end():
    k, w = world()
    k._go((70, 20))
    jump(k)
    for tired, works in ((2, True), (99, False)):
        w.at, k.atlas.pos, k._path, w.tired = [170.0, 175.0], (0, 0), [], tired
        k.win.sleep(0.5)
        ok, said = k._go((40, 65))
        assert ok is works and ("跳过去了" in said if works else "换个人领头" in said), said


@pytest.mark.parametrize("north, hill", [(0, 50), (70, 0), (130, 50), (180, 0), (250, 50), (320, 0)])  # all twelve have passed once; each takes seconds
def test_the_view_is_turned_so_that_the_other_side_is_in_sight(north, hill):
    """九龙坡, 20261229-204254: a hill stood before him, the click went to its top, and he hopped on the spot three times. At a ditch a while
    later it clicked down the screen, and he hopped three times again."""
    k, w = world()
    k._go((70, 20))
    jump(k)
    w.at, k.atlas.pos, k._path = [170.0, 175.0], (0, 0), []
    k.win.sleep(0.5)
    w.north, w.hill = north, hill
    w.log.clear()
    ok, said = k._go((40, 65))
    assert ok and "跳过去了" in said and w.log.count("right button") == 1, (said, w.log)
    assert abs((A.heading(w.capture()) - 180 + 180) % 360 - 180) <= 60  # he looks to the other side


@pytest.mark.parametrize("north", [0, 180])
def test_where_a_hill_hides_him_the_view_is_turned_half_around(north):
    """九龙坡, 20261229-230859, t=1829: from a view in which all could be seen it turned to one with a hill before him, and tried only there."""
    k, w = world()
    k._go((70, 20))
    jump(k)
    w.at, k.atlas.pos, k._path = [170.0, 175.0], (0, 0), []
    k.win.sleep(0.5)
    w.north, w.veil = north, 180
    ok, said = k._go((40, 65))
    assert ok and "跳过去了" in said and w.t < 40, (said, w.t, w.log)


def test_he_may_jump_back_too_where_the_other_side_can_be_seen():
    k, w = world(north=180)  # south is up the screen, as after the jump down
    w.jumps[(0, (225, 210, 260, 230))] = (240, 195)
    w.hill = 50
    k._go((70, 20))
    k.win.click(400, 180, "right")
    k.win.sleep(1.5)
    k.idle()
    assert w.at[1] > 214
    ok, said = k._go((0, 0))
    assert ok and "跳过去了" in said and w.at[1] < 200 and not k.atlas.area.refused, said


def slanting(gap: int, at: tuple[int, int]) -> tuple[Kit, Pal3]:
    """Two grounds with a ditch between them that runs from the upper left to the lower right."""
    y, x = np.mgrid[0:500, 0:500]
    ground = np.full((500, 500), A.SOLID, np.uint8)
    inside = (x > 150) & (x < 330) & (y > 150) & (y < 330)
    ground[inside], ground[inside & (abs(y - x) < gap)] = FLOOR, A.SOLID
    ground[A.widened(ground == FLOOR, 2) & (ground != FLOOR)] = WALL
    w = Pal3([ground], at)
    k = Kit(w)
    k.win.capture()
    return k, w


@pytest.mark.parametrize("slant, north", [(-35, 130), (-20, 0), (0, 225), (20, 130), (35, 0)])  # all fifteen have passed once
def test_at_a_slanting_edge_he_leaps_where_it_is_narrow(slant, north):
    """九龙坡, 20261229-222113: he leapt along the way of last time, a step farther from the edge, came down in the ditch and hopped on the spot, three times."""
    k, w = slanting(7, (260, 220))
    w.leap, w.north = 13, north
    a = k.atlas
    k._go((-30, -40))  # so that all of it is known
    k._go((0, 0))
    t = np.radians(225 + slant)
    begin = (-14, 10)  # beside the edge
    link = A.Link(begin, (round(begin[0] + 14 * np.sin(t)), round(begin[1] - 14 * np.cos(t))), "jump")
    a.area.links = [link]
    assert k._on_foot(begin)[0]
    ok, said = k._cross(link)
    assert ok and said == "跳过去了。" and w.at[1] - w.at[0] > 5, (said, w.at, w.log.count("right button"))


def test_to_slide_along_the_edge_is_not_to_cross_it():
    """The same evening: he slid from (-357, 198) to (-354, 201), which was nearer to where he had once come down, and "跳过去了" was said."""
    k, w = slanting(7, (260, 220))
    k._go((0, 0))
    link = A.Link((-18, 6), (-18, 17), "jump")
    k.atlas.area.links = [link]
    k._on_foot(link.start)
    ok, said = k._cross(link)
    assert not ok and w.at[0] > w.at[1] and "right button" in w.log, (said, w.at)


def test_a_climb_is_not_taken_for_a_walk_and_a_walk_that_fails_not_either():
    k, w = world()
    k._go((70, 20))
    area = k.atlas.area
    area.links = [A.Link((70, 20), (70, 49), "click")]
    area._link(A.Link((71, 21), (70, 47), "walk"))
    area._link(A.Link((70, 47), (71, 21), "walk"))
    assert [x.how for x in area.links] == ["click"]
    area.links = [A.Link((70, 20), (70, 49), "walk"), A.Link((70, 49), (70, 20), "walk")]
    ok, said = k._go((40, 65))
    assert not ok and {x.how for x in area.links} == {"click"}, said
    assert "下方" in said and "点一下那里的东西" in said and "领头" not in said, said
    ok, said = k._go((40, 65))
    assert not ok and "点一下东西" in said, said


@pytest.mark.parametrize("how", ["click", "door"])
def test_where_he_climbs_or_goes_through_a_house_he_stops_and_says_which_side(how):
    k, w = world()
    k._go((70, 20))
    area = k.atlas.area
    area.links = [A.Link((70, 20), (70, 49), how)]
    k._go((0, 0))
    ok, said = k._go((40, 65))
    assert not ok and "下方" in said and w.at[1] < 200 and said.startswith("停下来了"), said


def _known_all_over(k: Kit, w: Pal3) -> None:
    """He has seen all three levels, and stands on the first."""
    x, y = k.atlas.pos
    for down in range(120, -1, -4):
        w.at = [170.0, 175.0 + down]
        k.atlas.area.paint(A.read(w.capture()), (x, y + down))


def test_where_a_scene_has_moved_him_nothing_sends_him_away():
    """The beach of 蓬莱, 20261230-030119, t=2404 to 2422: they talked about a stone, and he stood 43 px farther on after that."""
    k, w = world()
    _known_all_over(k, w)
    k.atlas.pos, w.at = (0, 0), [170.0, 175.0]
    k.win.sleep(0.3)
    w.talk, w.at, w.shut = w.t + 3, [170.0, 300.0], True
    k.win.sleep(2)
    w.shut = False
    k.win.sleep(3)
    assert k.atlas.sure and math.dist(k.atlas.pos, (0, 125)) < 3 and not k.atlas.area.links


def test_where_he_is_sent_to_another_part_of_the_place_he_walks_by_himself_the_next_time():
    """The flowers in the forest of 安宁村, 20261230-131231. With the parts on maps of their own he had walked into them as into an exit."""
    k, w = world(exits={(0, (225, 185, 260, 200)): (0, (170, 305))})
    _known_all_over(k, w)
    (x, y), area = k.atlas.pos, k.atlas.area
    near, far = (x + 48, y + 14), (x, y + 125)
    assert not k._go(far)[0]
    k._go(near)
    k.hold(["down", "right"], 1.0)
    k.win.sleep(2)
    k.idle()
    assert w.at[1] > 280 and k.atlas.area is area and [x.how for x in area.links] == ["gate"], (w.at, area.links)
    w.at = [170.0, 175.0]  # up again, by the menu for all we care
    k.atlas.pos, k._path = (x, y), []
    k.win.sleep(0.5)
    area.links = area.links[:1]
    ok, said = k._go(far)
    assert ok and "被送过去了" in said and w.at[1] > 280, said


def test_where_he_is_not_sent_away_any_more_he_is_told_so():
    k, w = world()
    _known_all_over(k, w)
    (x, y), area = k.atlas.pos, k.atlas.area
    area.links = [A.Link((x + 60, y + 14), (x, y + 125), "gate")]
    ok, said = k._go((x, y + 125))
    assert not ok and "没有被送走" in said and area.links[0].how == "click", said


def test_links_are_kept_and_move_with_their_map(tmp_path):
    k, w = world()
    k._go((70, 20))
    jump(k)
    k.atlas.folder = tmp_path
    k.atlas.save()
    again = A.Atlas(tmp_path)
    assert again.areas[1].links == k.atlas.area.links
    other = A.Area(2)
    other.codes = k.atlas.area.codes.copy()
    other.absorb(k.atlas.area, (0, 0))
    assert other.links == k.atlas.area.links


def test_walls_that_he_walks_through_and_flickers():
    """A line that is no wall, crossed on foot, is a link both ways; a look or two on the other side are none."""
    a = A.Area(1)
    a.codes[200:300, 200:300] = FLOOR
    a.codes[200:300, 248:252] = WALL
    over = [((x, 0), "walk") for x in range(-30, 20)]
    a.origin = (256, 256)
    a.codes[:, 247:253] = np.where(a.codes[:, 247:253] == A.UNSEEN, A.UNSEEN, WALL)
    assert not a.learn(over[:28]) and a.learn(over)
    assert len(a.links) == 2 and {x.how for x in a.links} == {"walk"}
    assert [x.how for x in a.route((-30, 0), (19, 0))] == ["walk"] and a.route((-30, 0), (-20, 5)) == []


@pytest.mark.parametrize("at", [250, 251])
def test_a_thin_edge_that_is_drawn_a_px_off_is_still_an_edge(at):
    """`#.oo.#` as it was on the map of 九龙坡: on a grid of 2 px each half of it alone could pass for ground."""
    a = A.Area(1)
    a.codes[200:300, 200:300] = FLOOR
    for i, code in enumerate((WALL, FLOOR, A.SOLID, A.SOLID, FLOOR, WALL)):
        a.codes[:, at + i] = np.where(a.codes[:, at + i] == A.UNSEEN, A.UNSEEN, code)
    assert not a.way((-40, 0), (30, 0))[1] and not a.reachable((-40, 0))[:, 135:].any()
    a.codes[240:241, at : at + 6] = FLOOR  # a slit of one px is a way
    assert a.way((-40, 0), (30, 0))[1]


def test_trees_that_the_map_does_not_show_are_kept_in_mind():
    """As in the wood of 九龙坡: on the map there is a gap in the edge, but he does not get through; there is the jump, though."""
    k, w = world()
    w.places[0][196:220, 172:188] = FLOOR
    w.people = [(x, 209) for x in range(166, 196, 4)]
    k.win.sleep(0.1)
    k._go((70, 20))
    jump(k)
    area = k.atlas.area
    area.links = [A.Link((70, 20), (70, 49), "jump")]  # the map took the gap for a way already, so nothing was learned
    w.at, k.atlas.pos, k._path = [170.0, 175.0], (0, 0), []
    k.win.sleep(0.5)
    ok, said = k._go((10, 65))
    assert ok and "有东西挡着" in said and "换一条路。跳过去了。" in said and w.at[1] > 214 and area.blocked, said
    w.at, k.atlas.pos, k._path = [170.0, 175.0], (0, 0), []
    k.win.sleep(0.5)
    ok, said = k._go((10, 65))
    assert ok and said.startswith("跳过去了"), said  # at once this time
    w.t += 2000
    k._go((20, 65))
    assert not area.blocked  # it may have been somebody after all


def test_a_jump_is_kept_though_he_comes_down_on_the_edge_itself():
    """九龙坡, 20261229-204254: 4 of 7 jumps were not noted down, as the edge on which he came down is drawn as a wall."""
    k, w = world()
    w.jumps = {(0, (150, 180, 260, 200)): (190, 210)}
    k._go((20, 20))
    w.jumps[0, (150, 180, 260, 200)] = (round(w.at[0]), 211)
    assert w.places[0][211, round(w.at[0])] != FLOOR
    jump(k)
    links = k.atlas.area.links
    assert len(links) == 1 and links[0].how == "jump" and links[0].end[1] - links[0].start[1] >= A.LEAPT, links


def test_a_hop_on_the_spot_is_no_way_to_another_level():
    k, w = world()
    w.jumps = {}
    k._go((20, 20))
    jump(k)
    assert not k.atlas.area.links


def test_what_lies_past_the_edge_of_the_games_map_is_no_way_round():
    """九龙坡, 20261229-222113: a blank strip along the east edge joined both sides of a ditch, and he pushed against the edge. Only what he
    has seen from nowhere but under the arrow may be ground."""
    ground = place(LEVELS)
    ground[140:340, 260:] = A.UNSEEN
    k = Kit(Pal3([ground], (170, 175)))
    k.win.capture()
    area = k.atlas.area
    area.trail = [(x, 0) for x in range(0, 88, 2)]
    hidden = area._hidden()
    r, c = area.cell((95, 0))
    assert hidden[r, c] and area._void(hidden)[r, c]  # blank, and seen well from farther back
    area.trail = [(86, 0)]
    assert not area._void(hidden)[r, c]  # the arrow may have lain on it


@pytest.mark.parametrize("x", [-8, 0, 2, 8])
def test_before_a_row_of_people_he_does_not_go_to_and_fro_until_the_time_is_over(x):
    """In a trial he moved between (15, 28) and (17, 28) for 32 s: each time the way beside his own had got him on, though not at a new place."""
    k, w = world()
    w.places[0][196:220, 172:188] = FLOOR
    w.people = [(p, 209) for p in range(166, 196, 4)]
    k.win.sleep(0.1)
    w.at, k.atlas.pos, k._path = [170.0 + x, 175.0], (x, 0), []
    k.win.sleep(0.5)
    begin = w.t
    ok, said = k._go((10, 65))
    assert not ok and "有东西挡着" in said and w.t - begin < 15, (said, w.t - begin)


def test_a_bridge_that_is_drawn_as_a_wall_is_known_once_he_has_walked_over_it(tmp_path):
    """大渡口, 20261230-004145, t=1336 to 1612: he went over it twice, but stood at its end for so long that it was forgotten where he had come from.
    Below the bridge a ditch runs across: from there it does not lead up."""
    ground = place([(150, 150, 260, 200), (150, 230, 260, 280)])
    ground[212:218, 150:260] = FLOOR
    ground[200:230, 196:206] = WALL
    w = Pier([ground], (201, 190))
    w.walk = np.zeros(ground.shape, bool)
    w.walk[150:200, 150:260] = w.walk[230:280, 150:260] = w.walk[195:236, 197:205] = True
    k = Kit(w)
    k.win.capture()
    area, top, bottom = k.atlas.area, (-20, -10), (20, 65)
    k.hold(["down"], 0.8)
    k.idle()
    assert ground[round(w.at[1]), round(w.at[0])] == WALL and not area.links
    k.wait(8)
    k.idle()
    k.hold(["down"], 1.5)
    k.idle()
    assert w.at[1] > 235 and [x.how for x in area.links] == ["walk", "walk"] and area.links[0].via == area.links[1].via[::-1], area.links
    for goal in (top, bottom, top):
        ok, said = k._go(goal)
        assert ok and "过了一道坎" in said and np.hypot(w.at[0] - 201 - goal[0], w.at[1] - 190 - goal[1]) < 8, (said, w.at)
    ditch = (-40, 25)
    assert not area.way(ditch, top)[1] and not area.route(ditch, top) and not area.route(ditch, bottom)
    w.at, k.atlas.pos, k._path = [201.0, 213.0], (0, 23), []  # in the middle of it
    k.win.sleep(0.2)
    assert len(area.route(k.atlas.pos, top)) == len(area.route(k.atlas.pos, bottom)) == 1
    ok, said = k._go(top)
    assert ok and w.at[1] < 200, (said, w.at)
    k.atlas.folder = tmp_path
    k.atlas.save()
    assert A.Atlas(tmp_path).areas[1].links == area.links and any(x.via for x in area.links)


@pytest.mark.parametrize("start, goal", [((-67, 20), (-52, 55)), ((-52, 55), (-67, 20)), ((-61, 45), (-67, 20))])
@pytest.mark.parametrize("north", [0, 90, 270])
def test_over_the_bridge_he_keeps_to_his_steps(sample, start, goal, north):
    """The map of 大渡口 as it was then, with where he had walked. It has a bend at its south end; there he stood, on (-61, 45), with the way up shut."""
    bridge, at = sample("bridge_map"), (130, 35)
    w = Pier([bridge[..., 0] // 80], (start[0] + at[0], start[1] + at[1]), north=north)
    w.walk = bridge[..., 1] > 0
    k, via = Kit(w), bridge[..., 2]
    k.win.capture()
    steps = [(int(x) - at[0] - start[0], int(y) - at[1] - start[1]) for n in range(1, via.max() + 1) for y, x in zip(*np.nonzero(via == n))]
    k.atlas.area.links = [A.Link(p[0], p[-1], "walk", via=tuple(p)) for p in (steps, steps[::-1])]
    begin = w.t
    ok, said = k._go((goal[0] - start[0], goal[1] - start[1]))
    assert ok and w.t - begin < 8 and np.hypot(w.at[0] - goal[0] - at[0], w.at[1] - goal[1] - at[1]) < 8, (said, w.at, w.t - begin)


class Sent(Pal3):
    """A left click sends him along `legs`: (s, place) after place. On a pole or a ladder he stays where he is on the map for some 3 s."""

    legs, since = (), None

    def click(self, x, y, button="left", seconds=0.0):
        self.since = self.t if button == "left" else None
        super().click(x, y, button, seconds)

    def sleep(self, seconds):
        super().sleep(seconds)
        if self.since is None:
            return
        gone, at = self.t - self.since, START
        for s, to in self.legs:
            part = min(1.0, gone / s)
            self.at = [p + (q - p) * part for p, q in zip(at, to)]
            gone, at = gone - s, to
            if gone <= 0:
                return
        self.since = None


START, FOOT, UP = (240, 185), (240, 197), (240, 222)


def before_the_edge() -> tuple[Kit, Sent]:
    w = Sent([place(LEVELS)], START)
    k = Kit(w)
    k.win.capture()
    return k, w


@pytest.mark.parametrize("stands, how", [(0.01, "sent"), (2.0, "sent"), (3.0, "click")])
def test_a_climb_is_told_from_a_walk_by_how_long_he_stands(stands, how):
    """大渡口, 20261230-004145, t=2737.8: he had been sent past a corner by clicks on the ground, and there "点一下东西才能过去" was said."""
    k, w = before_the_edge()
    w.legs = [(0.5, FOOT), (stands, FOOT), (1.0, UP)]
    k.win.click(300, 300)
    k.win.sleep(6)
    k.idle()
    links = k.atlas.area.links
    assert links and {x.how for x in links} == {how} and all(bool(x.via) == (how == "sent") for x in links), links


def test_that_the_player_thinks_for_long_makes_no_climb_of_a_walk():
    k, w = before_the_edge()
    w.legs = [(0.5, FOOT), (0.8, FOOT), (1.0, UP)]
    k.win.click(300, 300)
    k.win.sleep(0.7)
    w.t, w.since = w.t + 60, w.since + 60
    k.win.sleep(5)
    k.idle()
    assert {x.how for x in k.atlas.area.links} == {"sent"}, k.atlas.area.links


def test_a_ladder_on_the_far_side_of_the_edge_is_one_though_the_player_looked_in_between():
    """九龙坡, 20261229-213013, t=943 to 947: on the map he was over the edge before he climbed, and the click had ended by then."""
    k, w = before_the_edge()
    w.legs = [(1.5, UP), (3.0, UP), (0.5, (240, 230))]
    k.win.click(300, 300)
    k.win.sleep(2.5)
    k.idle()
    assert {x.how for x in k.atlas.area.links} == {"sent"}
    k.win.sleep(4)
    k.idle()
    assert {x.how for x in k.atlas.area.links} == {"click"} and not any(x.via for x in k.atlas.area.links), k.atlas.area.links


def test_where_the_keys_do_not_take_him_over_he_is_told_next_time():
    """Up the stones of 大渡口 he came by clicks alone."""
    k, w = before_the_edge()
    w.legs = [(1.5, UP)]
    k.win.click(300, 300)
    k.win.sleep(3)
    k.idle()
    ok, said = k._go((0, -5))
    assert not ok and "用方向键没有走过去" in said and {(x.how, x.seen) for x in k.atlas.area.links} == {("click", True)}, (said, k.atlas.area.links)
    ok, said = k._go((0, -5))
    assert not ok and said.startswith("停下来了") and "点一下东西" in said, said


THERE = [(200, 21), (199, 20), (199, 18), (199, 15), (199, 14), (199, 12), (199, 10), (202, 8), (203, 7), (204, 6), (205, 5), (206, 4), (207, 3), (208, 2)]


@pytest.mark.parametrize("keyed", [0, 7])
def test_the_corner_that_was_taken_for_a_climb_becomes_a_way(sample, keyed):
    """大渡口, 20261230-004145, t=2547 to 2554: by the key up to (199, 10) and by a click from there, on the map as it was then."""
    corner, at = sample("corner_map"), (-140, 40)

    def area() -> A.Area:
        a = A.Area(9)
        a.codes, a.origin = corner[..., 0] // 80, at
        a.links = [A.Link((199, 20), (204, 6), "click")]  # as the program had kept it
        return a

    a = area()
    assert a.learn([(p, "walk" if i < keyed else "click") for i, p in enumerate(THERE)])
    assert [x.how for x in a.links] == ["walk" if keyed else "sent"] * 2 and all(x.via for x in a.links), a.links
    b = area()
    assert b.learn([(p, "climb") for p in THERE]) and {x.how for x in b.links} == {"click"}
    for one, other in ((THERE[0], THERE[-1]), (THERE[-1], THERE[0])):
        for north in (0, 90, 270):
            w = Pier([corner[..., 0] // 80], (one[0] + at[0], one[1] + at[1]), north=north)
            w.walk = corner[..., 1] > 0
            k = Kit(w)
            k.win.capture()
            here = lambda p: (p[0] - one[0], p[1] - one[1])  # noqa: E731, B023
            k.atlas.area.links = [A.Link(here(x.start), here(x.end), x.how, via=tuple(map(here, x.via))) for x in a.links]
            ok, said = k._go(here(other))
            assert ok and np.hypot(w.at[0] - at[0] - other[0], w.at[1] - at[1] - other[1]) < 8 and w.t < 10, (one, north, said, w.at, w.t)


def test_steps_of_a_px_or_two_at_a_pole_do_not_take_its_place():
    a = A.Area(1)
    a.links = [A.Link((0, 0), (8, 0), "click", seen=True)]  # he was seen to climb it; if not, all the way over is no step of a px or two
    a._link(A.Link((0, 1), (7, 1), "sent", via=((0, 1), (7, 1))))
    assert [x.how for x in a.links] == ["click"]


UP_THE_STONES = [(134, 214), (132, 213), (131, 213), (130, 213), (129, 213), (128, 213), (127, 213), (127, 212), (125, 212), (124, 212), (123, 211), (122, 211), (121, 211), (120, 211), (119, 211), (118, 211), (117, 211), (117, 212), (116, 212), (115, 212), (114, 212), (113, 212), (112, 211), (110, 211), (109, 212), (108, 213), (107, 213), (107, 214), (106, 214), (105, 214), (104, 214)]
DOWN_THE_STONES = [(104, 213), (105, 213), (106, 213), (107, 213), (108, 213), (109, 213), (111, 213), (112, 213), (113, 213), (114, 213), (115, 213), (116, 213), (117, 213), (118, 212), (119, 212), (120, 212), (121, 212), (122, 212), (123, 212), (124, 212), (126, 212), (127, 212), (128, 212), (129, 212), (130, 212), (131, 212), (132, 213)]


def stones(sample) -> A.Area:
    """The map there after 20261230-012848, with what was kept of the walks over the stones."""
    a = A.Area(9)
    a.codes, a.origin = sample("stones_map")[..., 0] // 80, (-60, -150)
    a.links = [A.Link((122, 211), (113, 212), "click"), A.Link((113, 213), (120, 212), "click")]
    return a


@pytest.mark.parametrize("steps", [UP_THE_STONES, DOWN_THE_STONES])
def test_stones_that_were_taken_for_a_climb_become_a_way_though_it_is_short(sample, steps):
    """大渡口, 20261230-012848, t=1284 and 1685: he walked over them without a stop, 7 to 9 px on the map."""
    a = stones(sample)
    assert a.learn([(p, "click") for p in steps])
    assert [x.how for x in a.links] == ["sent"] * 2 and all(x.via for x in a.links), a.links
    for one, other in ((steps[0], steps[-1]), (steps[-1], steps[0])):
        for north in (0, 45, 200):
            w = Pier([sample("stones_map")[..., 0] // 80], (one[0] - 60, one[1] - 150), north=north)
            w.walk = sample("stones_map")[..., 1] > 0
            k = Kit(w)
            k.win.capture()
            here = lambda p: (p[0] - one[0], p[1] - one[1])  # noqa: E731, B023
            k.atlas.area.links = [A.Link(here(x.start), here(x.end), x.how, via=tuple(map(here, x.via))) for x in a.links]
            ok, said = k._go(here(other))
            assert ok and np.hypot(w.at[0] + 60 - other[0], w.at[1] + 150 - other[1]) < 8 and w.t < 10, (one, north, said, w.at, w.t)


def test_what_he_was_seen_to_climb_or_the_keys_did_not_do_stays_so_however_often_he_is_sent_over(sample, tmp_path):
    a = stones(sample)
    a.links = []
    assert a.learn([(p, "climb") for p in UP_THE_STONES]) and [(x.how, x.seen) for x in a.links] == [("click", True)]
    atlas = A.Atlas(tmp_path)
    atlas.areas[9] = a
    atlas.save()
    a = A.Atlas(tmp_path).areas[9]
    for steps in (UP_THE_STONES, DOWN_THE_STONES):
        a.learn([(p, "click") for p in steps])
        assert [(x.how, x.seen) for x in a.links] == [("click", True)], a.links


def test_a_step_at_the_head_of_an_old_ladder_does_not_take_its_place():
    """九龙坡, 20261229-213013, t=944.8: the player had a look before the climb began, and he had come 1.4 px."""
    a = A.Area(7)
    a.links = [A.Link((-350, 33), (-355, 38), "click")]
    a._link(A.Link((-354, 37), (-355, 38), "sent", via=((-354, 37), (-355, 38))))
    a._link(A.Link((-355, 38), (-354, 37), "sent", via=((-355, 38), (-354, 37))))
    assert [(x.start, x.end, x.how) for x in a.links] == [((-350, 33), (-355, 38), "click")]


OVER_THE_POND = [(-31, 328), (-31, 325), (-29, 323), (-30, 322), (-30, 320), (-28, 320), (-28, 318), (-26, 317), (-26, 315), (-25, 314), (-25, 312)]


def pond(sample) -> A.Area:
    """璧山, 20261229-191043, t=69.7: the map there and the two ways over the water that were kept side by side."""
    a = A.Area(4)
    a.codes, a.origin = sample("pond_map")[..., 0] // 80, (66, -292)
    a.links = [A.Link((-27, 319), (-43, 334), "click"), A.Link((-31, 328), (-26, 317), "click")]
    return a


@pytest.mark.parametrize("steps", [OVER_THE_POND, OVER_THE_POND[::-1] + OVER_THE_POND[:1] * 2])  # and stands there
def test_an_old_climb_beside_the_way_he_walked_does_not_keep_it_from_being_put_right(sample, steps):
    """The long one has its end on the west bank 13 px from that of the short one, which he went all along."""
    a = pond(sample)
    assert a.learn([(p, "click") for p in steps])
    assert [x.how for x in a.links] == ["sent"] * 2 and a.links[0].via == a.links[1].via[::-1], a.links
    for one, other in (((-50, 336), (-16, 304)), ((-16, 304), (-50, 336))):
        for north in (0, 45, 135):
            w = Pier([a.codes], (one[0] + 66, one[1] - 292), north=north)
            w.walk = sample("pond_map")[..., 1] > 0
            k = Kit(w)
            k.win.capture()
            area, here = k.atlas.area, lambda p: (p[0] - one[0], p[1] - one[1])  # noqa: B023
            r, c = area.origin[1] - one[1] + 292, area.origin[0] - one[0] - 66
            area.codes[r : r + a.codes.shape[0], c : c + a.codes.shape[1]] = a.codes  # the small map alone shows only what is near him there
            area.links = [A.Link(here(x.start), here(x.end), x.how, via=tuple(map(here, x.via))) for x in a.links]
            ok, said = k._go(here(other))
            assert ok and np.hypot(w.at[0] - 66 - other[0], w.at[1] + 292 - other[1]) < 15 and w.t < 15, (one, north, said, w.at, w.t)


@pytest.mark.parametrize("beside", [A.Link((-27, 319), (-43, 334), "click", seen=True), A.Link((-27, 319), (-43, 334), "jump"), A.Link((-31, 328), (-39, 317), "click")])
def test_what_he_was_seen_to_climb_or_leads_elsewhere_stays_beside_it(sample, beside):
    a = pond(sample)
    a.codes[8:32, 22:32] = FLOOR  # other ground, put into the water
    a.links[0] = beside
    a.learn([(p, "click") for p in OVER_THE_POND])
    assert beside in a.links, a.links


def test_what_moves_him_most_counts_where_he_is_sent_by_clicks_and_walks_by_the_keys():
    """20261230-004145, t=1605: a click took him to the bridge, the key over it."""
    for by_mouse, how in ((4, "walk"), (18, "sent")):
        a = A.Area(1)
        a.codes[200:300, 200:300] = FLOOR
        a.codes[200:300, 240:260] = WALL
        path = [((x, 0), "click" if -18 < x <= -18 + by_mouse else "walk") for x in range(-30, 20)]
        assert a.learn(path)
        assert {x.how for x in a.links} == {how} and all(x.via for x in a.links), a.links
