"""From one level to another: where he has jumped, climbed or gone through a house once, the program finds the way again."""

import numpy as np
import pytest
from fake_pal3 import FLOOR, WALL, Pal3, place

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
    for tired, works in ((2, True), (9, False)):
        w.at, k.atlas.pos, k._path, w.tired = [170.0, 175.0], (0, 0), [], tired
        k.win.sleep(0.5)
        ok, said = k._go((40, 65))
        assert ok is works and ("跳过去了" in said if works else "换个人领头" in said), said


@pytest.mark.parametrize("how", ["click", "door"])
def test_where_he_climbs_or_goes_through_a_house_he_stops_and_says_which_side(how):
    k, w = world()
    k._go((70, 20))
    area = k.atlas.area
    area.links = [A.Link((70, 20), (70, 49), how)]
    k._go((0, 0))
    ok, said = k._go((40, 65))
    assert not ok and "下方" in said and w.at[1] < 200 and said.startswith("停下来了"), said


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
