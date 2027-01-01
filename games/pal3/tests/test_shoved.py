"""Walls that shove him back, and exits that do not let him out: both in 锁妖塔, 20261231-174246."""

import math

import numpy as np
import pytest
from fake_pal3 import WAYS, Pal3, place
from test_arrows import YARD
from test_pal3_kit import HALLS, kit

from games.pal3 import atlas as A
from pal_llm.pictures import widened


class Shoving(Pal3):
    """Against a wall at a slant he slides along it backwards, at half his speed, and he keeps some px off what is drawn."""

    due = 0.0

    def _walk(self, dt: float) -> None:
        self.due += dt
        if self.due < 0.1:  # he goes in steps: by 2 to 5 px on the small map, there as well
            return
        dt, self.due = self.due, 0.0
        x, y = (sum(f(math.radians(WAYS[k])) for k in self.down) for f in (math.sin, math.cos))
        if math.hypot(x, y) < 0.1:
            return
        a = math.atan2(x, y) + math.radians(self.north)
        dx, dy = 25 * dt * math.sin(a), -25 * dt * math.cos(a)
        free = lambda x, y: self.room[round(self.at[1] + y), round(self.at[0] + x)]  # noqa: E731
        if free(dx, dy):
            self.at = [self.at[0] + dx, self.at[1] + dy]
        elif not free(0, dy) and free(-dx / 2, 0):
            self.at[0] -= dx / 2
        elif not free(dx, 0) and free(0, -dy / 2):
            self.at[1] -= dy / 2


@pytest.mark.parametrize("name, corner, start, goal, north, off", [
    ("maze_wall_end_map", (130, -80), (244, -15), (222, 90), 244, 5),
    ("maze_wall_end_map", (130, -80), (244, -15), (222, 90), 20, 5),
    ("maze_corner_map", (-160, -200), (-84, -36), (-62, -117), 310, 6),
])
def test_he_gets_off_a_wall_that_shoves_him_back(sample, name, corner, start, goal, north, off):
    """t=1066 to 1134: with the key for 244 degrees he went east, back with the next one, and so on for 66 s before the end of the wall. t=2178: to and fro by the corner below the stairs."""
    codes = np.pad(sample(name)[..., 0] // 80, 100, constant_values=A.SOLID)
    codes = np.where(codes == A.UNSEEN, A.SOLID, codes)
    w = Shoving([codes], (start[0] - corner[0] + 100, start[1] - corner[1] + 100), float(north))
    w.room = ~widened(codes != A.FLOOR, off)
    k = kit(w)
    begin = w.t
    ok, said = k._go((goal[0] - start[0], goal[1] - start[1]))
    assert ok and w.t - begin < 20, (said, w.at, w.t - begin)


def test_which_way_leads_off_the_wall():
    k = kit(Pal3([place(HALLS)], (170, 285)))
    k._heads = 244.0
    assert k._shoved((212, -10), (217, -10)) == 289 and k._shoved((212, -10), (215, -10)) is None  # the wall is to the south
    assert k._shoved((212, -10), (200, -10)) is None and k._shoved((212, -10), (210, -15)) is None  # he gets on, or slides along
    k._heads = 40.0
    assert k._shoved((-74, -102), (-74, -97)) == 355  # … to the east


def test_to_and_fro_over_more_ground_is_told_before_the_time_is_up():
    """t=1094 to 1134: it was 24 px, more than AROUND, and he was told that the 40 s were up."""
    w = Pal3([place(HALLS)], (170, 285))
    k = kit(w)
    walk, back = w._walk, []

    def drift(dt: float) -> None:
        if w.at[1] < 248:
            back.append(1)
        if back:
            w.at[1] += 25 * dt
            if w.at[1] > 262:
                back.clear()
        else:
            walk(dt)

    w._walk = drift
    ok, said = k._on_foot((0, -75))
    assert not ok and "挡" in said and w.t < 32, (said, w.t)


def _two_exits(tmp_path=None):
    """The nearer exit to #2 is only supposed: he once fell there from above."""
    w = Pal3([place(YARD)], (215, 240))
    k = kit(w, tmp_path)
    one = k.atlas.area
    k.atlas.areas[2] = A.Area(2, trail=[(0, 0)], exits={(0, 0): (1, (0, -30))})
    one.exits = {(0, -30): (2, (0, 0)), (50, 30): (2, (9, 9))}
    return k, w, one


def test_an_exit_that_does_not_let_him_out_is_left_for_another(tmp_path):
    """t=1690 and 1713: both times he went to where he had once come down, and stayed there."""
    k, w, one = _two_exits(tmp_path)
    leave, went = k._leave, []

    def through(step):
        went.append(step)
        if step == (50, 30):
            k.atlas.area = k.atlas.areas[2]
            return True, "走出去了。"
        return leave(step)

    k._leave = through
    said = k._travel({"place": "2"})
    assert said.ok and went == [(0, -30), (50, 30)] and "改走另一个出口" in said.text, (went, said.text)
    assert one.closed == {(0, -30)}
    k.atlas.area = one
    assert "往四面走都没有换地方" in k._draw(one)[1]
    k.atlas.save()
    assert A.Atlas(k.atlas.folder).areas[1].closed == {(0, -30)}
    k.atlas.area = one
    went.clear()
    assert k._travel({"place": "2"}).ok and went == [(50, 30)]


def test_if_it_is_the_only_one_he_is_told_and_may_try_again():
    k, w, one = _two_exits()
    del one.exits[50, 30]
    for _ in range(2):
        said = k._travel({"place": "2"})
        assert not said.ok and "都没有换地方" in said.text and "改走" not in said.text and k._out(one, k.atlas.areas[2]) == (0, -30)


def test_once_he_has_gone_out_there_it_is_an_exit_like_others():
    k, w, one = _two_exits()
    a = k.atlas
    one.closed = {(0, -30)}
    a.pos, a.sure = (0, -30), True
    two = a.areas[2]
    a._left = None
    a._stand(two.view((0, 0)).copy(), two, (0, 0))
    assert one.exits[0, -30][0] == 2 and not one.closed
