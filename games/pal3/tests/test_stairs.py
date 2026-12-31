"""The stairs of 德阳, 20261230-091125, t=1790 to 1831: a thin rail beside them, and a goal that no way leads to."""

import math

import numpy as np
import pytest
from fake_pal3 import Pal3
from test_pal3_kit import kit

from games.pal3 import atlas as A

AT = 350, -40  # where the middle of the map of 德阳 lies in the sample
ABOVE, BELOW, ENCLOSED = (-141, 202), (-153, 219), (-133, 219)


class Stairs(Pal3):
    """He walks where he really could, not where it is drawn, 14 px in a second. Pushed against a wall he slides along it as fast, and the
    picture is a bit late: so he went down along the rail by 8 px before it was seen."""

    free, late, was = None, 0.12, ()

    def _step(self, dt: float, a: float) -> None:
        dx, dy = math.sin(a), -math.cos(a)
        for x, y in ((dx, dy), (0, math.copysign(1, dy)), (math.copysign(1, dx), 0)):
            to = self.at[0] + 14 * dt * x, self.at[1] + 14 * dt * y
            if self.free[round(to[1]), round(to[0])]:
                self.at = list(to)
                break
        self.was = (*self.was[-20:], (self.t, tuple(self.at)))

    def capture(self) -> np.ndarray:
        now, seen = self.at, [p for t, p in self.was if t <= self.t - self.late]
        self.at = list(seen[-1]) if seen and self.was[-1][0] > self.t - self.late else now
        f = super().capture()
        self.at = now
        return f


def _on_the_stairs(sample, start, north=82.0):
    m = sample("stairs_map")
    codes = m[..., 0] // 80
    w = Stairs([np.where(codes == A.UNSEEN, A.SOLID, codes)], (start[0] + AT[0], start[1] + AT[1]), north=north)
    w.free = m[..., 1] > 0
    k = kit(w)
    r, c = np.nonzero(m[..., 2])
    area = k.atlas.area
    area.trail = [(int(x) - AT[0] - start[0], int(y) - AT[1] - start[1]) for y, x in zip(r, c)]
    for p in area.trail:
        area._room(p)
    return k, w


@pytest.mark.parametrize("start, goal, north", [(ABOVE, BELOW, 82), (ABOVE, BELOW, 45), (ABOVE, BELOW, 0), (ABOVE, BELOW, 250), (BELOW, ABOVE, 82)])
def test_round_the_end_of_a_rail_he_is_not_sent_across_it(sample, start, goal, north):
    """He was steered for the other side of the rail and slid down along it, four times over; then the stairs were taken for shut."""
    k, w = _on_the_stairs(sample, start, north)
    begin = w.t
    ok, said = k._go((goal[0] - start[0], goal[1] - start[1]))
    assert ok and w.t - begin < 11 and not k.atlas.area.blocked, (said, w.at, w.t - begin)


def test_the_way_does_not_cut_the_corner_of_a_wall(sample):
    k, _ = _on_the_stairs(sample, ABOVE)
    line, whole = k.atlas.area.way((0, 0), (BELOW[0] - ABOVE[0], BELOW[1] - ABOVE[1]))
    assert whole and not sum(map(k.atlas.area.crossed, line, line[1:])), line


@pytest.mark.parametrize("x, side", [(-169, 1), (-172, -1)])
def test_in_a_wall_the_way_begins_on_the_side_he_is_nearer_to(sample, x, side):
    """The rail is drawn from x = -171 to -168, and he got 2 px into it."""
    k, _ = _on_the_stairs(sample, ABOVE)
    line, _ = k.atlas.area.way((x - ABOVE[0], 183 - ABOVE[1]), (0, 0))
    assert (line[0][0] + ABOVE[0] + 169.5) * side > 0, line[:3]


def _point(k, p) -> dict:
    k._view({})
    (x0, y0), by = k._shown[1:]
    return {"x": (p[0] - ABOVE[0] - x0 + 0.5) * by, "y": (p[1] - ABOVE[1] - y0 + 0.5) * by}


def test_he_does_not_go_a_long_way_for_nothing(sample):
    """Rocks all around that bit of ground: the nearest place lies 121 px of walking away, and only 3 px nearer to it than he was."""
    k, w = _on_the_stairs(sample, ABOVE)
    rep = k._walk_on_map(_point(k, ENCLOSED))
    assert not rep.ok and rep.text.startswith("没有走：看过的地图上没有路通到那里") and math.dist(w.at, (ABOVE[0] + AT[0], ABOVE[1] + AT[1])) < 2, rep.text
    x, y = (float(v) for v in rep.text.split("最近的在 (")[1].split(")")[0].split(","))
    assert k._walk_on_map({"x": x, "y": y}).ok  # there he goes if he is told to


@pytest.mark.parametrize("why", ["dark", "nearer"])
def test_he_still_goes_as_near_as_he_can(sample, why):
    """If more may come into view on the way, or if it does get him nearer."""
    k, w = _on_the_stairs(sample, ABOVE)
    goal, gone = ENCLOSED if why == "dark" else (-200, 236), []
    k.atlas.area.grows = why == "dark"
    if why == "nearer":
        k.atlas.area.codes[k.atlas.area.origin[1] + 30 :, :] = A.SOLID
    k._go = lambda p: (gone.append(p), (False, "停。"))[1]
    k.win.capture = lambda: None
    k._walk_on_map(_point(k, goal))
    assert gone


def test_when_the_time_is_up_it_is_told_that_no_way_leads_there(sample, monkeypatch):
    from games.pal3 import kit as K

    monkeypatch.setattr(K, "LONGEST", 1.0)
    k, _ = _on_the_stairs(sample, ABOVE)
    to = lambda p: k._on_foot((p[0] - ABOVE[0], p[1] - ABOVE[1]))[1]  # noqa: E731
    assert "没有路通到那里" in to(ENCLOSED) and "没有路" not in to(BELOW)
