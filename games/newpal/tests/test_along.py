"""Walking one way, and a little aside where something holds him up."""

from __future__ import annotations

import math

import numpy as np
import pytest
from test_walking import play, talks_from  # noqa: F401


def passage(w, x0: int, y0: int, length: int = 640, wide: int = 88) -> None:
    """Real: walls that go 3 down for every 4 to the right, while he goes 1 for 1. He does not slide along the lower one."""
    w.game.slippery = False
    for x in range(length):
        y = y0 + x * 3 // 4
        w.game.walls[y + wide // 2 : y + wide // 2 + 40, x0 + x] = True
        w.game.walls[y - wide // 2 - 40 : y - wide // 2, x0 + x] = True


@pytest.fixture
def passing(play):  # noqa: F811
    w, k = play
    k.hold(["right"], 0.5)
    k.hold(["left"], 0.5)
    passage(w, w.game.at[0] - 20, w.game.at[1])
    return w, k


def test_down_a_passage_in_one_go(passing):
    """Real, 20261230-201823 t = 10 to 41: eleven actions, every other one a step away from the wall."""
    w, k = passing
    x, y = w.game.at
    k.hold(["right", "down"], 3)
    held = w.game.at[0] - x
    k._walk_along({"keys": ["left", "up"], "seconds": 1})
    rep = k._walk_along({"keys": ["right", "down"], "seconds": 6})
    assert held < 250 and w.game.at[0] - x > 480, (held, w.game.at, rep.text)
    assert rep.ok and "让开后接着走：往右上" in rep.text and not w.down


def test_at_a_wall_across_he_stops_where_it_is(play):  # noqa: F811
    w, k = play
    w.game.slippery = False
    x, y = w.game.at
    k.hold(["right"], 0.5)
    w.game.walls[y - 300 : y + 300, x + 320 : x + 360] = True
    begin = w.t
    rep = k._walk_along({"keys": ["right"], "seconds": 15})
    assert rep.ok and "前面有东西挡着" in rep.text and "让开后" not in rep.text, rep.text
    assert x + 300 < w.game.at[0] < x + 320 and abs(w.game.at[1] - y) <= 24 and w.t - begin < 9
    rep = k._walk_along({"keys": ["right"], "seconds": 15})
    assert not rep.ok and "走了 0 点" in rep.text, rep.text


def test_the_time_is_up_while_he_steps_aside(play):  # noqa: F811
    """Real, 20261231-031707 t = 2274.6: 2 s to the right and up, 80 px to the side meanwhile, and "0 px, the time is up" was all."""
    w, k = play
    w.game.slippery = False
    x, y = w.game.at
    k.hold(["right"], 0.5)
    w.game.walls[y - 300 : y + 300, x + 320 : x + 360] = True
    rep = k._walk_along({"keys": ["right"], "seconds": 1})
    assert rep.ok and rep.text.endswith("停下来是因为时间到了。"), rep.text  # on the way, nothing in it
    k._walk_along({"keys": ["right"], "seconds": 15})
    seen = set()
    for seconds in (0.7, 1, 1.3, 1.6, 2):
        at = w.game.at
        rep = k._walk_along({"keys": ["right"], "seconds": seconds})
        aside = w.game.at[1] - at[1]
        assert not rep.ok and "走了 0 点" in rep.text and "时间到了，那时前面有东西挡着" in rep.text and not w.down, rep.text
        assert (f"被挡住处的{'下' if aside > 0 else '上'}边 {abs(aside)} 点" in rep.text) if aside else "被挡住处" not in rep.text, (aside, rep.text)
        seen.add(aside)
    assert len(seen) > 1, seen


def test_the_time_is_kept_and_what_is_told_is_how_far_he_went(play):  # noqa: F811
    w, k = play
    k.hold(["right"], 0.5)
    here, begin = w.game.at, w.t
    rep = k._walk_along({"keys": ["right", "down"], "seconds": 1})
    far = math.dist(here, w.game.at)
    told = int(rep.text.split("走了 ")[1].split(" 点")[0])
    assert rep.ok and "时间到了" in rep.text and abs(told - far) < 70 and w.t - begin < 3, (rep.text, far)


@pytest.mark.parametrize("shade", [90, 0])
def test_a_box_and_an_unknown_picture_end_it(play, monkeypatch, shade):  # noqa: F811
    w, k = play
    k.hold(["right"], 0.5)
    begin = w.t
    real = w.game.picture
    w.game.picture = lambda: real() if w.t < begin + 1 else np.full((480, 640, 3), shade, np.uint8)
    rep = k._walk_along({"keys": ["right"], "seconds": 10})
    assert rep.stop and ("认不出现在的画面" if shade else "画面全黑") in rep.text and w.t - begin < 3.5 and not w.down, rep.text
    rep = k._walk_along({"keys": ["right"], "seconds": 10})
    assert not rep.ok and rep.text.startswith("没有走") and not w.down
    w.game.picture = real
    k.hold(["left"], 0.3)
    talks_from(w, monkeypatch, lambda: True)
    rep = k._walk_along({"keys": ["right"], "seconds": 10})
    assert not rep.ok and "对话框开着" in rep.text and not w.down


def test_keys_that_are_no_way(play):  # noqa: F811
    w, k = play
    for keys in ([], ["left", "right"], ["space"]):
        assert not k._walk_along({"keys": keys, "seconds": 1}).ok and not w.down


def test_where_he_is_hidden_the_view_tells_that_he_gets_on(passing, monkeypatch):
    """Real: 97 of 322 times he was behind a wall at the end."""
    w, k = passing
    x = w.game.at[0]
    for name in ("_him", "_still_there", "_followed"):
        monkeypatch.setattr(k.atlas, name, lambda *a: None)
    monkeypatch.setattr(k.atlas, "_learn_him", lambda *a: False)
    rep = k._walk_along({"keys": ["right", "down"], "seconds": 6})
    assert w.game.at[0] - x > 480, (w.game.at, rep.text)
