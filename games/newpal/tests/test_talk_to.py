"""Clicking on somebody until he talks, in a made-up game where a click from afar only sends the hero that way."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fake_newpal import H, Painted, W, figure
from test_dialogue import said
from test_walking import Window as Walking

from games.newpal import talk
from games.newpal.kit import ALIKE, HEADS, KEYS, Kit, _alike

REACH = 100  # px around him within which a click opens the box
SPELL = 0.84  # s that a click from farther off makes him walk


class Window(Walking):
    """`others[0]` can be talked to. `leaves`: he goes away as soon as he is clicked. `deaf`: he never answers. `asks`: the box to be shown."""

    def __init__(self, game: Painted):
        super().__init__(game)
        self.clicks, self.words, self.opens, self.keys, self.leaves, self.deaf, self.box = [], 0, math.inf, 0, False, False, None

    def click(self, x: float, y: float, button: str = "left", seconds: float = 0) -> None:
        self.clicks.append((x, y))
        self.sleep(0.1)
        (u, v), (ox, oy), at = self.game.view, self.game.others[0][0], self.game.at
        if abs(x + u - ox) < 14 and 0 <= oy - y - v < 70 and math.dist((ox, oy), at) < REACH:
            self.opens = math.inf if self.deaf else self.t + 0.1
            return
        dx, dy = x + u - at[0], y + v + 35 - at[1]
        way = (dx > 0) - (dx < 0) if abs(dx) > abs(dy) / 2 else 0, (dy > 0) - (dy < 0) if abs(dy) > abs(dx) / 2 else 0
        self.coming += [(self.t + 0.1, list(KEYS[HEADS[way]])), (self.t + 0.1 + SPELL, [])]
        if self.leaves:
            self.game.others[0] = ((ox + 300, oy), self.game.others[0][1])

    def capture(self) -> np.ndarray:
        f = super().capture()
        if self.t < self.opens:
            return f
        return self.box if self.box is not None else said(f, 6, int(self.t * 20) % 5 if self.t > self.opens + 0.5 else None)

    def tap(self, k: str, ms: int = 60) -> None:
        self.keys, self.opens = self.keys + 1, math.inf
        super().tap(k, ms)


@pytest.fixture
def street(tmp_path):
    """The hero has walked a little; somebody stands `off` from him. Returns the window and what the tool reports."""

    def play(off: tuple[int, int], **more):
        w = Window(Painted())
        k = Kit(w, None, tmp_path)
        k.win.capture()
        k.hold(["right"], 1.0)
        k.hold(["left"], 0.5)
        (x, y), (u, v) = w.game.at, w.game.view
        w.game.others = [((x + off[0], y + off[1]), figure(7)[0])]
        k.win.sleep(0.1)
        for name, value in more.items():
            setattr(w, name, value)
        w.began = w.game.at
        rep = next(t for t in k.tools() if t.name == "talk_to").do({"x": x + off[0] - u, "y": y + off[1] - 35 - v, "wait": 1})
        return w, rep

    return play


def test_somebody_beside_him_is_clicked_once(street):
    w, rep = street((60, 0))
    assert rep.ok and len(w.clicks) == 1 and w.keys == 1 and "点了 1 次，搭上了" in rep.text and "翻了 1 句" in rep.text, rep.text
    assert len(rep.pages) == 1 and rep.acted and not rep.stop


@pytest.mark.parametrize("off, clicks", [((130, 0), 2), ((230, 0), 2), ((-150, 130), 2), ((310, 0), 3)])
def test_from_afar_he_is_clicked_again_where_he_is_then(street, off, clicks):
    """Real: he walked for 0.8 s, past the one he was sent to or not far enough, and "no box to be seen" was all that was told; 94 times in 407."""
    w, rep = street(off)
    assert rep.ok and len(w.clicks) == clicks and w.keys == 1 and "翻了 1 句" in rep.text, rep.text
    assert w.clicks[0] != w.clicks[1]


def test_who_has_gone_away_is_not_clicked_again(street):
    w, rep = street((130, 0), leaves=True)
    assert not rep.ok and len(w.clicks) == 1 and not w.keys and "走开了" in rep.text and not rep.pages, rep.text
    (x, y), (u, v) = w.game.at, w.game.view
    gone = w.game.at[0] - w.began[0]
    assert gone > 150 and f"人离出发处 {gone} 点" in rep.text and f"镜头移了 ({gone}, 0)" in rep.text, rep.text
    assert f"现在是画面 ({w.clicks[0][0] - gone}, {w.clicks[0][1]})" in rep.text
    told = rep.text.split("停在画面 (")[1].split(")")[0].split(", ")
    assert math.dist(map(int, told), (x - u, y - v)) < 12, rep.text


def test_who_does_not_answer_is_not_clicked_without_end(street):
    w, rep = street((130, 0), deaf=True)
    assert not rep.ok and len(w.clicks) == 2 and not w.keys and "第 2 次点完人没有动" in rep.text, rep.text


def test_where_he_is_not_made_out_it_is_not_said_that_he_stood(street, monkeypatch):
    """Real: "he has not moved" and "cannot see where he is", in one sentence."""
    monkeypatch.setattr("games.newpal.atlas.Atlas.pos", property(lambda self: None, lambda self, p: None), raising=False)
    w, rep = street((60, 0), deaf=True)
    assert not rep.ok and "看不出人动了没有" in rep.text and "人没有动" not in rep.text, rep.text


def test_a_question_is_left_to_the_player(street, sample):
    w, rep = street((60, 0), box=sample("talk_asks"))
    assert rep.ok and rep.stop and not w.keys and "光标在“是”" in rep.text, rep.text


def test_with_a_box_open_or_outside_nothing_is_clicked(street, sample):
    w, rep = street((60, 0), box=sample("talk_waits"), opens=0.0)
    assert not rep.ok and not w.clicks and "没有点：对话框开着" in rep.text, rep.text
    w, rep = street((900, 0))
    assert not rep.ok and not w.clicks and "画面外" in rep.text, rep.text


def test_in_an_unknown_place_he_is_clicked_once(sample, tmp_path):
    w = Window(Painted())
    w.game.others = [((0, 0), figure(7)[0])]
    k = Kit(w, None, tmp_path)
    k.atlas.look = lambda *a: False
    rep = k._talk_to({"x": 400, "y": 200})
    assert not rep.ok and len(w.clicks) == 1 and "认不出" in rep.text, rep.text


@pytest.mark.parametrize(
    ("name", "p", "q", "there"),
    [
        ("gone_street", (443, 268), (251, 268), False),  # the ground is much the same without her
        ("gone_pavilion", (178, 400), (370, 240), False),
        ("there_maid", (175, 210), (239, 210), True),
        ("there_table", (256, 325), (336, 213), True),
        ("there_girl", (160, 180), (336, 244), True),  # he stands before her
    ],
)
def test_who_is_still_there_is_known(sample, name, p, q, there):
    before, after = sample(f"click_{name}_before"), sample(f"click_{name}_after")
    assert (_alike(before, p, after, q) >= ALIKE) == there


def test_somebody_who_goes_past_is_waited_for(sample):
    before, after = sample("click_there_maid_before"), sample("click_there_maid_after")
    hidden = after.copy()
    hidden[190:260, 225:250] = 40
    for until, there in ((0.6, True), (9, False)):
        w = Walking(Painted())
        w.capture = lambda: (w.sleep(0.03), hidden if w.t < until else after)[1]  # noqa: B023
        assert Kit(w)._still_stands(before, (175, 210), (239, 210)) == there and w.t < 1.3


def test_at_the_edge_what_is_left_is_compared():
    f = Painted().picture()
    assert _alike(f, (4, 200), f, (4, 200)) == 1.0 and _alike(f, (320, H - 5), f, (320, H - 5)) == 1.0 and _alike(f, (320, 200), f, (W - 40, 90)) < ALIKE


@pytest.mark.parametrize("name", ["notice_anu", "notice_asleep", "notice_body"])
def test_a_notice_and_not_a_word_is_told_as_that(sample, name):
    """Real: "阿奴施法急救赵灵儿" came up for a moment, and it was told as "got him to talk; no box to be seen", and as not done."""
    w, f = Window(Painted()), sample(name)
    w.game.others = [((0, 0), figure(7)[0])]
    plain = w.game.picture()
    w.capture = lambda: (w.sleep(0.02), f if w.clicks and w.t < 1.2 else plain)[1]
    rep = next(t for t in Kit(w).tools() if t.name == "talk_to").do({"x": 300, "y": 200, "wait": 1})
    assert rep.ok and not rep.stop and not w.keys and len(w.clicks) == 1 and len(rep.pages) == 1 and talk.noticed(rep.pages[0]), rep.text
    assert "没有对话，只出现了 1 条橙色提示" in rep.text and "搭上了" not in rep.text, rep.text


def test_a_notice_is_shown_once(street, sample):
    after = sample("scroll_got_after")
    w = Window(Painted())
    w.game.others = [((0, 0), figure(7)[0])]
    w.capture = lambda: (w.sleep(0.02), sample("scroll_got") if w.clicks and w.t < 1.2 else after)[1]
    rep = next(t for t in Kit(w).tools() if t.name == "talk_to").do({"x": 300, "y": 200, "wait": 1})
    assert len(rep.pages) == 1 and talk.noticed(rep.pages[0]), rep.text
