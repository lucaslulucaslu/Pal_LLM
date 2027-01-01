"""Waiting for a fight, with pictures of a real one, and then on a made-up map."""

from __future__ import annotations

import numpy as np
import pytest
from fake_newpal import H, Painted, W, painting
from test_dialogue import said
from test_walking import Window as Walking

from games.newpal import fight
from games.newpal.kit import FIGHTS, Kit
from pal_llm.shortcuts import Shortcuts

BLACK = np.zeros((H, W, 3), np.uint8)


class Window(Walking):
    """Shows these pictures, each for so many seconds, and then the place he walks in."""

    def __init__(self, game: Painted):
        super().__init__(game)
        self.shows, self.taps, self.clicks = [], 0, 0

    def show(self, *pictures: tuple[float, np.ndarray]) -> None:
        end = self.t
        for seconds, f in pictures:
            end += seconds
            self.shows.append((end, f))

    def capture(self) -> np.ndarray:
        f = super().capture()
        return next((g for end, g in self.shows if self.t < end), f)

    def tap(self, k: str, ms: int = 60) -> None:
        self.taps += 1
        super().tap(k, ms)

    def click(self, x: float, y: float, button: str = "left", seconds: float = 0) -> None:
        self.clicks += 1


@pytest.fixture
def war(tmp_path):
    """He has walked a little, so the place is known. Returns the window and the kit."""
    w = Window(Painted())
    k = Kit(w, None, tmp_path)
    k.win.capture()
    k.hold(["right"], 1.0)
    assert k.atlas.sure
    return w, k


def waited(k: Kit, **a):
    return next(t for t in k.tools() if t.name == "wait_fight").do(a)


def test_it_ends_when_the_buttons_come(war, sample):
    w, k = war
    w.show((1.5, BLACK), (0.5, sample("fight_dragon_goes_on")), (99, sample("fight_dragon_waits")))
    begin = w.t
    rep = waited(k)
    assert rep.ok and not rep.stop and "命令按钮出来了" in rep.text and 2.0 < w.t - begin < 3.0 and not w.taps, rep.text


def test_the_buttons_of_the_last_command_do_not_count(war, sample):
    """They are still there for up to 0.3 s after the click on 自动."""
    w, k = war
    goes_on, waits = sample("fight_dragon_goes_on"), sample("fight_dragon_waits")
    w.show((0.4, waits), (6, goes_on), (99, waits))
    begin = w.t
    rep = waited(k)
    assert "命令按钮出来了" in rep.text and 6.5 < w.t - begin < 7.5, rep.text


def test_it_ends_on_the_map_with_what_the_fight_has_brought(war, sample):
    """Real: 15 s by the clock and 12 or 15 more, when he had long been back."""
    w, k = war
    won = sample("fight_dragon_won")
    w.show((0.3, sample("fight_dragon_waits")), (5, sample("fight_dragon_goes_on")), (1, won), (1, sample("fight_dragon_goes_on")))
    begin = w.t
    rep = waited(k)
    assert rep.ok and rep.stop and "回到大地图了" in rep.text and "战斗胜利" in rep.text and 7.5 < w.t - begin < 8.8, rep.text
    assert (rep.pages[0] == won[fight.RESULT]).all()


def test_a_sheet_that_waits_for_a_key_is_told(war, sample):
    """Real: "等级提升" stays until the player turns the page. It would have waited there until the time was up."""
    w, k = war
    sheet = sample("fight_dragon_sheet")
    w.show((0.3, sample("fight_dragon_waits")), (3, sample("fight_dragon_goes_on")), (1, sample("fight_dragon_won")), (99, sheet))
    begin = w.t
    rep = waited(k)
    assert rep.ok and "在等按键" in rep.stop and w.t - begin < 7 and not w.taps, rep.text
    w.shows[-1] = (w.t + 0.1, sheet)  # he has turned it
    assert "回到大地图了" in waited(k).text


def test_a_fight_that_ends_in_an_unknown_place_ends_too(war, sample):
    w, k = war
    w.show((0.3, sample("fight_dragon_waits")), (3, sample("fight_dragon_goes_on")), (99, painting(W, H, 77)))
    begin = w.t
    rep = waited(k)
    assert rep.ok and "战斗的画面不在了" in rep.stop and 5 < w.t - begin < 6.5, rep.text


def test_magic_before_all_of_the_ground_is_no_end(war, sample):
    w, k = war
    goes_on, waits = sample("fight_dragon_goes_on"), sample("fight_dragon_waits")
    w.show((0.3, waits), (2, goes_on), (1, painting(W, H, 77)), (2, goes_on), (99, waits))
    assert "命令按钮出来了" in waited(k).text


def test_without_a_fight_it_says_so_soon(war):
    w, k = war
    begin = w.t
    rep = waited(k)
    assert not rep.ok and "没有看到战斗" in rep.text and w.t - begin < 3, rep.text


def test_what_is_said_in_between_is_told(war, sample):
    w, k = war
    w.show((1, BLACK), (99, said(painting(W, H, 77), 6, 2)))
    rep = waited(k)
    assert rep.ok and "对话还开着" in rep.stop and not w.taps, rep.text


def test_when_the_time_is_up_it_says_what_it_sees(war, sample):
    w, k = war
    w.show((0.3, sample("fight_dragon_waits")), (999, sample("fight_dragon_goes_on")))
    begin = w.t
    rep = waited(k, seconds=4)
    assert not rep.ok and "时间到了" in rep.text and 4 <= w.t - begin < 4.5, rep.text
    begin = w.t
    assert not waited(k, seconds=999).ok and w.t - begin < FIGHTS + 1


def test_in_a_shortcut_the_next_step_is_only_done_with_the_buttons_there(war, sample):
    w, k = war
    moves = {t.name: t.do for t in k.tools() if t.move}
    cuts = Shortcuts()
    cuts.make("开打", "", [{"tool": "wait_fight", "args": {}}, {"tool": "click", "args": {"x": 520, "y": 36}}], moves, {})
    text, _, whole = cuts.run("开打", {}, 1, moves, k)
    assert not whole and not w.clicks, text  # on the map it would have sent him somewhere
    w.show((1, BLACK), (99, sample("fight_dragon_waits")))
    cuts.run("开打", {}, 1, moves, k)
    assert w.clicks == 1


def test_the_scroll_of_victory_is_known(sample):
    assert fight.won(sample("fight_dragon_won"))
    others = "fight_dragon_waits", "fight_dragon_goes_on", "fight_dragon_sheet", "fight_three_later", "town_three", "scroll_got"
    assert not any(fight.won(sample(n)) for n in others)
