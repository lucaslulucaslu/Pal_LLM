"""Stepping up to somebody until the buttons beside the hero come up, on pictures from the recordings. Players did it step by
step: 118 of 716 actions in one of them, up to 9 in a row."""

import numpy as np
import pytest

from games.wandering_sword.kit import LIT, MOST_BLACK, Kit, buttons
from pal_llm.shortcuts import Shortcuts

BUTTONS = {  # where they are
    "near_talk_trade_rest": [(705, 390), (704, 422), (705, 454)], "near_open": [(643, 405)], "near_coach": [(650, 382)],
    "near_sand": [(584, 394)], "near_mist": [(685, 389), (682, 421)], "near_dark": [(628, 386)],
    "talk_choice": [(575, 406), (575, 438), (574, 470)],
}  # fmt: skip
NONE = ["near_0", "near_3", "near_pier", "near_news", "scene_village", "scene_room", "scene_menu", "scene_battle", "scene_pale_steps",
        "swap_icon", "fight_blue_cave", "fight_won", "talk_who"]  # fmt: skip


class Path:
    """Each step goes on to the next of `places`: a list of (picture, seconds), its last picture stays."""

    def __init__(self, places):
        self.places, self.t, self.since, self.steps = places, 0.0, 0.0, []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def capture(self):
        left, place = self.t - self.since, self.places[min(len(self.steps), len(self.places) - 1)]
        for picture, seconds in place:
            if left < seconds:
                break
            left -= seconds
        return picture

    def tap(self, key, ms=60):
        self.steps.append((key, ms))
        self.t += ms / 1000
        self.since = self.t


def go(*places, **args):
    win = Path([p if isinstance(p, list) else [(p, 99)] for p in places])
    tool = next(t for t in Kit(win).tools() if t.name == "step_to_button")
    return tool.do({"key": "w", **args}), win


@pytest.mark.parametrize("name", [*BUTTONS, *NONE])
def test_the_buttons_are_recognised(sample, name):
    """The planks of a pier and strips of news have long lines too, but none at their left end."""
    found, there = buttons(sample(name)), BUTTONS.get(name, [])
    assert len(found) == len(there)
    assert all(abs(x - u) < 6 and abs(y - v) < 3 for (x, y), (u, v) in zip(found, there))


def test_it_walks_until_the_buttons_are_there(sample):
    way = [sample(f"near_{i}") for i in range(4)]
    late = [(way[3], 0.19), (sample("near_talk_trade_rest"), 99)]  # as late as in the recordings
    rep, win = go(*way, late, sample("near_0"))
    assert rep.ok and win.steps == [("w", 80)] * 4 and "走了 4 步" in rep.text
    assert "有 3 个" in rep.text and "(704, 422)" in rep.text


def test_it_gives_up_after_the_steps_that_were_asked_for(sample):
    rep, win = go(sample("near_0"), steps=3, key="s+a", seconds=0.1)
    assert not rep.ok and win.steps == [("s+a", 100)] * 3 and "没有等到按钮" in rep.text
    assert len(go(sample("near_0"), steps=99, seconds=9)[1].steps) == 15


def test_it_does_not_walk_on_when_it_has_just_walked_past(sample):
    rep, win = go(sample("near_0"), [(sample("near_talk_trade_rest"), 0.1), (sample("near_1"), 99)])
    assert not rep.ok and len(win.steps) == 1 and "露了一下" in rep.text


@pytest.mark.parametrize("name, why", [("talk_who", "对话框"), ("near_mist", "对话框"), ("fight_blue_cave", "战斗"), (None, "黑")])
def test_it_stops_when_something_else_comes_up(sample, name, why):
    there = sample(name) if name else np.zeros_like(sample("near_0"))
    rep, win = go(sample("near_0"), there)
    assert not rep.ok and len(win.steps) == 1 and why in rep.text


def test_after_a_black_screen_it_shows_what_came(sample):
    """As in the recording: the player got the black picture, and waited 6 s for a talk while the fight went on."""
    fight = sample("walk_fight")
    rep, win = go(sample("walk_cave"), [(sample("walk_cave"), 0.2), (sample("walk_black"), 0.4), (fight, 99)])
    assert not rep.ok and len(win.steps) == 1 and "画面黑了" in rep.text and "秒后亮了" in rep.text
    assert win.capture() is fight and win.t - win.since > 0.6 + LIT


def test_a_talk_after_the_black_ends_the_waiting(sample):
    rep, win = go(sample("near_0"), [(sample("walk_black"), 0.5), (sample("talk_who"), 99)])
    assert not rep.ok and "秒后亮了，对话框开了" in rep.text and win.t - win.since < 0.5 + LIT


def test_a_short_black_is_not_missed(sample):
    """It may be over at the end of the look: the steps went on, in the fight."""
    rep, win = go(sample("walk_cave"), [(sample("walk_cave"), 0.02), (sample("walk_black"), 0.24), (sample("walk_fight"), 99)])
    assert not rep.ok and len(win.steps) == 1 and "画面黑了" in rep.text


@pytest.mark.parametrize("light", [0.2, 0.4])
def test_it_looks_on_while_it_gets_dark_after_the_last_step(sample, light):
    """As in a recording: "没有等到按钮" was told with a black picture."""
    fight = sample("walk_fight")
    rep, win = go(sample("fade_before"), [(sample("fade_before"), light), (sample("fade_half"), 0.3), (sample("walk_black"), 1), (fight, 99)], steps=1)
    assert not rep.ok and "画面黑了" in rep.text and "秒后亮了" in rep.text and win.capture() is fight


def test_it_does_not_wait_for_the_light_for_ever(sample):
    rep, win = go(sample("near_0"), sample("walk_black"))
    assert not rep.ok and "还没有亮" in rep.text and len(win.steps) == 1 and win.t < 2 + MOST_BLACK


def test_it_does_not_walk_where_it_should_not(sample):
    for name in ("talk_who", "fight_blue_cave", "near_mist"):
        rep, win = go(sample(name))
        assert not rep.ok and not win.steps and "没有走" in rep.text
    rep, win = go(sample("near_0"), key="e")
    assert not rep.ok and not win.steps
    rep, win = go(sample("near_open"))
    assert rep.ok and not win.steps and "已经在了" in rep.text and "(643, 405)" in rep.text


def test_a_shortcut_goes_on_only_with_a_button(sample):
    def run(*places):
        win = Path([[(p, 99)] for p in places])
        kit = Kit(win)
        moves, short = {t.name: t.do for t in kit.tools() if t.move}, Shortcuts()
        short.make("开", "", [{"tool": "step_to_button", "args": {"key": "w"}}, {"tool": "wait", "args": {"seconds": 1}}], moves, {})
        return short.run("开", {}, 1, moves, kit)

    near = sample("near_0")
    assert run(near, near, sample("near_open"))[2] and run(sample("near_open"))[2]
    text, _, whole = run(near)
    assert not whole and "停在第 1 步" in text
