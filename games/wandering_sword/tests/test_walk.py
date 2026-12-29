"""Walking several ways in a row until something comes up, on pictures from the recordings. Players did it leg by leg, 196 of 549
actions in one of them, and went on pressing the keys when a fight had begun."""

import numpy as np
import pytest

from games.wandering_sword.kit import AFTER, BLACK, FADE, LIT, MOST_BLACK, Kit
from pal_llm.shortcuts import Shortcuts


class Way:
    """Shows each of `views`, a list of (picture, seconds), in turn; its last picture stays."""

    def __init__(self, *views):
        self.views, self.t, self.keys = views, 0.0, []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def capture(self):
        left = self.t
        for picture, seconds in self.views:
            if left < seconds:
                break
            left -= seconds
        return picture

    def key_down(self, key):
        self.keys.append((round(self.t, 2), "+" + key))

    def key_up(self, key):
        self.keys.append((round(self.t, 2), "-" + key))


def walk(win, *legs, **args):
    tool = next(t for t in Kit(win).tools() if t.name == "walk")
    return tool.do({"legs": [{"key": k, "seconds": s} for k, s in legs], **args})


def test_the_legs_follow_each_other_without_a_stop(sample):
    win = Way((sample("near_0"), 99))
    rep = walk(win, ("w", 0.5), ("w+a", 0.3), ("a", 1))
    assert rep.ok and not rep.stop and "走完了，一共 3 段" in rep.text
    assert win.keys == [(0, "+w"), (0.5, "+a"), (0.8, "-w"), (1.8, "-a")]
    assert not rep.pages and len(walk(Way((sample("near_0"), 99)), ("w", 0.5), ("d", 0.3), each_picture=True).pages) == 2


def test_it_lets_go_when_a_fight_begins(sample):
    """As in the recording: black for 0.5 s, and then the player sees the fight, not the black."""
    win = Way((sample("walk_cave"), 0.95), (sample("walk_black"), 0.5), (sample("walk_fight"), 99))
    rep = walk(win, ("s", 0.6), ("a", 1), ("w", 1))
    assert not rep.ok and "2 a 走到 0.4 秒停下" in rep.text and "画面黑了" in rep.text and "秒后亮了" in rep.text
    assert win.keys[-1] == (1.0, "-a") and not any(k == "+w" for _, k in win.keys)
    assert win.t > 1.45 + LIT


def test_it_goes_on_looking_for_a_moment(sample):
    """Most fights came up to 1.0 s after the keys were let go."""
    win = Way((sample("walk_cave"), 0.5 + AFTER - 0.2), (sample("walk_black"), 0.5), (sample("walk_fight"), 99))
    rep = walk(win, ("s", 0.5))
    assert rep.ok and "走完了" in rep.text and rep.stop == "画面黑了"


@pytest.mark.parametrize("dim", [0.1, 0.3])
def test_it_looks_on_while_it_gets_dark(sample, dim):
    """As in the recording: it was told as done, and the player got the black picture."""
    fight = sample("walk_fight")
    win = Way((sample("fade_before"), 0.5 + AFTER - dim), (sample("fade_half"), dim + 0.1), (sample("walk_black"), 2.3), (fight, 99))
    rep = walk(win, ("s", 0.5))
    assert rep.ok and "走完了" in rep.text and "秒后亮了" in rep.text and rep.stop == "画面黑了"
    assert win.capture() is fight


def test_a_darker_place_is_not_waited_for(sample):
    """Under trees, or in a house: it gets darker and stays so."""
    win = Way((sample("fade_before"), AFTER), (sample("fade_half"), 99))
    rep = walk(win, ("s", 0.5))
    assert rep.ok and not rep.stop and "黑" not in rep.text and win.t < 0.5 + AFTER + FADE + 0.2
    win = Way((sample("fade_before"), 99))
    assert walk(win, ("s", 0.5)).ok and win.t < 0.5 + AFTER + 0.15


@pytest.mark.parametrize("name, why", [("talk_who", "对话框开了"), ("fight_blue_cave", "进了战斗"), ("fight_won", "战斗结束"), ("choice_fight", "战斗方式")])
def test_it_stops_when_something_else_comes_up(sample, name, why):
    win = Way((sample("near_0"), 0.5), (sample(name), 99))
    rep = walk(win, ("w", 2), ("a", 1))
    assert not rep.ok and why in rep.text and win.keys[-1][1] == "-w" and win.keys[-1][0] < 0.8


def test_a_talk_after_the_black_ends_the_waiting(sample):
    win = Way((sample("near_0"), 0.5), (sample("walk_black"), 0.7), (sample("talk_who"), 99))
    rep = walk(win, ("w", 2))
    assert "秒后亮了，对话框开了" in rep.text and win.t < 1.2 + LIT


def test_it_does_not_wait_for_the_light_for_ever(sample):
    win = Way((sample("near_0"), 0.5), (sample("walk_black"), 99))
    assert "还没有亮" in walk(win, ("w", 2)).text and win.t < 2 + MOST_BLACK


@pytest.mark.parametrize("name", ["walk_night", "walk_night_town"])
def test_a_night_is_not_black(sample, name):
    """Nor for the small steps, which stopped there after the first one."""
    f = sample(name)
    assert BLACK < f.mean() < 10
    rep = walk(Way((f, 99)), ("w", 0.5), ("d", 0.5))
    assert rep.ok and not rep.stop
    win = Way((f, 99))
    win.tap = lambda key, ms: win.sleep(ms / 1000)
    rep = Kit(win).step_to_button("w", 3)
    assert "走了 3 步" in rep.text and "黑" not in rep.text


def test_it_does_not_walk_where_it_should_not(sample):
    for name in ("talk_who", "fight_blue_cave", "walk_black"):
        win = Way((sample(name), 99))
        rep = walk(win, ("w", 1))
        assert not rep.ok and not win.keys and "没有走" in rep.text
    for legs in ([], [("e", 1)], [("w", 8), ("a", 8)], [("w", 0.1)] * 13):
        win = Way((sample("near_0"), 99))
        assert not walk(win, *legs).ok and not win.keys


def test_it_waits_for_the_light_when_it_is_black_at_the_start(sample):
    """As in the recording: another place was coming after a talk, and the player got the black picture."""
    there = sample("arrive_map")
    win = Way((sample("walk_black"), 0.4), (sample("arrive_dim"), 0.2), (there, 99))
    rep = walk(win, ("a", 1.6))
    assert not rep.ok and not win.keys and "没有走：开始时画面黑了，0.4 秒后亮了。" in rep.text
    assert win.capture() is there and 0.4 + LIT < win.t < 0.4 + LIT + 1
    win = Way((sample("walk_black"), 0.7), (sample("talk_who"), 99))
    assert "秒后亮了，对话框开了" in walk(win, ("w", 1)).text and not win.keys and win.t < 0.7 + LIT
    win = Way((sample("walk_black"), 99))
    assert "还没有亮" in walk(win, ("w", 1)).text and not win.keys and win.t < 2 + MOST_BLACK
    win = Way((sample("talk_who"), 99))
    assert "开始时对话框开了" in walk(win, ("w", 1)).text and win.t == 0


def test_the_keys_are_let_go_if_it_breaks_off(sample):
    win = Way((sample("near_0"), 99))
    win.sleep = lambda seconds: 1 / 0
    with pytest.raises(ZeroDivisionError):
        walk(win, ("w+a", 1))
    assert [k for _, k in win.keys] == ["+w", "+a", "-w", "-a"]


def test_a_shortcut_ends_with_what_came_up(sample):
    def run(*views):
        kit = Kit(Way(*views))
        moves, short = {t.name: t.do for t in kit.tools() if t.move}, Shortcuts()
        short.make("走", "", [{"tool": "walk", "args": {"legs": [{"key": "s", "seconds": "{秒}"}]}}, {"tool": "wait", "args": {"seconds": 1}}], moves, {})
        return short.run("走", {"秒": "0.5"}, 1, moves, kit)

    cave, black, fight = sample("walk_cave"), sample("walk_black"), sample("walk_fight")
    text, _, whole = run((cave, 0.7), (black, 0.5), (fight, 99))
    assert not whole and "停在第 1 步" in text and "画面黑了" in text
    assert run((cave, 0.4), (sample("near_0"), 99))[2]
    assert np.mean(black) < 1
