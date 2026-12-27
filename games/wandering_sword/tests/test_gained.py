"""The window "获得", on pictures from the recordings. Reading a talk did not know it: it waited in front of it until its time was up,
and said that the box had closed. Where it lay over an open box, space closed it before anybody had seen it."""

import pytest
from test_wandering_sword import SCENES, TALKS, TOLD, read, sentences

from games.wandering_sword.kit import STRIP, gained, talking

WINDOWS = ["gained", "gained_two", "gained_bright", "gained_over_talk"]
OTHER = ["gained_last_words", "gained_scene_before", "gained_talk_before", "gained_talk_after", "choice_fight", "amount_buy_1", "fight_won", "lost_trial"]


@pytest.mark.parametrize("name", WINDOWS + OTHER + SCENES + TALKS + TOLD)
def test_the_window_is_recognised(sample, name):
    assert gained(sample(name)) == (name in WINDOWS)


@pytest.mark.parametrize("name", ["gained", "gained_two", "gained_bright"])
def test_it_stops_at_once_after_the_last_sentence(sample, name):
    a, room = sample("gained_last_words"), sample("gained_scene_before")
    rep, win = read([[(a, 9)], [(room, 0.5), (sample(name), 99)]], wait=8)
    assert rep.ok and "翻了 1 句" in rep.text and "“获得”窗口" in rep.text and "对话框关了" not in rep.text and "还开着" not in rep.text
    assert win.t < 1.5 and len(win.presses) == 1 and (sentences(rep)[0] == a[STRIP]).all()


def test_it_stops_at_once_when_nobody_has_spoken(sample):
    rep, win = read([[(sample("gained_scene_before"), 0.6), (sample("gained_two"), 99)]], wait=10)
    assert not rep.ok and "没有按键" in rep.text and "“获得”窗口" in rep.text and win.t < 1 and not win.presses


def test_no_key_is_pressed_while_it_lies_over_an_open_box(sample):
    before, over, after = (sample(f"gained_{n}") for n in ("talk_before", "over_talk", "talk_after"))
    assert talking(over)
    rep, win = read([[(before, 9)], [(over, 99)], [(after, 99)]])
    assert rep.ok and "翻了 1 句" in rep.text and "“获得”窗口" in rep.text and "对话框还开着" in rep.text and len(win.presses) == 1
    rep, win = read([[(over, 99)], [(after, 99)]])
    assert not rep.ok and "“获得”窗口" in rep.text and not win.presses


def test_what_was_behind_it_is_read_afterwards(sample):
    after = sample("gained_talk_after")
    rep, _ = read([[(after, 9)], [(sample("scene_room"), 9)]])
    assert "翻了 1 句" in rep.text and "对话框关了" in rep.text and (sentences(rep)[0] == after[STRIP]).all()
