"""The prompt before a fight of the story, "回合" or "即时", on pictures from the recordings. It has no white "v": reading a talk
waited 4 to 12 s in front of it, and once waiting for a turn did for 20."""

import numpy as np
import pytest
from test_step_to_button import go
from test_wait_turn import wait
from test_wandering_sword import read

from games.wandering_sword.kit import Kit, stage

CHOICES = ["choice_fight", "choice_fight_marked"]  # marked: the cursor is on "回合"
OTHER = ["choice_like_colours", "talk_choice", "talk_who", "scene_room", "scene_menu", "fight_won", "fight_blue_cave"]


@pytest.mark.parametrize("name", CHOICES + OTHER)
def test_the_prompt_is_recognised(sample, name):
    """A lit scene may have as much yellow and red in the same places."""
    assert (stage(sample(name)) == "choice") == (name in CHOICES)


def test_a_black_screen_is_no_prompt(sample):
    assert stage(np.zeros_like(sample("scene_room"))) == ""


@pytest.mark.parametrize("name", CHOICES)
def test_reading_a_talk_stops_at_once_and_says_why(sample, name):
    a, black = sample("talk_who"), np.zeros_like(sample("talk_who"))
    rep, win = read([[(a, 9)], [(black, 0.6), (sample(name), 99)]], wait=12)
    assert rep.ok and "翻了 1 句" in rep.text and "“回合”在 (858, 496)" in rep.text and "对话框关了" not in rep.text
    assert win.t < 2 and len(win.presses) == 1


def test_it_stops_too_when_nobody_has_spoken(sample):
    rep, win = read([[(sample("scene_room"), 1), (sample("choice_fight"), 99)]], wait=8)
    assert not rep.ok and "没有按键" in rep.text and "“即时”在" in rep.text and win.t < 1.5 and not win.presses


def test_waiting_for_a_turn_stops_there(sample):
    rep, win = wait((sample("scene_room"), 1), (sample("choice_fight"), 99))
    assert rep.ok and "战斗方式的选项" in rep.text and win.t < 2


def test_no_step_is_taken_there(sample):
    rep, win = go(sample("choice_fight"))
    assert not rep.ok and not win.steps and "战斗方式的选项" in rep.text
    rep, win = go(sample("near_0"), sample("choice_fight"))
    assert not rep.ok and len(win.steps) == 1 and "战斗方式的选项" in rep.text


def test_it_is_still_no_box_with_a_v(sample):
    assert Kit.see(sample("choice_fight")) == {"对话框": False}
