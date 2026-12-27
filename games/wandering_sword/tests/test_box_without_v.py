"""Boxes without the white "v", on pictures from the recordings. Reading a talk waited 5 s in front of "呜哇！" and said that the
box had closed, and steps were taken towards a chest while "是否立刻离开地窖？" was open."""

import pytest
from test_step_to_button import go
from test_wait_turn import wait
from test_wandering_sword import SCENES, TALKS, TOLD, read, sentences

from games.wandering_sword.kit import STRIP, Kit, arrow, offering, talking

OPTIONS = ["bare_options", "bare_options_marked"]  # marked: the cursor is on the lower one
BARE = ["bare_told", *OPTIONS]


@pytest.mark.parametrize("name", BARE)
def test_the_box_is_recognised_without_a_v(sample, name):
    f = sample(name)
    assert Kit.see(f) == {"对话框": True} and not arrow(f)


def test_the_same_place_without_a_box(sample):
    f = sample("bare_options_before")
    assert Kit.see(f) == {"对话框": False} and not offering(f)


@pytest.mark.parametrize("name", [*BARE, *TALKS, *TOLD, *SCENES])
def test_options_are_recognised(sample, name):
    assert offering(sample(name)) == (name in [*OPTIONS, "talk_choice", "talk_crates_clear", "talk_crates_faint"])


def test_a_talk_is_read_across_it(sample):
    a, told, b, room = (sample(n) for n in ("talk_who", "bare_told", "talk_xiaotong", "scene_room"))
    rep, win = read([[(a, 9)], [(room, 0.3), (told, 9)], [(room, 1), (b, 9)], [(room, 9)]], wait=5)
    assert "翻了 3 句" in rep.text and "对话框关了" in rep.text and len(win.presses) == 3
    assert (sentences(rep)[1] == told[STRIP]).all()


def test_a_talk_is_read_from_it(sample):
    told, b, room = (sample(n) for n in ("bare_told", "talk_xiaotong", "scene_room"))
    rep, win = read([[(told, 9)], [(room, 1), (b, 9)], [(room, 9)]])
    assert rep.ok and "翻了 2 句" in rep.text and len(win.presses) == 2


@pytest.mark.parametrize("name", OPTIONS)
def test_no_key_is_pressed_when_it_has_options(sample, name):
    """What the key would do there is not known. With a "v" it does nothing."""
    ask = sample(name)
    rep, win = read([[(ask, 9)], [(sample("scene_room"), 9)]])
    assert "翻了 1 句" in rep.text and "没有按空格" in rep.text and not win.presses and (sentences(rep)[0] == ask[STRIP]).all()
    rep, win = read([[(sample("talk_who"), 9)], [(ask, 9)], [(sample("scene_room"), 9)]])
    assert "翻了 2 句" in rep.text and "没有按空格" in rep.text and len(win.presses) == 1


def test_waiting_and_stepping_stop_there(sample):
    room, ask = sample("bare_options_before"), sample("bare_options")
    rep, win = wait((room, 1), (sample("bare_told"), 99))
    assert rep.ok and "对话框" in rep.text and win.t < 2
    rep, win = go(room, ask)
    assert not rep.ok and len(win.steps) == 1 and "对话框开了" in rep.text


def test_the_prompt_before_a_fight_has_its_own_report(sample):
    """It has the same box, but no sentence to go on from."""
    assert not talking(sample("choice_fight")) and offering(sample("choice_fight"))
