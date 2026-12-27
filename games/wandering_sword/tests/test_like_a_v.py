"""Pictures from the recordings with something like the white "v" in its place, but no box: for one picture while the view moved
along a river and past a pier, in the title of a move, and for seconds on a page with a guide."""

import pytest
from test_step_to_button import go
from test_wait_turn import wait
from test_wandering_sword import read

from games.wandering_sword.kit import Kit, arrow

LIKE = ["like_v_river", "like_v_pier", "like_v_title", "like_v_guide"]


@pytest.mark.parametrize("name", LIKE)
def test_a_v_without_a_box_is_no_talk(sample, name):
    assert arrow(sample(name)) and Kit.see(sample(name)) == {"对话框": False}


@pytest.mark.parametrize("name, there", [("talk_palest", True), ("scene_like_brush", False)])
def test_the_palest_box_and_the_scene_most_like_one(sample, name, there):
    assert Kit.see(sample(name)) == {"对话框": there}


@pytest.mark.parametrize("name", LIKE[:2])
def test_stepping_goes_on_past_it(sample, name):
    rep, win = go(sample("near_0"), sample(name), sample("near_open"))
    assert rep.ok and len(win.steps) == 2 and "按钮出来了" in rep.text


def test_no_key_is_pressed_on_the_page_with_a_guide(sample):
    rep, win = read([[(sample("like_v_guide"), 9)]])
    assert not rep.ok and not win.presses and "没有看到对话框" in rep.text
    assert "对话框开了" not in wait((sample("like_v_guide"), 99), seconds=2)[0].text
