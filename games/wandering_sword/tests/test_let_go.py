"""After a talk, on pictures from the recordings. The icons at the top right come back when the story lets go of the hero. Reading a talk
did not know them and waited until its time was up: 457 times, 1633 s in all, and nobody ever spoke again."""

import pytest
from test_talk_in_shortcut import run
from test_wandering_sword import TALKS, TOLD, read

from games.wandering_sword.kit import let_go

THERE = ["icons_back", "icons_soon", "icons_flash", "icons_over_talk", "scene_village", "scene_pale_wall", "walk_cave", "walk_night"]
GONE = ["icons_last_words", "icons_scene", "icons_soon_words", "icons_guide", "scene_battle", "fight_won", "choice_fight", "walk_black"]


@pytest.mark.parametrize("name", THERE + GONE + TALKS + TOLD)
def test_the_icons_are_recognised(sample, name):
    assert let_go(sample(name)) == (name in THERE)


def test_it_does_not_wait_on_when_they_are_back(sample):
    words, scene, back = (sample(f"icons_{n}") for n in ("last_words", "scene", "back"))
    rep, win = read([[(words, 9)], [(scene, 2), (back, 99)]], wait=20)
    assert rep.ok and "翻了 1 句" in rep.text and "对话框关了" in rep.text and "图标又出来了" in rep.text and "等了" not in rep.text
    assert 3 < win.t < 4.5 and len(win.presses) == 1


def test_a_scene_without_them_is_waited_for(sample):
    words, scene = sample("icons_last_words"), sample("icons_scene")
    rep, win = read([[(words, 9)], [(scene, 99)]], wait=8)
    assert "等了 8 秒没有再出现" in rep.text and "图标" not in rep.text and win.t > 8


@pytest.mark.parametrize("name, seconds", [("icons_soon", 0.5), ("icons_flash", 0.12)])
def test_a_talk_that_goes_on_soon_after_is_read(sample, name, seconds):
    """As long as they were there in the two recordings before somebody spoke again."""
    words, scene, more, back = (sample(f"icons_{n}") for n in ("last_words", "scene", "soon_words", "back"))
    rep, win = read([[(words, 9)], [(scene, 1), (sample(name), seconds), (scene, 1.7 if name == "icons_flash" else 0), (more, 9)], [(back, 99)]])
    assert "翻了 2 句" in rep.text and "图标又出来了" in rep.text and len(win.presses) == 2


def test_before_a_talk_they_tell_nothing(sample):
    back, words = sample("icons_back"), sample("icons_last_words")
    rep, _ = read([[(back, 3), (words, 9)], [(back, 99)]])
    assert "翻了 1 句" in rep.text
    rep, win = read([[(back, 99)]], wait=6)
    assert not rep.ok and "等了 6 秒，没有看到对话框" in rep.text and win.t > 6


def test_a_window_that_comes_with_them_is_still_told(sample):
    words, back = sample("icons_last_words"), sample("icons_back")
    rep, _ = read([[(words, 9)], [(back, 0.2), (sample("gained_bright"), 99)]])
    assert "“获得”窗口" in rep.text and "图标" not in rep.text


def test_a_shortcut_goes_on_after_it(sample):
    back, words = sample("icons_back"), sample("icons_last_words")
    text, whole, _ = run([[(back, 1), (words, 9)], [(back, 99)]])
    assert whole and "图标又出来了" in text and "等了 1 秒" in text
