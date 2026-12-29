"""Reading a talk with the page after a fight on the screen, on pictures from the recordings. No talk comes before a click, but the whole
time was waited, and only "没有看到对话框" was told."""

import pytest
from test_wandering_sword import read

PAGES = [("won_unread", "战斗结束的那一页"), ("lost_trial", "打输了")]


@pytest.mark.parametrize("name, told", PAGES)
def test_it_does_not_wait_in_front_of_the_page(sample, name, told):
    rep, win = read([[(sample(name), 99)]], wait=12)
    assert not rep.ok and "没有按键" in rep.text and told in rep.text and "等了" not in rep.text
    assert 1 <= win.t < 1.5 and not win.presses


@pytest.mark.parametrize("name, told", PAGES)
def test_nor_when_the_page_comes_while_it_waits(sample, name, told):
    rep, win = read([[(sample("fight_auto"), 3), (sample(name), 99)]], wait=12)
    assert not rep.ok and told in rep.text and 3.8 < win.t < 4.5 and not win.presses


def test_the_page_is_told_when_the_time_is_up_first(sample):
    rep, _ = read([[(sample("fight_auto"), 1.5), (sample("won_unread"), 99)]], wait=2)
    assert not rep.ok and "战斗结束的那一页" in rep.text


def test_a_page_that_goes_at_once_does_not_end_it(sample):
    """It stays for a moment after the click that closes it."""
    page, scene, words = sample("won_unread"), sample("fight_scene"), sample("fight_last_words")
    rep, win = read([[(page, 0.6), (scene, 2), (words, 9)], [(scene, 99)]])
    assert rep.ok and "翻了 1 句" in rep.text and len(win.presses) == 1
