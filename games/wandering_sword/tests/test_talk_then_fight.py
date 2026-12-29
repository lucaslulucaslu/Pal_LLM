"""A talk that ends in a fight, on pictures from the recordings. A fight that goes by itself has no slips: reading the talk did not know
it, waited until its time was up, even in front of the page that comes after it, and said only that the box had closed."""

import pytest
from test_wandering_sword import SCENES, TALKS, TOLD, read

from games.wandering_sword.kit import fighting

THERE = ["fight_dark", "fight_auto", "fight_auto_day", "fight_speed_1", "fight_talk", "fight_soon", "fight_soon_words", "scene_battle"]
GONE = ["fight_last_words", "fight_scene", "fight_end", "fight_won", "lost_trial", "choice_fight", "gained", "icons_back", "icons_guide", "walk_black"]


@pytest.mark.parametrize("name", THERE + GONE + [n for n in SCENES + TALKS + TOLD if n != "scene_battle"])
def test_a_fight_is_recognised(sample, name):
    assert fighting(sample(name)) == (name in THERE)


def test_it_does_not_wait_on_in_a_fight(sample):
    words, scene, dark, field = (sample(f"fight_{n}") for n in ("last_words", "scene", "dark", "auto"))
    rep, win = read([[(words, 9)], [(scene, 1.5), (dark, 0.3), (field, 99)]], wait=12)
    assert rep.ok and "翻了 1 句" in rep.text and "进了战斗" in rep.text and "等了" not in rep.text
    assert 2.5 < win.t < 4 and len(win.presses) == 1


@pytest.mark.parametrize("name, told", [("fight_end", "战斗结束的那一页"), ("lost_trial", "打输了")])
def test_nor_on_the_page_after_it(sample, name, told):
    words, scene = sample("fight_last_words"), sample("fight_scene")
    rep, win = read([[(words, 9)], [(scene, 1), (sample(name), 99)]], wait=12)
    assert rep.ok and told in rep.text and "进了战斗" not in rep.text and win.t < 4 and len(win.presses) == 1


def test_a_talk_at_the_beginning_of_a_fight_is_read(sample):
    """As long after the icons as in the recording."""
    words, scene, soon, more, field = (sample(f"fight_{n}") for n in ("last_words", "scene", "soon", "soon_words", "auto"))
    rep, win = read([[(words, 9)], [(scene, 1), (soon, 0.4), (more, 9)], [(field, 99)]], wait=12)
    assert "翻了 2 句" in rep.text and "进了战斗" in rep.text and len(win.presses) == 2


def test_before_a_talk_a_fight_tells_nothing(sample):
    field, more = sample("fight_auto"), sample("fight_soon_words")
    rep, _ = read([[(field, 3), (more, 9)], [(field, 99)]])
    assert "翻了 1 句" in rep.text
