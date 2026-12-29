"""20261228-220334, action 69: a walk ran into a scene, black for 7.1 s and then with lines on it, twice. Only "等了 8.0 秒还没有亮" was
told, and the player took the lines for a scene that had stopped, and pressed space."""

import numpy as np
import pytest
from test_step_to_button import go
from test_walk import Way, walk

from games.wandering_sword.kit import LIT, MOST_BLACK, Kit, caption, stands

FIRST, NEXT = "caption_mountains", "caption_mountains_next"


def scene(sample):
    """With the times of the recording."""
    a, b, black = sample(FIRST), sample(NEXT), sample("walk_black")
    faded = (a * 0.6).astype(np.uint8)
    return [(black, 7.1), (faded, 0.4), (a, 7.5), (faded, 0.4), (black, 1.6), (b, 8.3), (black, 1.3), (sample("scene_room"), 99)]


def kept(rep, sample):
    return len(rep.pages) == 2 and all((p == caption(sample(n))).all() for p, n in zip(rep.pages, (FIRST, NEXT)))


def test_a_walk_waits_for_them_and_shows_them(sample):
    win = Way((sample("near_0"), 0.5), *scene(sample))
    rep = walk(win, ("w", 2), ("a", 1))
    assert not rep.ok and rep.stop == "画面黑了" and "秒后亮了" in rep.text and "出过 2 段字" in rep.text
    assert kept(rep, sample), "each once, at its brightest"
    assert win.capture() is sample("scene_room") or (win.capture() == sample("scene_room")).all()
    assert 27.1 + LIT < win.t < 27.1 + LIT + 1


def test_so_it_does_when_it_is_black_at_the_start(sample):
    win = Way(*scene(sample))
    rep = walk(win, ("w", 2))
    assert not rep.ok and not win.keys and "开始时画面黑了" in rep.text and "出过 2 段字" in rep.text and kept(rep, sample)


def test_so_do_the_small_steps(sample):
    rep, win = go(sample("near_0"), scene(sample))
    assert not rep.ok and len(win.steps) == 1 and "秒后亮了" in rep.text and "出过 2 段字" in rep.text and kept(rep, sample)


def test_lines_that_stay_do_not_keep_it_waiting(sample):
    win = Way((sample("near_0"), 0.5), (sample(FIRST), 999))
    rep = walk(win, ("w", 2))
    assert "还没有亮" in rep.text and "出过 1 段字" in rep.text and len(rep.pages) == 1 and win.t < 2.5 + stands(caption(sample(FIRST))) + MOST_BLACK


def test_a_walk_waits_for_long_lines(sample):
    win = Way((sample("near_0"), 0.5), (sample("walk_black"), 3), (sample("caption_long_three"), 32.3), (sample("walk_black"), 1), (sample("scene_room"), 99))
    rep = walk(win, ("w", 2))
    assert "秒后亮了" in rep.text and "出过 1 段字" in rep.text and (win.capture() == sample("scene_room")).all()


@pytest.mark.parametrize("each", [False, True])
def test_they_fit_on_a_sheet_with_the_pictures_of_the_legs(sample, each):
    win = Way((sample("near_0"), 0.7), *scene(sample))
    rep = walk(win, ("w", 0.5), ("a", 2), each_picture=each)
    assert len(rep.pages) == 2 + each and Kit(None).sheet(rep.pages).width >= 1000


def test_without_any_nothing_is_said_of_them(sample):
    rep = walk(Way((sample("near_0"), 0.5), (sample("walk_black"), 2), (sample("scene_room"), 99)), ("w", 2))
    assert "2.0 秒后亮了。" in rep.text.replace("1.9", "2.0") and "段字" not in rep.text and not rep.pages
