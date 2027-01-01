"""Steps of a shortcut in a fight, on pictures from the recordings: has the order been given?"""

import numpy as np
import pytest
from test_walk_to import Walk

from games.pal3 import atlas as A
from games.pal3.kit import Kit
from pal_llm.shortcuts import Shortcuts


class Fight(Walk):
    def __init__(self, before, after, every=0.4):
        """`after`: what is to be seen after the click, one picture for `every` seconds, the last one for good."""
        super().__init__(before, *(([f], every) for f in after[:-1]), ([after[-1]], 99))


def strike(win) -> tuple[str, bool]:
    k, s = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in k.tools() if t.move}
    s.make("砍", "", [{"tool": "click", "args": {"x": 214, "y": 262}}], moves, {})
    text, _, whole = s.run("砍", {}, 1, moves, k)
    return text, whole


def test_a_stroke_after_which_he_is_back_at_once_has_been_done(sample):
    """20261229-132229, t=2474.3: he ran, struck and stood where he had been, all within the time in which it is watched what moves by itself."""
    text, whole = strike(Fight(sample("stroke_0"), [sample(f"stroke_{i}") for i in range(1, 13)], 0.2))  # as it was, 0.2 s apart
    assert whole and "做完了" in text, text


def test_an_order_that_is_followed_only_after_a_still_picture_has_been_given(sample):
    """He left the bar up to 0.38 s after the click; the step may have ended after 0.25 s."""
    text, whole = strike(Fight(sample("stroke_0"), [sample("stroke_0"), sample("stroke_1")], 0.38))
    assert whole and "做完了" in text, text


def test_a_stroke_has_been_done_though_the_next_one_waits_by_then(sample):
    """20261229-055324, t=926.6: at the end somebody else stands in the box of the bar."""
    first, gone, others = (sample(f"next_waits_{i}") for i in range(3))
    assert A.turn(first) and A.turn(others) and A.turn(gone) is False
    win = Fight(first, [gone, others], 0.2)
    k = Kit(win)
    a = k.mark()
    k.click(385, 185)
    b, seen = k.mark(), win.t
    assert A.turn(b) and not k.same(a, b) and win.t == seen  # without watching any longer


def test_a_click_that_gives_no_order_has_had_no_effect(sample):
    """20261228-211726, t=533: he waits in the box before and after."""
    before, after = sample("no_order_0"), sample("no_order_1")
    assert A.turn(before) and A.turn(after) and not A.acted(before, after)
    text, whole = strike(Fight(before, [before]))
    assert not whole and "没起作用" in text, text


def test_an_enemy_that_passes_the_box_is_no_order(sample):
    before, after = sample("stroke_0"), sample("stroke_1").copy()
    after[5:27, 682:701] = before[5:27, 682:701]  # above the bar nothing has changed
    assert A.acted(before, sample("stroke_1")) and not A.acted(before, after)


def test_an_order_is_seen_though_an_enemy_blinks_in_the_box(sample):
    """20261231-191825, t=2211.9: the cursor pointed at an enemy whose sign was in the box as well, and it was violet just then."""
    before, after = sample("blink_0"), sample("blink_2")
    assert A.turn(before) is None and A.stands(before) and not A.stands(after) and A.acted(before, after) and not A.acted(before, before)
    text, whole = strike(Fight(before, [sample(f"blink_{i}") for i in range(1, 13)], 0.2))  # as it was, 0.2 s apart
    assert whole and "做完了" in text, text


def test_before_a_black_sky_the_box_is_read_too(sample):
    """There fewer than half of the white lines of the bar are light enough, 20261231-085620, t=1648, and 20261231-121351, t=165."""
    waits, empty = sample("black_sky_waits"), sample("orders_bar_hidden")
    assert A.turn(waits) and A.turn(empty) is False and not A.stands(empty)
    given = waits.copy()
    given[5:40, 680:703] = empty[5:40, 680:703]
    assert A.acted(waits, given) and not A.acted(waits, waits)


def test_a_flash_is_nobody_who_waits(sample):
    f = sample("blink_0").copy()
    f[30:40, 680:703] = 252
    assert not A.stands(f) and not A.stands(np.full((600, 800, 3), (180, 155, 240), np.uint8)) and not A.stands(np.zeros((720, 1280, 3), np.uint8))


@pytest.mark.parametrize("before, after", [("got_first", "got_next"), ("got_next", "got_same")])
def test_a_box_that_says_the_same_as_the_last_one_may_be_the_next(sample, before, after):
    """20261230-043433, t=642 to 648: 140 文钱 and then 鼠儿果 three times, a key for each, but the last two changed nothing except how she stands."""
    sways = sample(before).copy()  # they never stand still: as they stood before, but with the box as it is now
    sways[255:340, 290:510] = sample(after)[255:340, 290:510]
    win = Fight(sample(before), [sample(after), sways] * 10, 0.3)
    text, whole = strike(win)
    assert whole and "做完了" in text, text


@pytest.mark.parametrize("name, wanted", [("got_first", True), ("got_next", True), ("sea_by_day", False), ("choice_yes", False), ("choice_six", False), ("menu", False), ("stroke_0", False), ("street", False), ("talk", False), ("blue_page", False)])
def test_the_box_with_what_they_get_is_recognised(sample, name, wanted):
    assert A.gets(sample(name)) is wanted
    assert not A.gets(np.zeros((720, 1280, 3), np.uint8)) and not A.gets(np.full((600, 800, 3), (60, 150, 220), np.uint8))


@pytest.mark.parametrize("name", ["street", "page_right", "menu", "he_can_walk"])
def test_there_is_no_bar_outside_of_a_fight(sample, name):
    assert A.turn(sample(name)) is None and A.turn(np.zeros((720, 1280, 3), np.uint8)) is None
