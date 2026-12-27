"""Four clicks on a "+" took the amount from 1 to 5, and each was told as having changed nothing."""

import re

import pytest
from fake_window import FakeWindow

from games.wandering_sword.kit import Kit
from pal_llm.shortcuts import Shortcuts


class Shop(FakeWindow):
    """Shows one recorded picture until it is clicked on or pointed at, then the other."""

    def __init__(self, before, after):
        super().__init__()
        self.shown, self.after = before, after

    def capture(self):
        return self.shown

    def click(self, *a, **k):
        self.shown = self.after

    def point(self, *a, **k):
        return self.after


def test_a_number_that_goes_up_is_a_change(sample):
    for do in ("click", "point"):
        text = getattr(Kit(Shop(sample("amount_one"), sample("amount_two"))), do)(777, 294).text
        assert "没有变化" not in text and "很小一点" in text, text
        x, y, x2, y2 = map(int, re.search(r"都在 \((\d+), (\d+)\) 到 \((\d+), (\d+)\)", text).groups())
        assert 570 < x < x2 < 615 and 280 < y < y2 < 360, "the amount and what it costs"


def test_a_click_that_does_nothing_is_still_told_so(sample):
    text = Kit(Shop(sample("still_before"), sample("still_after"))).click(804, 675).text
    assert "画面没有变化" in text, text


def test_greater_changes_are_told_as_before(sample):
    assert "画面变了" in Kit(Shop(sample("still_before"), sample("amount_one"))).click(804, 675).text


def same(before, after):
    return Kit(Shop(after, after)).same(before, after)


@pytest.mark.parametrize("before, after", [
    ("amount_one", "amount_two"), ("amount_use_1_selected", "amount_use_5_selected"),
    ("amount_use_5_selected", "amount_use_6_caret"), ("amount_use_5_caret", "amount_use_6_caret"),  # the two most alike
    ("amount_notice_1", "amount_notice_2"),  # a notice across the box, then gone
    ("amount_use_1", "amount_use_1_selected"), ("amount_use_1", "amount_use_1_caret"),  # clicked into, to be typed over
    ("amount_buy_1", "amount_buy_1_caret"),  # clicked into twice: nothing is selected
    ("meridian_up_before", "meridian_up_after"), ("meridian_up_one_before", "meridian_up_one_after"),  # points spent on the one chosen
    ("meridian_other_before", "meridian_other_after"),  # another one chosen
    ("inherit_helmet_before", "inherit_helmet_after"), ("inherit_clothes_before", "inherit_clothes_after"),  # 340 to 240, 480 to 460
])  # fmt: skip
def test_a_step_that_changes_a_number_did_something(sample, before, after):
    assert not same(sample(before), sample(after))


@pytest.mark.parametrize("before, after", [
    ("amount_two", "amount_two"), ("amount_use_1_selected", "amount_use_1_caret"), ("amount_use_1_caret", "amount_use_1_selected"),
    ("amount_use_5_selected", "amount_use_5_caret"),  # no longer selected, but the same number
    ("fold_before", "fold_after"),  # 1660 px: the mark around what was clicked before goes
    ("amount_buy_1_caret", "amount_buy_1_caret_gone"), ("amount_buy_1", "amount_buy_1_caret_gone"),
    ("meridian_glow_before", "meridian_glow_after"),  # 628 px: only the glow around the one chosen already
])  # fmt: skip
def test_carets_and_marks_that_go_are_no_change(sample, before, after):
    assert same(sample(before), sample(after))


class Counter(FakeWindow):
    """Two is the most one can buy here."""

    def __init__(self, *pictures):
        super().__init__()
        self.pictures = pictures

    def capture(self):
        return self.pictures[min(len(self.log), len(self.pictures) - 1)]


def stops_at_the_second(win):
    """A shortcut of three times the same click, of which only the first does something."""
    kit, short = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in kit.tools() if t.move}
    short.make("点", "", [{"tool": "click", "args": {"x": 777, "y": 294}}] * 3, moves, {})
    text, _, whole = short.run("点", {}, 1, moves, kit)
    assert not whole and "停在第 2 步" in text and "没起作用" in text and len(win.log) == 2, text


@pytest.mark.parametrize("before, after", [
    ("amount_one", "amount_two"), ("meridian_up_before", "meridian_up_after"), ("inherit_helmet_before", "inherit_helmet_after"),
])  # fmt: skip
def test_a_shortcut_goes_on_until_the_number_stays(sample, before, after):
    stops_at_the_second(Counter(sample(before), sample(after)))


class Field(Counter):
    """Once it has been clicked into, the caret is there for 0.25 s and gone for 0.25 s."""

    def capture(self):
        before, there, gone = self.pictures
        return before if not self.log else there if self.t % 0.5 < 0.25 else gone


@pytest.mark.parametrize("start", [0, 0.1, 0.2, 0.3, 0.4])
def test_a_shortcut_goes_on_after_a_click_that_brings_the_caret(sample, start):
    win = Field(sample("amount_buy_1"), sample("amount_buy_1_caret"), sample("amount_buy_1_caret_gone"))
    win.t = start  # the caret may be gone at any of the looks
    stops_at_the_second(win)


def test_the_caret_is_looked_for_only_where_there_may_be_one(sample):
    for name, most in (("amount_buy_1", 0.5), ("amount_buy_1_caret", 0), ("amount_use_1_selected", 0), ("meridian_up_before", 0)):
        win = Counter(sample(name))
        assert Kit(win).mark() is not None and win.t <= most, name
