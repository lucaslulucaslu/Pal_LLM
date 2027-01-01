"""A step of a shortcut that clicks on the disk with the orders before it is there, on pictures from 20261231-205501. The spell that was still going on
changed 0.36 of the picture, so the step was taken for done, and the next one, meant for a list, could hit the disk."""

import numpy as np
import pytest
from test_walk_to import Walk

from games.pal3 import atlas as A
from games.pal3.kit import Kit
from pal_llm.shortcuts import Shortcuts


class Film(Walk):
    """The pictures go by whatever is clicked, and the clicks are kept."""

    def __init__(self, *parts):
        super().__init__(None, *parts)
        self.clicked, self.clicks = 0.0, []

    def click(self, x, y, button="left", seconds=0) -> None:
        self.clicks.append((x, y))


def film(sample, *parts) -> Film:
    return Film(*(([sample(name) if isinstance(name, str) else name], seconds) for name, seconds in parts))


def run(win, *spots, before=1.0) -> tuple[str, bool]:
    """The shortcut begins after so many seconds."""
    k, s = Kit(win), Shortcuts()
    k.win.sleep(before)
    k.win.capture()
    moves = {t.name: t.do for t in k.tools() if t.move}
    s.make("做", "", [{"tool": "click", "args": {"x": x, "y": y}} for x, y in spots], moves, {})
    text, _, whole = s.run("做", {}, 1, moves, k)
    return text, whole


@pytest.mark.parametrize("name, spots", [("early_medicine", [(86, 460), (62, 321)]), ("early_spell", [(86, 349), (78, 397)])])
def test_a_click_before_the_disk_is_there_stops_the_shortcut_at_once(sample, name, spots):
    """t=313.9, and t=528.1, where the second click hit the sign in the middle of the disk, and the girl struck instead of casting her spell."""
    win = film(sample, (f"{name}_0", 0.5), (f"{name}_1", 1.0), (f"{name}_2", 99))
    text, whole = run(win, *spots)
    assert not whole and win.clicks == spots[:1], text
    assert "第 1 步" in text and "这一步开始时指令盘还没有出来" in text and "现在已经出来了" in text, text


def test_it_says_so_if_the_disk_is_still_not_there(sample):
    win = film(sample, ("early_spell_0", 0.5), ("early_spell_1", 1.0), ("early_medicine_1", 99))
    text, whole = run(win, (86, 349), (78, 397))
    assert not whole and len(win.clicks) == 1 and "现在还没有出来" in text, text


def test_a_disk_that_comes_in_time_for_the_click_is_opened(sample):
    """t=432.4: it came 0.09 s after the call and went at 0.46, so there is nothing to stop for."""
    win = film(sample, ("early_opened_0", 0.5), ("early_opened_1", 0.6), ("early_opened_2", 0.4), ("early_opened_3", 99))
    text, whole = run(win, (86, 349))
    assert whole and "做完了" in text, text


def test_a_disk_that_stays_has_not_been_opened_whatever_else_changes(sample):
    there = sample("orders_cursor")
    flash = there.copy()
    flash[60:300, 200:] = 255 - flash[60:300, 200:]
    assert A.orders(flash) and A.fights(flash)
    win = film(sample, (there, 1.05), (flash, 99))
    text, whole = run(win, (86, 460), (62, 321))
    assert not whole and len(win.clicks) == 1 and "指令盘还开着" in text, text


def test_a_row_of_a_list_may_lie_where_the_disk_was(sample):
    """The row at (80, 397) is on the sign in the middle. The order is given with it, and by the end the next one waits with the disk."""
    win = film(sample, ("orders_cursor", 0.5), ("orders_list", 0.7), ("orders_none", 0.3), ("orders_first", 99))
    assert A.turn(sample("orders_list")) and not np.array_equal(sample("orders_list"), sample("orders_first"))
    text, whole = run(win, (80, 397))
    assert whole and "做完了" in text, text
