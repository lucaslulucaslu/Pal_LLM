"""`wait` in a fight, on pictures from 20270101-044102, t=659 to 664: the player's shortcuts end with one of 4 or 8 s, and the disk with the orders had
been there for seconds by then. But it comes while the boss still strikes."""

import pytest
from test_walk_to import Walk

from games.pal3.atlas import orders
from games.pal3.kit import OFF_DISK, QUIET, QUIET_FOR, SCENE, Kit
from pal_llm.pictures import differing
from pal_llm.shortcuts import Shortcuts


def turns(sample, name):
    """Two pictures half a second apart, over and over."""
    return [sample(f"{name}_0")] * 5 + [sample(f"{name}_1")] * 5


def fight(sample, *parts) -> Walk:
    win = Walk(sample("quiet_before"), *parts)
    win.clicked = 0.0
    return win


def test_blows_are_told_from_standing_still(sample):
    for name, still in (("quiet_strikes", False), ("quiet_stands", True)):
        a, b = sample(f"{name}_0"), sample(f"{name}_1")
        assert orders(a) and orders(b) and bool(differing(a[SCENE], b[SCENE])[OFF_DISK[SCENE]].mean() < QUIET) is still


def test_it_ends_once_the_disk_is_there_and_all_stand_still(sample):
    win = fight(sample, ([sample("quiet_before")], 2.5), (turns(sample, "quiet_strikes"), 2.0), (turns(sample, "quiet_stands"), 99))
    rep = Kit(win).wait(8)
    assert rep.ok and "指令盘开着" in rep.text and "没有等满 8 秒" in rep.text, rep.text
    assert 4.5 + QUIET_FOR <= win.t < 4.5 + QUIET_FOR + 1


def test_it_goes_on_while_they_strike_or_there_is_no_disk(sample):
    win = fight(sample, (turns(sample, "quiet_strikes"), 99))
    rep = Kit(win).wait(4)
    assert "等了 4 秒。指令盘开着。" in rep.text and 4 <= win.t < 4.2, rep.text
    win = fight(sample, ([sample("quiet_before")], 99))
    rep = Kit(win).wait(4)
    assert "等了 4 秒。指令盘没有开着。" in rep.text and 4 <= win.t < 4.2, rep.text


def test_a_disk_that_goes_again_does_not_end_it(sample):
    """20261231-205501, t=773: it was there for 1.15 s, with little moving, until the last enemy fell."""
    win = fight(sample, ([sample("quiet_before")], 1.0), (turns(sample, "quiet_stands"), 1.15), ([sample("orders_won")], 99))
    rep = Kit(win).wait(5)
    assert "指令盘" not in rep.text and win.t >= 5, rep.text


@pytest.mark.parametrize("name", ["street", "menu", "orders_won"])
def test_elsewhere_it_waits_as_long_as_it_is_told(sample, name):
    win = Walk(sample(name))
    rep = Kit(win).wait(5)
    assert rep.text.startswith("等了 5 秒。画面变了") and 5 <= win.t < 5.1, rep.text


def test_the_pictures_from_on_the_way(sample):
    win = fight(sample, ([sample("quiet_before")], 99))
    assert len(Kit(win).wait(8, 3).pages) == 3
    win = fight(sample, ([sample("quiet_before")], 3.5), (turns(sample, "quiet_stands"), 99))
    assert len(Kit(win).wait(8, 3).pages) == 2  # at 2 and 4 s


def test_as_the_last_step_of_a_shortcut(sample):
    win = fight(sample, ([sample("quiet_before")], 2.5), (turns(sample, "quiet_stands"), 99))
    k, s = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in k.tools() if t.move}
    s.make("等", "", [{"tool": "wait", "args": {"seconds": 8}}, {"tool": "wait_for_orders", "args": {}}], moves, {})
    text, _, went = s.run("等", {}, 1, moves, k)
    assert went and "没有等满" in text and "已经开着" in text and win.t < 5.5, text
