"""A step of a shortcut that did nothing is noticed where grass, mist and torches move by themselves. Twice a shortcut that saves the
game clicked on nothing but the scene, step after step, and said it was done."""

import numpy as np
import pytest
from fake_window import FakeWindow

from games.wandering_sword.kit import Kit
from pal_llm.shortcuts import Shortcuts


class Film:
    """What the game showed after a step, one picture every 0.3 s."""

    def __init__(self, pictures):
        self.pictures, self.t = pictures, 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def capture(self):
        return self.pictures[min(int(self.t / 0.3), len(self.pictures) - 1)]


@pytest.mark.parametrize("scene", ["idle_camp", "idle_grass"])
def test_a_click_on_nothing_in_a_recorded_scene(sample, scene):
    before, after = sample(f"{scene}_before"), [sample(f"{scene}_{i}") for i in range(4)]
    assert Kit(Film(after)).same(before, after[0])


@pytest.mark.parametrize("scene", ["idle_camp", "idle_grass"])
def test_something_small_that_opens_in_such_a_scene(sample, scene):
    before, after = sample(f"{scene}_before"), [sample(f"{scene}_{i}").copy() for i in range(4)]
    for f in after:
        f[300:360, 500:800] = 20  # a list of two answers
    assert not Kit(Film(after)).same(before, after[0])


def test_another_scene_is_seen_at_once(sample):
    win = Film([sample("idle_grass_0")])
    assert not Kit(win).same(sample("idle_camp_0"), sample("idle_grass_0")) and win.t == 0


def test_a_step_that_sets_something_going(sample):
    """The blow of a sword begins with little, then the whole field moves."""
    before = sample("fight_aim")
    first = before.copy()
    first[200:280, 600:660] = 255
    assert not Kit(Film([first, sample("fight_others"), sample("fight_others_near")])).same(before, first)


def test_a_gathering_is_seen_when_its_button_goes(sample):
    """The key was pressed beside a flower: for 2 s only the hero moved, and a shortcut stopped there though all went well."""
    before, first, *rest = (sample(f"gather_{n}") for n in ("before", "0", "1", "2", "2", "done"))
    assert not Kit(Film([first, *rest])).same(before, first)


def test_a_key_that_leaves_the_button_there_did_nothing(sample):
    before, *there = (sample(f"gather_{n}") for n in ("before", "0", "1", "2"))
    win = Film(there)
    assert Kit(win).same(before, there[0]) and win.t < 3.5


class Meadow(FakeWindow):
    """The little game with grass that sways on a tenth of the field, all the time."""

    def _picture(self):
        f = super()._picture()
        blades = np.random.default_rng(int(self.t * 20)).random((60, 384)) < 0.3
        f[240:300, 100:484][blades] = (150, 190, 90)
        return f


def use(*steps):
    win, short = Meadow(), Shortcuts()
    kit = Kit(win)
    moves = {t.name: t.do for t in kit.tools() if t.move}
    short.make("试", "", [{"tool": t, "args": a} for t, a in steps], moves, {})
    text, _, whole = short.run("试", {}, 1, moves, kit)
    return win, text, whole


def test_a_shortcut_stops_at_a_click_on_grass():
    win, text, whole = use(("click", {"x": 200, "y": 270}), ("click", {"x": 580, "y": 30}))
    assert not whole and "停在第 1 步（click）" in text and "没起作用" in text and len(win.log) == 1, text


def test_a_shortcut_goes_on_after_what_worked_and_after_waiting():
    win, text, whole = use(("click", {"x": 580, "y": 30}), ("wait", {"seconds": 1}), ("click", {"x": 580, "y": 30}))
    assert whole and win.pressed == 2, text


def test_a_shortcut_goes_on_after_wait_turn(monkeypatch):
    """Cells that are blue already: it comes back at once, with nothing changed."""
    monkeypatch.setattr("games.wandering_sword.kit.stage", lambda f: "blue")
    win, text, whole = use(("wait_turn", {}), ("click", {"x": 580, "y": 30}))
    assert whole and "蓝格亮着" in text and win.pressed == 1, text
