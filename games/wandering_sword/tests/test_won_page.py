"""The page after a fight: while its numbers count, a click only makes them jump to their end, and the next one closes the page.
A shortcut with two clicks stopped after the first, which "had done nothing"."""

import numpy as np
from test_wait_turn import Film

from games.wandering_sword.kit import Kit, counted
from pal_llm.shortcuts import Shortcuts


class WonWindow(Film):
    """The page as it was recorded; each click brings the next of `stages`, a list of pictures that take turns every 0.2 s."""

    def __init__(self, *stages):
        self.stages, self.t, self.clicks = list(stages), 0.0, 0

    def capture(self):
        return self.stages[0][int(self.t / 0.2) % len(self.stages[0])]

    def click(self, *_):
        self.clicks += 1
        if len(self.stages) > 1:
            self.stages.pop(0)


def two_clicks(win):
    kit, short = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in kit.tools() if t.move}
    short.make("收", "", [{"tool": "click", "args": {"x": 640, "y": 500}}] * 2, moves, {})
    text, _, whole = short.run("收", {}, 1, moves, kit)
    return text, whole


def test_numbers_that_count_and_that_stand(sample):
    assert counted(sample("won_counting_before"), sample("won_counting"))
    assert counted(sample("won_counting"), sample("won_jumped"))
    assert not counted(sample("won_jumped"), sample("won_jumped_later"))


def test_numbers_that_jumped_are_a_change(sample):
    """0.001 of the picture, less than what counts as nothing."""
    win = Film((sample("won_jumped"), 0.1), (sample("won_jumped_later"), 9))
    assert not Kit(win).same(sample("won_counting"), sample("won_jumped"))


def test_a_shortcut_goes_on_when_a_click_made_the_numbers_jump(sample):
    counting,standing = [sample("won_counting_before"), sample("won_counting")], [sample("won_jumped"), sample("won_jumped_later")]
    win = WonWindow(counting, standing, [sample("scene_village")])
    text, whole = two_clicks(win)
    assert whole and win.clicks == 2, text


def test_a_shortcut_stops_when_the_click_was_lost(sample):
    for page in (["won_jumped", "won_jumped_later"], ["won_counting_before", "won_counting"]):
        win = WonWindow([sample(n) for n in page])
        text, whole = two_clicks(win)
        assert not whole and win.clicks == 1 and "停在第 1 步" in text, text


def test_only_the_numbers_of_that_page_are_looked_at(sample):
    other = sample("scene_village").copy()
    other[246:260, 625:690] = np.where(np.arange(65)[:, None] % 2, 255, 0)
    win = Film((other, 9))
    assert not Kit(win).same(sample("scene_village"), sample("won_jumped"))
    assert Kit(win).same(other, other) and win.t == 0
