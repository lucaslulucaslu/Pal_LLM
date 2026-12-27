"""Pictures of different sizes in one report. A shortcut that read a talk and also kept whole pictures, or read two talks of
different length, did all its steps, and then broke off with a ValueError while they were put on one sheet."""

import numpy as np
import pytest
from test_wandering_sword import TalkWindow

from games.wandering_sword.kit import STRIP, Kit, closer
from pal_llm.shortcuts import Shortcuts


def number(im, y, x=0):
    """The white of the number left of a picture."""
    return (im[y : y + 30, x : x + 30].min(2) > 150).sum()


def test_a_shortcut_with_two_talks_and_whole_pictures(sample):
    a, b, c, room = (sample(n) for n in ("talk_who", "talk_xiaotong", "talk_headache", "scene_room"))
    win = TalkWindow([[(a, 9)], [(b, 9)], [(room, 6), (c, 9)], [(sample("scene_village"), 9)]])
    kit, short = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in kit.tools() if t.move}
    talk = {"tool": "read_dialogue", "args": {"wait": 1}}
    short.make("翻两次", "", [talk, {"tool": "wait", "args": {"seconds": 2, "pictures": 2}}, {**talk, "args": {"wait": 6}}], moves, {})
    text, pages, whole = short.run("翻两次", {}, 1, moves, kit)
    assert whole and "翻了 2 句" in text and "翻了 1 句" in text and [len(p) for p in pages] == [240, 720, 720, 120]

    im = np.asarray(kit.sheet(pages))
    first, last = closer(pages[0]), closer(pages[3])
    assert (im[: len(first), 30:1030] == first).all() and (im[-6 - len(last) : -6, 30:1030] == last).all(), "in full size"
    rooms = im[len(first) + 6 : -6 - len(last)]
    assert rooms.shape == (347, 1280, 3) and (rooms[:341, 30:636] == rooms[:341, 670:1276]).all(), "side by side, as they were without a talk"
    assert (rooms[:341, 30:636].mean((0, 1)) == pytest.approx(room.mean((0, 1)), abs=1))
    alone = np.asarray(Kit(None).sheet(pages[1:3]))
    assert number(alone, 0) != number(rooms, 0) == number(alone, 0, 640) and number(rooms, 0, 640), "they are the second and the third"


@pytest.mark.parametrize("order", [1, -1])
def test_a_long_talk_and_a_picture_go_on_one_sheet(sample, order):
    """The model gets no larger sheet than before, and nothing is left out."""
    a, b, room = sample("talk_who"), sample("talk_xiaotong"), sample("scene_room")
    talk = np.vstack([p[STRIP] for p in [a, b] * 10])
    im = Kit(None).sheet([talk, room][::order])
    assert im.width <= 1280 and 1480 < im.height <= 1500
    k = (im.width - 34) / 1280  # of the picture, the wider of the two
    assert k > 0.65 and (im.height - 12 - 720 * k) / 1480 == pytest.approx(k, abs=0.03), "both made smaller alike"
