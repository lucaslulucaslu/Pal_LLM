"""As many sentences at a time as fit on one sheet, on pictures from the recordings. With 20 at most, 12 of the 34 readings in one run
ended only because of that, and the player had to ask for the rest each time."""

import numpy as np
import pytest
from test_wandering_sword import TALKS, TOLD, read, sentences

from games.wandering_sword.kit import GROUND, INK, STRIP, Kit, closest

WIDE = "talk_told_wide"  # told by nobody, all across
TWO = ["talk_two_lines", "talk_two_lines_next"]


def shown(pages):
    """What the player gets, without the number and the frame around it."""
    im = np.asarray(Kit(None).sheet(pages))
    return im[: im.shape[0] - 6, 30:-4]


@pytest.mark.parametrize("names, count", [(["talk_who", "talk_xiaotong"], 48), (TWO, 27)])
def test_as_many_sentences_come_at_once_as_fit_in_full_size(sample, names, count):
    a, b = (sample(n) for n in names)
    rep, win = read([[(p, 9)] for p in [a, b] * 30])
    assert f"翻了 {count} 句" in rep.text and "最多" in rep.text and len(win.presses) == count - 1 and len(sentences(rep)) == count
    im, h = shown(rep.pages), {48: 28, 27: 52}[count]
    assert im.shape == (count * (h + 2), 1000, 3) and 1418 < len(im) <= 1494, "nothing is made smaller"
    for i, p in enumerate(([a, b] * 30)[:count]):  # in their order
        one = im[i * (h + 2) :][: h + 2]
        assert (one[:h, 236:] == p[587 : 587 + h, 366:1130]).all() and (one[:28, :215] == p[674:702, 130:345]).all()
        assert (one[h:] == GROUND).all(), "a line between two sentences"


@pytest.mark.parametrize("name, h", [("talk_three_lines", 74), ("talk_long_name", 28), ("talk_gold_words", 28), *((n, 52) for n in TWO), *((n, 28) for n in TALKS)])
def test_close_together_nothing_of_the_writing_is_lost(sample, name, h):
    """Only rows without any writing are left out. The first two samples are the longest in the recordings."""
    f = sample(name)
    one, ink = closest(f[STRIP]), f.max(2) > INK
    assert len(one) == h + 2 and (one[:h, 236:915] == f[587 : 587 + h, 366:1045]).all()
    assert ink[563 + h : 587 + h, 366:1045].any() and not ink[587 + h : 712, 366:1045].any()
    assert (one[:28, :215] == f[674:702, 130:345]).all() and ink[674:702, 130:345].sum() > 100


@pytest.mark.parametrize("name", [WIDE, *TOLD])
def test_what_nobody_says_keeps_all_its_rows(sample, name):
    f = sample(name)
    assert (closest(f[STRIP])[:74] == f[587:661, 130:1130]).all() and (f[590:610, 330:940].min(2) > INK).any()


@pytest.mark.parametrize("name", ["talk_three_lines", "talk_long_name", WIDE, *TALKS, *TOLD])
def test_nothing_of_the_writing_is_lost(sample, name):
    """Up to twenty: the name is moved up beside the sentence. The first three are the longest in the recordings."""
    f = sample(name)
    im, ink = shown([f[STRIP]]), f.min(2) > INK
    if name in [WIDE, *TOLD]:
        assert (im[:46] == f[587:633, 130:1130]).all() and ink[590:610, 330:940].any()
    else:
        assert (im[:, 236:915] == f[587:661, 366:1045]).all() and not ink[661:712, 366:1045].any()
        assert (im[46:, :215] == f[674:702, 130:345]).all() and ink[674:702, 130:345].sum() > 100


def test_other_pictures_are_shown_as_before(sample):
    f = sample("scene_room")
    assert (np.asarray(Kit(None).sheet([f]))[: f.shape[0], 30:200] == np.asarray(super(Kit, Kit(None)).sheet([f]))[: f.shape[0], 30:200]).all()
