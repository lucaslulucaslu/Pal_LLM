"""Twenty sentences at a time, on pictures from the recordings. With 12, 36 of the 67 readings in one run ended only because it was full,
and the player had to ask for the rest each time."""

import numpy as np
import pytest
from test_wandering_sword import TALKS, TOLD, read, sentences

from games.wandering_sword.kit import INK, STRIP, Kit

WIDE = "talk_told_wide"  # told by nobody, all across


def shown(pages):
    """What the player gets, without the number and the frame around it."""
    im = np.asarray(Kit(None).sheet(pages))
    return im[: im.shape[0] - 6, 30:-4]


def test_twenty_sentences_come_at_once_in_full_size(sample):
    a, b = sample("talk_who"), sample("talk_xiaotong")
    rep, win = read([[(p, 9)] for p in [a, b] * 15])
    assert "翻了 20 句" in rep.text and len(win.presses) == 19 and len(sentences(rep)) == 20
    im = shown(rep.pages)
    assert im.shape == (20 * 74, 1000, 3), "nothing is made smaller"
    assert all((im[74 * i :][:46] == p[587:633, 130:1130]).all() for i, p in enumerate([a, b] * 10)), "in their order"


@pytest.mark.parametrize("name", ["talk_three_lines", "talk_long_name", WIDE, *TALKS, *TOLD])
def test_nothing_of_the_writing_is_lost(sample, name):
    """The name is moved up beside the sentence. The first three are the longest in the recordings."""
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
