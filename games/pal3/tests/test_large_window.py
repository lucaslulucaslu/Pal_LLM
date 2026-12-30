"""The window twice as large: what the tools get of it is as it was at 800 x 600."""

import numpy as np
from fake_pal3 import Pal3, place
from PIL import Image

from games.pal3 import atlas as A
from games.pal3.kit import Kit


def enlarged(frame: np.ndarray) -> Image.Image:
    """As the game does it with boxes and the small map: one point further to the left, and blurred."""
    left = np.concatenate((frame[:, 1:], frame[:, -1:]), axis=1)
    return Image.fromarray(left).resize((1600, 1200), Image.Resampling.BILINEAR)


def test_the_picture_is_brought_back_to_the_old_one():
    w = Pal3([place([(150, 150, 420, 190)])], (170, 170))
    for talk in (0, 5):
        w.talk = w.t + talk
        old = w.capture()
        large = enlarged(old)
        new, halved = Kit.native(large), np.asarray(large.reduce(2))
        assert new.shape == old.shape == (600, 800, 3)
        off, before = (np.abs(f.astype(int) - old).mean() for f in (new, halved))
        assert off < before / 3, (talk, off, before)
        assert A.talks(new) == A.talks(old) and A.is_open(new) == A.is_open(old)
        if not talk:
            a, b = A.read(new), A.read(old)
            assert ((a == A.WALL) == (b == A.WALL)).mean() > 0.99


def test_a_window_of_the_old_size_is_left_as_it_is():
    f = np.random.default_rng(0).integers(0, 256, (600, 800, 3)).astype(np.uint8)
    assert (Kit.native(Image.fromarray(f)) == f).all()
