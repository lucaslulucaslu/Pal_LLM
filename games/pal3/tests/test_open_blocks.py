"""Blocks as large as squares, orange all over, with narrow gaps of teal between them, drawn block by block as he goes on. So they are in 神魔之井 from 戊 on, 20261231-125946, t=1475. Drawn here, nothing is recorded."""

import numpy as np
import pytest

from games.pal3 import atlas as A

LIGHT = 78  # px to each side of him that light up there
DRAWN = {A.WALL: (177, 105, 38), A.SOLID: (10, 116, 121), A.UNSEEN: (38, 62, 112)}


class Blocks:
    """A piece of such a place: `codes` of all of it, and what of it has been lit."""

    def __init__(self, codes: np.ndarray):
        self.codes, self.lit = np.pad(codes, 200), np.zeros(np.add(codes.shape, 400), bool)

    def seen_from(self, x: int, y: int) -> np.ndarray:
        x, y = x + 200, y + 200
        across, down = ((slice((v - LIGHT) // 5 * 5, (v + LIGHT) // 5 * 5)) for v in (x, y))
        self.lit[down, across] = True
        r, c = y - A.HERO[0], x - A.HERO[1]
        part = np.where(self.lit, self.codes, A.UNSEEN)[r : r + A.SIZE[0], c : c + A.SIZE[1]]
        out = np.full((600, 800, 3), 90, np.uint8)
        out[A.TOP - 6 : A.TOP + A.SIZE[0] + 4, A.LEFT - 4 : A.LEFT + A.SIZE[1] + 4] = DRAWN[A.UNSEEN]
        out[395:550, 36:39], out[395:550, 215:219] = (119, 131, 199), (60, 80, 200)  # its frame
        for code, colour in DRAWN.items():
            out[A.TOP : A.TOP + A.SIZE[0], A.LEFT : A.LEFT + A.SIZE[1]][part == code] = colour
        return out


def field(shift: int = 0) -> Blocks:
    """Four blocks beside each other with gaps of 10 px between them, as on the side called 丁: 700 x 460 px, a pit in the middle."""
    codes = np.full((460, 700), A.WALL, np.uint8)
    pits = ((0, 460, 0, 15), (0, 460, 685, 700), (445, 460, 0, 700), (0, 40, 0, 150), (0, 15, 150, 700))
    gaps = ((40, 50, 150, 420), (15, 40, 420, 430), (130, 140, 60, 200), (140, 230, 60, 70), (150, 330, 260, 460), (100, 110, 520, 640), (110, 180, 520, 530), (230, 240, 560, 685), (300, 310, 90, 200), (310, 380, 190, 200), (390, 400, 300, 480), (330, 390, 560, 570), (330, 340, 570, 640))
    for t, b, l, r in (*pits, *gaps):
        codes[t:b, l:r] = A.SOLID
    return Blocks(codes if not shift else np.roll(codes, (shift, 3 * shift), (0, 1)))


def along(*corners, step: int) -> list:
    out = [corners[0]]
    for (x, y), (u, v) in zip(corners, corners[1:]):
        n = max(1, round(max(abs(u - x), abs(v - y)) / step))
        out += [(round(x + (u - x) * k / n), round(y + (v - y) * k / n)) for k in range(1, n + 1)]
    return out


# Once around the pit: 1,900 px
ROUND = ((110, 230), (110, 230), (230, 100), (400, 90), (500, 60), (600, 170), (520, 260), (620, 290), (520, 420), (300, 360), (230, 420), (130, 420), (130, 260), (110, 230))


def walk(a: A.Atlas, place: Blocks, steps: list, dt: float = 0.15) -> tuple:
    """He goes along there, one look at each step; where he is on our map less where he is there, at the end."""
    for x, y in steps:
        a.look(place.seen_from(x, y), dt)
    return a.pos[0] - steps[-1][0], a.pos[1] - steps[-1][1]


@pytest.mark.parametrize("step", [5, 7])  # px from one look to the next: he goes 35 px in a second
def test_he_is_followed_all_around(step):
    """He was lost after the first 40 px, and nine maps were begun on that side within four minutes."""
    a, place = A.Atlas(), field()
    off = walk(a, place, [ROUND[0]] * 4)
    end = walk(a, place, along(*ROUND, step=step), step / 35)
    assert a.sure and len(a.areas) == 1 and a.area.wide
    assert max(abs(end[0] - off[0]), abs(end[1] - off[1])) <= 6


def test_what_lights_up_far_from_him_does_not_speak_against_it():
    """At the edge of the blocks less lights up, and once that was taken for all, he was lost where he turned away from it."""
    a, place = A.Atlas(), field()
    off = walk(a, place, along(*ROUND[1:3], step=5))
    a.area.wide = a.area.grows = True
    a.area.lit, a.area.sizes = 38, []
    end = walk(a, place, along(*ROUND[2:6], step=7), 0.2)
    assert a.sure and len(a.areas) == 1
    assert max(abs(end[0] - off[0]), abs(end[1] - off[1])) <= 6


def test_another_such_place_is_not_taken_for_this_one():
    a = A.Atlas()
    walk(a, field(), along(*ROUND[1:4], step=7))
    first = a.area
    walk(a, field(90), [(430, 330)] * (A.STRANGE + 3))
    assert a.area is not first
