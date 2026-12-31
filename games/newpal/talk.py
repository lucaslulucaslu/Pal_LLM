"""The box in which people talk, as a single picture shows it.

It lies over the lower part of the screen, always in the same place, and lets the ground shine through: what is behind it is halved
and a dark blue added. The words come one by one. When a sentence is complete, a small yellow flower bobs up and down at the lower
edge until a key is pressed. Measured on every dialogue of a run of 46 minutes, by day, indoors and in caves. In a fight the box is a
little smaller, see FIGHT.

Indoors at night the game lays a dark blue over all of the picture: box, words and flower too. `_by_day` takes it off again. (Out of
doors the night is painted, and box and words are as bright as ever.)"""

from __future__ import annotations

import numpy as np

BOX = (slice(327, 468), slice(None))  # rows and columns of it
CLEAR = slice(205, 425)  # columns where no portrait stands, neither on the left nor on the right
HALF, BLUE = 0.485, np.array([25.0, 24.0, 33.0])  # at its upper and lower edge it makes HALF * what is behind + BLUE of it
INSIDE = 0.9  # share of its middle that looks like halved ground, or words: 0.97 and more with a box
FIGHT = 334, 464  # rows between which it lies in a fight, a little smaller than BOX; words and flower stand where they always do
EDGES = -8.0  # how much better the box explains both edges than no box does: with a box -22 and below, without one, where the middle looks like it, +7 and above
FLOWER = np.array([[c == "#" for c in row] for row in (
    ".......#.............",
    ".....###########.....",
    "...#.###########.....",
    "#####################",
    "..#################..",
    "..######.###.#.####..",
    "...###############...",
    "....#############....",
    "......#########......",
    "......#########......",
    ".......#######.......",
    "........#####........",
    ".........####........",
    "..........##.........",
)], bool)  # fmt: skip
LIKE = 0.9  # share of its points: by day it was the same to the point every time, wherever it was and whatever lay behind; at night 0.969, as colours run together; what is not the flower 0.76 at most
SPEAKER = 220  # no portrait reaches higher than this row
NOTICE = 110  # points in the orange of a "得到…": 160 and more with one, 70 at most without
# A colour has 32 steps, and at night step v becomes v // 2 + v // 8 + 2, in blue + 3: the same room before and after shows it. So
# black becomes DARKEST and white BRIGHTEST, and each two steps become one; LIGHTER has the middle of the two for every value.
DARKEST, BRIGHTEST = np.array([16, 16, 24], np.uint8), np.array([164, 161, 172], np.uint8)
BEYOND = 0.01  # share of points outside of these: 0.004 at most at night, by day and in painted nights 0.028 and more
_EVEN = np.arange(0, 32, 2)
LIGHTER = np.stack([np.interp(np.arange(256) >> 3, _EVEN // 2 + _EVEN // 8 + black, (_EVEN + 0.5) * 255 / 31) for black in (2, 2, 3)], 1).astype(np.uint8)


def _by_day(f: np.ndarray) -> np.ndarray:
    """The picture without the night that lies over it, if one does."""
    p = f[::4, 2:600:4]  # beside the black columns on the left and the button
    if ((p < DARKEST) | (p > BRIGHTEST)).any(2).mean() > BEYOND:
        return f
    return np.dstack([LIGHTER[f[..., i], i] for i in range(3)])


def boxed(f: np.ndarray) -> bool:
    """Is the box open?"""
    f = _by_day(f)
    p = f[350:440, CLEAR].astype(np.int16)
    r, g, b = (p[..., i] for i in range(3))
    words = (p.min(2) > 150) | ((r > 180) & (b < 120))
    # Things and arts are named in pale yellow, (255, 250, 164), with a brown edge, (115..148, 72..97, 24..41). Three lines of it counted
    # as neither ground nor words left 0.875 of INSIDE; with them it is 1.0, and no other of 3372 pictures of 7 runs changes its answer.
    words |= (np.minimum(r, g) > 185) & (b > 120) & (r - b > 50)
    words |= (r >= 110) & (r <= 190) & (g >= 65) & (b <= 60) & (r - g >= 35) & (r - b >= 80)
    ground = (p[..., 2] >= 48) & (p[..., :2].min(2) >= 16) & (p.max(2) <= 190)
    if (ground | words).mean() < INSIDE:
        return False
    # In a fight each edge has to be there by itself: -17 and below with a box. The scrolls after a fight that is won end where the
    # upper one would be, -84, but have nothing at the lower one, -0.9.
    return sum(_edges(f, BOX[0].start, BOX[0].stop)) < EDGES or max(_edges(f, *FIGHT)) < EDGES


def _edges(f: np.ndarray, top: int, end: int) -> list[float]:
    """How much better a box from row `top` to before row `end` explains its upper and its lower edge than no box does: below 0 it does."""
    out = []
    for beside, within in ((slice(top - 5, top - 1), slice(top + 1, top + 4)), (slice(end + 1, end + 5), slice(end - 5, end - 1))):
        a, b = f[beside, CLEAR].mean(0), f[within, CLEAR].mean(0)
        out.append(float(np.abs(b - HALF * a - BLUE).mean() - np.abs(b - a).mean()))
    return out


def complete(f: np.ndarray) -> bool:
    """Is the sentence complete, so that the flower waits for a key?"""
    p = _by_day(f)[436:466, 200:].astype(np.int16)
    light = (p[..., 0] > 230) & (p[..., 1] > 180) & (p[..., 2] > 90) & (p[..., 2] < 220)
    if light.sum() < LIKE * FLOWER.sum() or not boxed(f):
        return False
    return bool((np.lib.stride_tricks.sliding_window_view(light, FLOWER.shape) == FLOWER).mean((2, 3)).max() >= LIKE)


def words(f: np.ndarray) -> np.ndarray:
    """Which points of the box are white or pale yellow, as only its words are: what lies behind comes through at half its brightness.
    That yellow has 156 and more of blue, the flower 139."""
    p = _by_day(f)[345:438, CLEAR]
    return (p[..., :2].min(2) > 200) & (p[..., 2] > 150)


def noticed(f: np.ndarray) -> bool:
    """Is there a notice in orange, on a scroll or without one, such as that something was received? A name in the box is orange too."""
    f = _by_day(f)
    r, g, b = (f[..., i] for i in range(3))
    return int(((r > 240) & (g > 110) & (g < 160) & (b < 40)).sum()) > NOTICE
