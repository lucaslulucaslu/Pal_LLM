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
# In a fight a colour of step v, of 32, becomes v // 2 + v // 8 + v // 16 behind the box, in blue + 4: only every other step is left. Of a red
# ground (255, 40, 16) that makes (156, 16, 41), too little blue and green for the limits in `boxed`, of a blue one (0, 40, 108), too little red;
# and as that one is nearly black at the lower edge, `_edges` does not tell the box there (+5.5). But these steps begin and end with the box:
# all points of the rows inside both edges have them, 0.6 at most of those outside. Of 2984 pictures of 25 runs without such a box 10 had
# more than 0.8 inside; where it was 0.98 and more at one edge, it was 0.93 and more outside of it, too.
_ALL = np.arange(32)
_KEPT = _ALL // 2 + _ALL // 8 + _ALL // 16
STEPS = np.stack([np.isin(_ALL, _KEPT + more) for more in (0, 0, 4)], 1)
WITHIN, WITHOUT = 0.97, 0.77  # share of points with these steps, at least and at most, in the four rows inside and outside of each edge
STEPPED = 0.8  # share of its middle that has them or is words: 0.898 with three lines of words, whose rims are neither; 0.92 and more with fewer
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
# Points in the orange of a "得到…", (255, 129, 0) by day, with 4 of blue once `_by_day` has taken the night off: 71 and more with one. Tiles, flowers
# and carpets are orange too, up to 2700 points, but with 16 of blue and more: 6 points at most were left of them in 1800 pictures of 29 runs.
NOTICE = 40
# Words without a box, see `spoken`: px that a letter is high and wide, from one line to the next, and at most from the name to the end of a line.
# The flower was 347 and 348 px to the right of the name's left edge and 94 to 99 below its upper one, both times there was one, as in the box.
LETTER, LINE, ACROSS = 18, 22, 380
SAID = 40  # points of words in the first three letters of the first line: 55 and more with the first letter alone, 25 at most where nothing was said
PAPER = 0.2  # share of cream around the name, at most: with a name 0.01 at most, on 100 scrolls, whose edge looks like words, 0.39 and more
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
        return _stepped(f) and bool((STEPS[p >> 3, range(3)].all(2) | words).mean() >= STEPPED)
    # In a fight each edge has to be there by itself: -17 and below with a box. The scrolls after a fight that is won end where the
    # upper one would be, -84, but have nothing at the lower one, -0.9.
    return sum(_edges(f, BOX[0].start, BOX[0].stop)) < EDGES or max(_edges(f, *FIGHT)) < EDGES


def _stepped(f: np.ndarray) -> bool:
    """Do the colours that the box of a fight leaves begin at its upper edge and end at its lower one?"""
    top, end = FIGHT
    share = lambda a, b: STEPS[f[a:b, CLEAR] >> 3, range(3)].all(2).mean()  # noqa: E731
    return bool(min(share(top + 1, top + 5), share(end - 5, end - 1)) >= WITHIN and max(share(top - 5, top - 1), share(end + 1, end + 5)) <= WITHOUT)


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


def scroll(f: np.ndarray) -> tuple[slice, slice] | None:
    """Rows and columns of a small scroll that lies over the place, such as "箱中空无一物", if one does. By its paper: a block of cream, 42 to 48
    rows high and as wide as its words, 0.51 to 0.8 of it in that colour; those in fights and menus are 89 rows and more. While it
    unrolls or fades it is not known. By day only."""
    p = (f[:, ::2, 0] >= 246) & (f[:, ::2, 1] >= 226) & (f[:, ::2, 2] >= 170) & (f[:, ::2, 2] <= 235)
    rows = np.nonzero(p.sum(1) >= 20)[0]
    if not len(rows) or not 36 <= rows[-1] + 1 - rows[0] <= 54:
        return None
    columns = np.nonzero(p[rows[0] : rows[-1] + 1].sum(0) >= 8)[0]
    if len(columns) < 20 or p[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1].mean() < 0.4:
        return None
    return slice(max(0, rows[0] - 10), rows[-1] + 11), slice(max(0, 2 * columns[0] - 22), 2 * columns[-1] + 24)  # with its edge and the rods


def written(part: np.ndarray) -> int:
    """How much is written on a small scroll, which `scroll` has cut out: points as dark as words, 0 if it is still empty. The pattern along its paper
    makes 3.7 of them in each column, with words it is 6.5 and more."""
    p = part[12:-12, 26:-26, 2]
    n = int((p < 110).sum())
    return n if p.shape[1] and n > 5 * p.shape[1] else 0


def noticed(f: np.ndarray) -> bool:
    """Is there a notice in orange, on a scroll or without one, such as that something was received? A name in the box is orange too."""
    return int(_orange(_by_day(f)).sum()) > NOTICE


def _orange(f: np.ndarray) -> np.ndarray:
    r, g, b = (f[..., i] for i in range(3))
    return (r > 240) & (g > 120) & (g < 140) & (b < 8)


def spoken(f: np.ndarray) -> tuple[slice, bool, np.ndarray] | None:
    """What somebody says without a box, straight on the place: his name in orange, and below it the words, as when 赵灵儿 recites a poem.
    Returns (rows it takes up, is the flower there, which points of these rows are words); None: there is nothing like that, or only the
    name so far, which looks like a notice."""
    f = _by_day(f)
    orange = _orange(f)
    if orange.sum() <= NOTICE:
        return None
    high = np.convolve(orange.sum(1), np.ones(LETTER, int), "valid")
    top = int(high.argmax())
    top += int(np.argmax(orange[top : top + LETTER].any(1)))
    wide = np.convolve(orange[top : top + LETTER].sum(0), np.ones(LETTER, int), "valid")
    left = int(np.argmax(wide >= 12))  # a point or two of the ground may be orange as well
    left += int(np.argmax(orange[top : top + LETTER, left : left + LETTER].any(0)))
    around = f[top : top + LETTER, left : left + 3 * LETTER]
    if ((around[..., 0] >= 238) & (around[..., 1] >= 220) & (around[..., 2] >= 170) & (around[..., 2] <= 240)).mean() > PAPER:
        return None
    rows = slice(max(0, top - 4), top + 124)
    p = f[rows].astype(np.int16)
    r, g, b = (p[..., i] for i in range(3))
    # (230, 226, 255) or (255, 250, 164), a little darker at the rims; those of a scroll have 7 and more between red and green
    said = (np.minimum(r, g) > 200) & ((b - r >= 12) & (abs(r - g) <= 5) | (r > 230) & (g > 230) & (b > 150) & (b < 175))
    said[:, : max(0, left - 6)] = said[:, left + ACROSS :] = False
    said[: top - rows.start + LETTER] = False
    first = said[top - rows.start + LETTER :][:LINE]  # from below the name to where the first line of words ends
    if first[:3].sum() > 3 or first[:, : left + 3 * LINE].sum() < SAID:
        return None
    light = (r > 230) & (g > 180) & (b > 90) & (b < 220)
    there = light[top - rows.start + 84 :, left + 330 : left + 390]
    if min(there.shape[0] - FLOWER.shape[0], there.shape[1] - FLOWER.shape[1]) < 0:
        return rows, False, said
    return rows, bool((np.lib.stride_tricks.sliding_window_view(there, FLOWER.shape) == FLOWER).mean((2, 3)).max() >= LIKE), said
