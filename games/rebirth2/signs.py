"""What asks for a quick answer on the screen of 《重生2》: seen in a single picture of 1920 x 1080 (any order of the colours)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

W, H = 1920, 1080
FULL = 892  # px of the line when it has just come up
LINE = range(1004, 1022)  # rows in which the line of the time that is left lies
WHITE, THIN = 215, 5  # brightness; px above and below it, where it is no longer white


def time_left(f: np.ndarray) -> int:
    """How long the white line under a choice is, in px: it shrinks from both ends to the middle while the time runs out. 0: there is none."""
    band = f[LINE.start - THIN : LINE.stop + THIN, :, :3].min(2)
    white = band >= WHITE
    for y in range(THIN, len(band) - THIN):
        row = white[y]
        if not row[W // 2 - 8 : W // 2 + 8].all():
            continue
        dark = np.nonzero(~row)[0]
        left, right = dark[dark < W // 2].max(initial=-1), dark[dark > W // 2].min(initial=W)
        a, b = W // 2 - left - 1, right - W // 2
        if a < 12 or abs(a - b) > 6:
            continue
        inside = np.s_[left + 1 : right]
        if white[y - THIN, inside].mean() < 0.3 and white[y + THIN, inside].mean() < 0.3:  # a line, not something bright behind it
            return int(a + b)
    return 0


# A dot to be clicked in 0.8 s, as in a fight: a white disc with a black ring around it, and around that a white arc that is the
# time left. Radii in px. The search looks at every fourth pixel only: white inside, black outside, in eight directions.
DISC, RING, ARC = 37, 45, 52
CELL = 4
INSIDE = (0, 9), (0, -9), (9, 0), (-9, 0), (6, 6), (6, -6), (-6, 6), (-6, -6)
OUTSIDE = (0, 11), (0, -11), (11, 0), (-11, 0), (8, 8), (8, -8), (-8, 8), (-8, -8)
AROUND = np.stack([np.cos(np.arange(64) * np.pi / 32), np.sin(np.arange(64) * np.pi / 32)], 1)


def dot(f: np.ndarray) -> tuple[int, int, float] | None:
    """Where the dot is that has to be clicked, and how much of its time is left (1 to 0)."""
    small = f[CELL // 2 :: CELL, CELL // 2 :: CELL, :3]
    bright, dark = small[..., 1] >= 215, small[..., 1] < 100
    n = 12
    found = np.ones((bright.shape[0] - 2 * n, bright.shape[1] - 2 * n), bool)
    for mask, where in ((bright, INSIDE), (dark, OUTSIDE)):
        for dy, dx in where:
            found &= mask[n + dy : mask.shape[0] - n + dy, n + dx : mask.shape[1] - n + dx]
        if not found.any():
            return None
    for y, x in np.argwhere(found)[:20]:
        if hit := _dot_at(f, (int(x) + n) * CELL + 2, (int(y) + n) * CELL + 2):
            return hit
    return None


def _dot_at(f: np.ndarray, x: int, y: int) -> tuple[int, int, float] | None:
    def row(r: float) -> np.ndarray:
        p = np.rint(AROUND * r + (x, y)).astype(int)
        return f[p[:, 1].clip(0, H - 1), p[:, 0].clip(0, W - 1), :3]

    for _ in range(2):  # to the middle of the disc
        a, b = max(0, y - 43), max(0, x - 43)
        ys, xs = np.nonzero(f[a : y + 44, b : x + 44, :3].min(2) >= 215)
        near = np.hypot(ys + a - y, xs + b - x) <= 43
        if near.sum() < 2000:
            return None
        x, y = round(float(xs[near].mean()) + b), round(float(ys[near].mean()) + a)
    if (row(DISC).min(1) >= 215).mean() < 0.95 or (row(RING).max(1) < 110).mean() < 0.92:
        return None
    left = float((row(ARC).min(1) >= 200).mean())
    return (x, y, left) if left >= 0.03 else None


# An arrow in a dark diamond: its key (W, A, S, D, not the arrow keys) has to be pressed within a second. All white, 76 px long and 43 wide. Again every fourth
# pixel only: white along the shaft and in the head, dark beside them (drawn for the arrow that points down; y, x).
SHAFT = (-8, 0), (-5, 0), (-2, 0), (2, 0), (5, 0), (7, 0), (2, 3), (2, -3)
BESIDE = (-11, 0), (11, 0), (-7, 4), (-7, -4), (-4, 4), (-4, -4), (2, 8), (2, -8), (7, 5), (7, -5)
ALIKE = 0.65  # how much of its two halves has to cover each other: 0.87 at least, and 0.37 for the 呢 of a subtitle
TURNED = {"s": lambda y, x: (y, x), "w": lambda y, x: (-y, x), "d": lambda y, x: (x, y), "a": lambda y, x: (x, -y)}


def arrow(f: np.ndarray) -> tuple[int, int, str] | None:
    """Where an arrow is that wants its key, and which key."""
    small, n = f[CELL // 2 :: CELL, CELL // 2 :: CELL, 1], 12
    bright, dark = small >= 235, small < 150
    middle = bright[n:-n, n:-n]
    if not middle.any():
        return None
    for key, turn in TURNED.items():
        found = middle.copy()
        for mask, where in ((bright, SHAFT), (dark, BESIDE)):
            for dy, dx in (turn(*w) for w in where):
                found &= mask[n + dy : mask.shape[0] - n + dy, n + dx : mask.shape[1] - n + dx]
            if not found.any():
                break
        for y, x in np.argwhere(found)[:5]:
            top, left = max(0, (int(y) + n) * CELL - 44), max(0, (int(x) + n) * CELL - 44)
            white = f[top : top + 92, left : left + 92, :3].min(2) >= 235
            ys, xs = np.nonzero(white)
            size = (np.ptp(ys) + 1, np.ptp(xs) + 1)
            if 1100 <= len(ys) <= 1500 and abs(max(size) - 76) <= 5 and abs(min(size) - 43) <= 5 and (size[0] > size[1]) == (key in "ws"):
                shape = white[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                other = shape[:, ::-1] if key in "ws" else shape[::-1]
                if (shape & other).sum() < ALIKE * (shape | other).sum():
                    continue  # a character of a subtitle
                return int(left + (xs.min() + xs.max()) // 2), int(top + (ys.min() + ys.max()) // 2), key
    return None


# A disc to be clicked many times in 2.6 s, as when somebody holds you and you have to break free: blue-green, with an arc of the same
# colour around it that is the time left, and above it how many clicks there were and have to be ("0/12"). Radii in px.
MANY = "many"  # in place of a key
FILLED, GAP, REST = 24, 33, 39


def many(f: np.ndarray) -> tuple[int, int, float] | None:
    """Where the disc is that has to be clicked many times, and how much of its time is left (1 to 0)."""

    def coloured(p: np.ndarray) -> np.ndarray:
        a, b = np.minimum(p[..., 0], p[..., 2]), np.maximum(p[..., 0], p[..., 2])  # red and blue, whichever comes first
        return (p[..., 1] >= 225) & (b >= 195) & (a <= 90)

    small, n = coloured(f[CELL // 2 :: CELL, CELL // 2 :: CELL, :3]), 6
    found = small[n:-n, n:-n].copy()
    for dy, dx in (0, 5), (0, -5), (5, 0), (-5, 0), (3, 3), (3, -3), (-3, 3), (-3, -3):
        if not found.any():
            return None
        found &= small[n + dy : small.shape[0] - n + dy, n + dx : small.shape[1] - n + dx]
    if not found.any():
        return None
    ys, xs = np.nonzero(found)
    x, y = (round((float(v.mean()) + n) * CELL + 1.5) for v in (xs, ys))
    top, left = max(0, y - GAP), max(0, x - GAP)  # to the middle of the disc
    ys, xs = np.nonzero(coloured(f[top : y + GAP, left : x + GAP]))
    near = np.hypot(ys + top - y, xs + left - x) < GAP
    if not near.any():
        return None
    x, y = round(float(xs[near].mean()) + left), round(float(ys[near].mean()) + top)

    def row(r: float) -> float:
        p = np.rint(AROUND * r + (x, y)).astype(int)
        return float(coloured(f[p[:, 1].clip(0, f.shape[0] - 1), p[:, 0].clip(0, f.shape[1] - 1), :3]).mean())

    return (x, y, row(REST)) if row(FILLED) >= 0.95 and row(GAP) <= 0.1 else None


# A bar along which a white marker slides to the right, at 500 to 1500 px/s: the mouse has to be clicked while it is on the blue-green
# part. The line through the middle of the bar covers what is behind it: white, blue-green (100, 253, 244) on that part.
SLIDE = "slide"  # in place of a key
STEP = 8  # px between the columns that are looked at


class Bar(NamedTuple):
    left: int  # the part on which the click counts, px
    right: int
    y: int
    marker: float  # where the marker is now, px


def bar(f: np.ndarray) -> Bar | None:
    """The bar with its marker. None: there is none, or it is over (red, or without the marker)."""
    top, side = 540, 240
    p = f[top:1060, side:1680:STEP, :3]
    a, b = np.minimum(p[..., 0], p[..., 2]), np.maximum(p[..., 0], p[..., 2])
    part = (p[..., 1] >= 238) & (b >= 225) & (a >= 60) & (a <= 150)
    rows = np.nonzero(part.sum(1) >= 5)[0]
    for i in rows[np.argsort(-(a[rows] >= 235).sum(1))][:3]:
        if (a[i] >= 235).sum() < 40:
            return None
        y = int(i) + top
        line = f[y, :, :3].astype(np.int16)
        on = np.nonzero((line[:, 1] >= 225) & (np.maximum(line[:, 0], line[:, 2]) >= 210) & (np.minimum(line[:, 0], line[:, 2]) <= 160))[0]
        on = on[(on > side) & (on < 1680)]
        if len(on) < 40 or np.ptp(on) > 1.5 * len(on) + 20:  # the marker may cover some of it
            continue
        above, below = f[y - 17 : y - 9, :, :3], f[y + 9 : y + 17, :, :3]
        tall = np.nonzero((above.min((0, 2)) >= 220) & (below.min((0, 2)) >= 215))[0]
        tall = tall[(tall > side) & (tall < 1680)]
        if 8 <= len(tall) <= 18 and np.ptp(tall) <= 18:
            return Bar(int(on.min()), int(on.max()), y, float(tall.mean()))
    return None


def prompt(f: np.ndarray) -> tuple[int, int, str] | None:
    """What has to be answered at once: where, and which key; no key: it has to be clicked, MANY: again and again."""
    if d := dot(f):
        return d[0], d[1], ""
    if d := many(f):
        return d[0], d[1], MANY
    return arrow(f)


# The little game at work: a frog whose tongue swings from side to side, and shoots out the way it points when the mouse is clicked.
FROG = (960, 969)  # what its head turns around
MOUTH = np.s_[700:1005, 660:1260]
SWINGS = 86  # degrees to each side


def tongue(f: np.ndarray, rgb: bool = True) -> tuple[float, float] | None:
    """Which way the tongue points (degrees, 0 is up, right is +), and how far away its end is from the middle of the head."""
    x = f[MOUTH]
    r, b = (0, 2) if rgb else (2, 0)
    red = (x[..., r] >= 236) & (x[..., 1] <= 24) & (x[..., b] <= 24)
    n = 3  # the rubbish has a thin line around it, as red as the tongue: only what is red on all sides counts
    ys, xs = np.nonzero(red[n:-n, n:-n] & red[: -2 * n, n:-n] & red[2 * n :, n:-n] & red[n:-n, : -2 * n] & red[n:-n, 2 * n :])
    if len(xs) < 60:
        return None
    ys, xs = ys + n, xs + n
    dx, dy = xs + MOUTH[1].start - FROG[0], FROG[1] - ys - MOUTH[0].start
    return float(np.degrees(np.arctan2(dx.mean(), dy.mean()))), float(np.hypot(dx, dy).max())


def towards(x: float, y: float) -> float:
    """The angle at which something lies (px of the picture)."""
    return float(np.degrees(np.arctan2(x - FROG[0], FROG[1] - y)))


WORDS = np.s_[932:1002, 320:1600]  # where the subtitles are: white with a black edge, in the middle
APART = 30  # px without a stroke, at most, between two characters


def _edged(white: np.ndarray, dark: np.ndarray, axis: int) -> np.ndarray:
    """White with something dark within a few px on both sides: a stroke, not the edge of a bright window."""
    one, other = np.zeros_like(white), np.zeros_like(white)
    w, d, a, b = (np.moveaxis(m, axis, 0) for m in (white, dark, one, other))
    for by in (2, 3, 4, 5, 7, 9):
        a[by:] |= d[:-by]
        b[:-by] |= d[by:]
    a &= w
    return one & other


def subtitle(f: np.ndarray) -> np.ndarray | None:
    """The shape of the subtitle, small, to be compared with another one's. None: there is none."""
    band = f[WORDS][..., :3]
    white, dark = band.min(2) >= 225, band.max(2) < 120
    text = _edged(white, dark, 1) | _edged(white, dark, 0)
    columns = np.nonzero(text.sum(0) >= 2)[0]
    if text.sum() < 150 or len(columns) < 20:
        return None
    middle = text.shape[1] // 2
    left, right = np.quantile(columns, [0.01, 0.99])
    if abs(left + right - 2 * middle) > 60:  # something else beside the words: only what hangs together in the middle
        parts = np.split(columns, np.nonzero(np.diff(columns) > APART)[0] + 1)
        part = min(parts, key=lambda c: max(0, c[0] - middle, middle - c[-1]))
        if abs(int(part[0]) + int(part[-1]) - 2 * middle) > 60 or len(part) < 20:
            return None
        text[:, : part[0]] = text[:, part[-1] + 1 :] = False
        if text.sum() < 150:
            return None
    return text.reshape(10, 7, 128, 10).sum((1, 3)).astype(np.int16)


def same_words(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.abs(a - b).sum() < 0.35 * max(a.sum(), b.sum()))


BLOCK = 6  # of every second px
TOLD = 300  # px from the left: what a choice has changed is told there
TOP = 90  # px: no option stands higher
UPRIGHT = 0.1  # how much of the strokes has something dark to the left and right: 0.23 at least in writing, 0.02 in lamp tubes


def options(f: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Where white writing in thin strokes stands on the picture, subtitles apart: left, top, right, bottom (px)."""
    small, n = f[::2, ::2], 4  # half as large, for speed
    m = np.minimum(np.minimum(small[..., 0], small[..., 1]), small[..., 2])
    white, dark = m[n:-n, n:-n] >= 232, m < 212
    across = dark[n:-n, : -2 * n] & dark[n:-n, 2 * n :]
    along = dark[: -2 * n, n:-n] & dark[2 * n :, n:-n]
    strokes = np.zeros_like(dark)
    strokes[n:-n, n:-n] = white & (across | along)
    strokes[WORDS[0].start // 2 - 4 : WORDS[0].stop // 2 + 4, WORDS[1].start // 2 - 10 : WORDS[1].stop // 2 + 10] = False
    h, w = (d // BLOCK for d in strokes.shape)
    full = strokes[: h * BLOCK, : w * BLOCK].reshape(h, BLOCK, w, BLOCK).sum((1, 3)) >= 3
    todo, out = {(int(y), int(x)) for y, x in np.argwhere(full)}, []
    while todo:
        front = [todo.pop()]
        group = list(front)
        while front:
            y, x = front.pop()
            near = {(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-2, -1, 0, 1, 2)} & todo
            todo -= near
            front += near
            group += near
        a = np.array(group) * BLOCK
        (top, left), (bottom, right) = a.min(0), a.max(0) + BLOCK
        ys, xs = np.nonzero(strokes[top:bottom, left:right])
        wide, high = np.ptp(xs) + 1, np.ptp(ys) + 1
        b = tuple(int(2 * v) for v in (left + xs.min(), top + ys.min(), left + xs.max() + 1, top + ys.max() + 1))
        if wide >= 50 and 25 <= high <= 75 and 0.09 <= len(xs) / (wide * high) <= 0.4 and b[2] > TOLD and b[1] >= TOP:
            if np.count_nonzero((white & across)[top - n : bottom - n, max(0, left - n) : right - n]) >= UPRIGHT * len(xs):
                out.append(b)
    return out


# The moves to choose from in a fight stand still, always in the same place, in thick slanted writing with a shadow. The first is always
# 普通攻击: points on its strokes and in its shadow, the same in every fight (x, y).
STROKES = np.array([
    (155, 238), (172, 205), (176, 168), (212, 252), (213, 201), (253, 268), (258, 181), (278, 231), (297, 263), (310, 211), (333, 297), (354, 254),
    (364, 207), (382, 293), (402, 246), (445, 301), (452, 237), (452, 337), (485, 271), (487, 349), (535, 323), (553, 271), (557, 373), (589, 330),
])  # fmt: skip
SHADOW = np.array([
    (152, 252), (154, 187), (170, 231), (178, 209), (190, 240), (213, 272), (214, 208), (216, 230), (440, 280), (451, 351), (452, 316), (476, 333),
    (478, 293), (494, 311), (495, 363), (514, 347), (516, 321), (526, 369), (548, 346), (554, 386), (564, 309), (575, 336), (582, 369), (603, 344),
])  # fmt: skip


def moves(f: np.ndarray) -> bool:
    """Is it the player's turn in a fight?"""
    white, dark = f[STROKES[:, 1], STROKES[:, 0], :3].min(1) >= 215, f[SHADOW[:, 1], SHADOW[:, 0], :3].max(1) < 190
    return bool(white.sum() >= 22 and dark.sum() >= 21)


class Floating:
    """Options without a countdown: words that stay on the picture and float slowly up and down, whatever the film behind them does.
    Words that stand still are something else: what a choice has changed, or a line of the story."""

    STAYS, FLOATS = 1.0, 3  # s, px
    LOST = 0.6  # s: now and then words run together with something bright beside them and are not found for a look or two

    def __init__(self):
        # Each group of words, the oldest first: since when, where, when last.
        self.seen: list[tuple[float, list[tuple[int, int, int, int]], float]] = []

    def sees(self, t: float, f: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Where they are now; nothing, if there are none."""
        before, now = [g for g in self.seen if t - g[2] <= self.LOST], []
        for b in options(f):
            for g in before:
                if max(abs(b[i] - g[1][-1][i]) for i in range(4)) <= 12:
                    before.remove(g)
                    now.append((g[0], [*g[1], b], t))
                    break
            else:
                now.append((t, [b], t))
        self.seen = sorted(before + now, key=lambda g: g[0])
        return [been[-1] for since, been, _ in now if t - since >= self.STAYS and self._moved(been) >= self.FLOATS]

    @staticmethod
    def _moved(been: list[tuple[int, int, int, int]]) -> int:
        left, top, right, bottom = np.ptp(been, axis=0)
        return max(min(left, right), min(top, bottom))  # one edge alone: something bright behind the words
