"""The maps the player would sketch on paper, put together from what has slid past on the screen.

Every place in 《新仙剑奇侠传》 is one large painting, and the screen shows a part of it, 640 x 480, point for point as it was
painted. The view follows the hero by whole points until it comes to the edge of the painting; from there on it stands still and
he walks across the screen. So two things have to be found in every picture:

- Where on the painting is the view? No measure of likeness is needed: what was painted comes back exactly. A few points in 256
  are chosen by what is around them (`prints`), always the same ones wherever they are on the screen, and looked up among those of
  all known places. Hundreds of them have to agree on one place for the view.
  Some caves are shown with the very same painting though. Then only the exit he came in by tells which of them it is, and only the
  player can find out that there are two (`apart`).
- Where on the screen is he? While the view slides he is the one thing that does not slide with it. What he looks like then,
  step by step, is learned in the same way, and found again when the view stands still.

Positions (x, y) are points of the painting, counted from the upper left corner of the first view of it. He is where his feet are."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

Pos = tuple[int, int]
W, H = 640, 480
STEP = 8  # px he walks at a time: up, down, sideways and at a slant. The view slides by the same, so he only ever stands on the points of a grid

# --- prints ------------------------------------------------------------------------------------------------------------------
_AT = ((0, 0), (3, 1), (1, 4), (5, 3), (2, 6))  # (x, y) of the points that make one print
_BY = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1)
FEW, MANY = 0xFF, 0x0F  # one point in 256 on the paintings, one in 16 on so small a thing as he is


def packed(f: np.ndarray) -> np.ndarray:
    """A picture with one number for each point instead of three: they are compared by the hundred thousand."""
    v = np.zeros((*f.shape[:2], 4), np.uint8)
    v[..., :3] = f
    return v.view(np.uint32)[..., 0]


def colours(v: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(v).view(np.uint8).reshape(*v.shape, 4)[..., :3]


def prints(v: np.ndarray, every: int = FEW) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(print, x, y) of the points chosen in this picture. Which ones are chosen depends only on what is around them. Those chosen
    with FEW are among those with MANY."""
    h, w = v.shape
    if h < 7 or w < 6:
        none = np.zeros(0, np.int64)
        return none.astype(np.uint32), none, none
    parts = [v[y : h - 6 + y, x : w - 5 + x] for x, y in _AT]
    k, t = np.zeros(parts[0].shape, np.uint32), np.empty(parts[0].shape, np.uint32)
    for p, by in zip(parts, _BY, strict=True):
        np.multiply(p, np.uint32(by), out=t)
        k ^= t
        k *= np.uint32(0x9E3779B1)
        np.right_shift(k, 15, out=t)
        k ^= t
    ys, xs = np.nonzero((k & np.uint32(every)) == 0)
    a, b, c, d = (p[ys, xs] for p in parts[:4])
    good = (a != b) | (a != c) | (a != d)  # else it is black, or one colour: that says nothing
    ys, xs = ys[good], xs[good]
    return k[ys, xs], xs, ys


class Prints:
    """Known prints and where they are: (owner, x, y). Looked up by the thousand."""

    def __init__(self):
        self._new: list[np.ndarray] = []
        self._all = np.zeros((0, 4), np.int64)  # print, owner, x, y; sorted by the print

    def add(self, k: np.ndarray, owner: int, x: np.ndarray, y: np.ndarray) -> None:
        if len(k):
            self._new.append(np.stack([k.astype(np.int64), np.full(len(k), owner), x, y], 1))

    def drop(self, owner: int) -> None:
        self._merge()
        self._all = self._all[self._all[:, 1] != owner]

    def remove(self, rows: list[tuple[int, int, int, int]]) -> None:
        """Forget these, (print, owner, x, y) each, if they are known."""
        self._merge()
        keys, gone = self._all[:, 0], []
        for row in rows:
            a, b = np.searchsorted(keys, row[0], "left"), np.searchsorted(keys, row[0], "right")
            gone += (a + np.nonzero((self._all[a:b] == row).all(1))[0]).tolist()
        if gone:
            self._all = np.delete(self._all, gone, axis=0)

    def of(self, owner: int) -> np.ndarray:
        self._merge()
        return self._all[self._all[:, 1] == owner]

    def _merge(self) -> None:
        """The new ones are put in where they belong. To sort all of them anew took 0.15 s with 75 places known, for each picture
        with a bit of new ground on it: so few were looked at that he seemed to jump, and the way he went out was not known."""
        if not self._new:
            return
        new, self._new = np.unique(np.concatenate(self._new), axis=0), []
        if len(self._all):
            keys = self._all[:, 0]
            a, b = np.searchsorted(keys, new[:, 0], "left"), np.searchsorted(keys, new[:, 0], "right")
            fresh = np.array([not (self._all[i:j] == row).all(1).any() for i, j, row in zip(a, b, new)], bool)
            new = np.insert(self._all, b[fresh], new[fresh], axis=0)
        self._all = new

    def matches(self, k: np.ndarray, x: np.ndarray, y: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
        """For each print of a picture that is known: (owner, how far the picture's corner is from the owner's, sideways and down),
        and which one it is. A print that is in more than `most` places, such as one of a tiled floor, does not count."""
        self._merge()
        keys = self._all[:, 0]
        a, b = np.searchsorted(keys, k, "left"), np.searchsorted(keys, k, "right")
        n = b - a
        good = (n > 0) & (n <= most)
        which, a, n = np.nonzero(good)[0], a[good], n[good]
        i = np.repeat(np.arange(len(a)), n)
        rows = self._all[a[i] + np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)]
        which = which[i]
        return np.stack([rows[:, 1], rows[:, 2] - x[which], rows[:, 3] - y[which]], 1), which

    def votes(self, k: np.ndarray, x: np.ndarray, y: np.ndarray, most: int = 8) -> list[tuple[int, int, Pos]]:
        """(votes, owner, how far the picture's corner is from the owner's), best first."""
        found, count = np.unique(self.matches(k, x, y, most)[0], axis=0, return_counts=True)
        return [(int(count[j]), int(found[j, 0]), (int(found[j, 1]), int(found[j, 2]))) for j in np.argsort(-count)[:4]]


# --- one place ---------------------------------------------------------------------------------------------------------------
SURE = 3  # times a point has to look the same before it takes as many looks to change it


@dataclass
class Area:
    id: int
    name: str = ""
    canvas: np.ndarray = field(default_factory=lambda: np.zeros((H, W), np.uint32))  # see `packed`
    sure: np.ndarray = field(default_factory=lambda: np.zeros((H, W), np.uint8))  # 0: never seen
    origin: Pos = (0, 0)  # where on the canvas position (0, 0) is
    trail: set[Pos] = field(default_factory=set)  # points of the grid where he has been
    dim: set[Pos] = field(default_factory=set)  # … and where he must have been, about, while something hid him: see `reckon`
    blocked: dict[Pos, float] = field(default_factory=dict)  # points that did not let him in → when
    refused: set[tuple[Pos, int]] = field(default_factory=set)  # steps at a slant that he could not take: from where, which way
    marks: dict[str, Pos] = field(default_factory=dict)
    reach: tuple[int, int, int, int] | None = None  # `seen_box`, or a little less: found out once, then it goes along with what is painted
    exits: dict[Pos, tuple[int, Pos]] = field(default_factory=dict)  # point where he left → (area, where he came out)
    heads: dict[Pos, int] = field(default_factory=dict)  # point of an exit → which way he went there, in degrees from up to the right
    back: set[Pos] = field(default_factory=set)  # exits nobody has gone through yet: he came in there, so it should lead back
    missed: dict[Pos, int] = field(default_factory=dict)  # exits by which he was sent somewhere and came to another place → how often in a row
    like: int = 0  # the same number for all places that have the very same painting; 0: there is no other
    also: list[str] = field(default_factory=list)  # names and numbers of other maps that turned out to be of this place, see `Atlas._join`
    small: int = 0  # looks in which he was drawn small here, less those in which he was not

    @property
    def scale(self) -> float:
        """How large people are drawn here."""
        return SMALL if self.small >= SEEMS else 1.0

    @property
    def label(self) -> str:
        return f"{self.name}（#{self.id}）" if self.name else f"#{self.id}"

    def room(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Make the canvas large enough for these positions."""
        h, w = self.sure.shape
        ox, oy = self.origin
        left, up = max(0, -(x0 + ox)), max(0, -(y0 + oy))
        right, down = max(0, x1 + ox - w), max(0, y1 + oy - h)
        if left or up or right or down:
            left, up, right, down = (n and n + 160 for n in (left, up, right, down))
            pad = ((up, down), (left, right))
            self.canvas, self.sure = np.pad(self.canvas, pad), np.pad(self.sure, pad)
            self.origin = ox + left, oy + up

    def _part(self, at: Pos, w: int = W, h: int = H) -> tuple[slice, slice]:
        x, y = at[0] + self.origin[0], at[1] + self.origin[1]
        return slice(y, y + h), slice(x, x + w)

    def differs(self, f: np.ndarray, at: Pos) -> np.ndarray:
        """Which points of this part of a view, whose corner lies at `at`, are not as they are on the map? What was never seen does not count."""
        s = self._part(at, f.shape[1], f.shape[0])
        return (self.canvas[s] != f) & (self.sure[s] > 0)

    def shaded(self, f: np.ndarray, at: Pos) -> np.ndarray:
        """Which points of this part of a view are as on the map with a shadow over them? Where that is black there is no telling."""
        g, m = colours(f) >> 3, colours(self.canvas[self._part(at, f.shape[1], f.shape[0])]) >> 3
        return np.any([(g == np.maximum(m, by) - by).all(2) for by in SHADES], 0) & g.any(2)

    def paint(self, f: np.ndarray, at: Pos, use: np.ndarray) -> np.ndarray:
        """Put a view on the map, where `use` says so. A point that looks different has to do so several times: people walk by,
        what was painted stays. Returns which points are new."""
        self.room(at[0], at[1], at[0] + W, at[1] + H)
        s = self._part(at)
        c, sure = self.canvas[s], self.sure[s]
        same = c == f
        new = use & (sure == 0)
        other = use & ~same & (sure > 0)
        sure[use & same & (sure < SURE)] += 1
        sure[other] -= 1
        turned = new | (other & (sure == 0))
        c[turned] = f[turned]
        sure[turned] = 1
        if self.reach and (rows := np.nonzero(use.any(1))[0]).size:
            columns, (x0, y0, x1, y1) = np.nonzero(use.any(0))[0], self.reach
            self.reach = min(x0, at[0] + int(columns[0])), min(y0, at[1] + int(rows[0])), max(x1, at[0] + int(columns[-1]) + 1), max(y1, at[1] + int(rows[-1]) + 1)
        return new

    def seen_box(self) -> tuple[int, int, int, int]:
        """Positions between which something has been seen."""
        ys, xs = np.nonzero(self.sure.any(1))[0], np.nonzero(self.sure.any(0))[0]
        ox, oy = self.origin
        return int(xs[0]) - ox, int(ys[0]) - oy, int(xs[-1]) + 1 - ox, int(ys[-1]) + 1 - oy

    def goes_on(self, i: int, at: Pos, to: int) -> bool:
        """Is more of the place known beyond a view at `at` on this side: left or right (i = 0), up or down (1)?"""
        self.reach = self.reach or self.seen_box()
        low, high, spare = self.sides(i, self.reach)
        return at[i] + (W, H)[i] < high - spare if to > 0 else at[i] > low + spare

    @staticmethod
    def sides(i: int, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
        """From where to where such a box goes, sideways or up and down, with the columns that are never painted; and by how much that is more than a
        painting can have, see SPARE: at which of its two ends the view has gone too far there is no telling."""
        low, high = box[i] - EDGE[1].stop * (i == 0), box[i + 2]
        more = (high - low) % TILE[i]
        return low, high, more if more <= SPARE else 0

    def shut(self, c: Pos) -> None:
        """This is no exit."""
        self.exits.pop(c, None)
        self.heads.pop(c, None)
        self.missed.pop(c, None)
        self.back.discard(c)

    def tread(self, before: Pos | None, p: Pos) -> bool:
        """He is at p, and was at `before` a moment ago. Returns whether that is new."""
        c, been = cell(p), len(self.trail)
        self.trail.add(c)
        if before is not None:  # he may have taken several steps between two looks
            b = cell(before)
            dx, dy = c[0] - b[0], c[1] - b[1]
            if n := max(abs(dx), abs(dy)):
                if dx == 0 or dy == 0 or abs(dx) == abs(dy):
                    self.trail |= {(b[0] + dx * i // n, b[1] + dy * i // n) for i in range(n)}
        if self.blocked:
            self.blocked = {q: t for q, t in self.blocked.items() if q not in self.trail}
        return len(self.trail) > been

    def reckon(self, points: list[Pos]) -> bool:
        """He was seen at the first of these and at the last, and between them he was hidden, and walked about like that. Returns whether that is new.
        Real: behind the walls of a palace 24 steps of his track were missing. `travel_to` could not tell that gap from a wall with his track on
        both sides, ran into the wall for 8 s, and in another place went 6000 px round and came out on the wrong side of it."""
        new, c = set(), cell(points[0])
        for q in map(cell, points[1:]):
            dx, dy = q[0] - c[0], q[1] - c[1]
            n = max(abs(dx), abs(dy), 1)
            new |= {(c[0] + round(dx * i / n), c[1] + round(dy * i / n)) for i in range(n + 1)}
            c = q
        new -= self.trail | self.dim
        self.dim |= new
        return bool(new)


# --- all of them ---------------------------------------------------------------------------------------------------------------
SLID = 40  # px a picture has to slide before it is taken for a place: magic makes the ground of a fight shake
AGREE = 40  # prints that have to agree on where the view is …
SHARE = 0.12  # … and that share of all in the picture: a box over half of it, or water all around, still leaves more
FEET = (317, 250)  # on the screen, while the view follows him
BODY = (-40, -90, 40, 12)  # around his feet: all of him is in there
ROOM = (-56, -104, 56, 26)  # what is not painted on the map around him: in the caves he is drawn larger, 112 px with his shadow, and that reaches 20 px below his feet
THIN = 0.06  # of that box: less is not he
SLIM = 24  # px to either side of his middle that prints of his can lie: his own reach to 20. Who walks 48 px behind him begins at 33, inside that box
FLOOR_BY, MIDDLE_BY = 8, 8  # px his feet and his middle may be off FEET
TALL, BROAD, ASIDE = (58, 82), (20, 56), 20  # px: how large he is, and how far he may have gone since he was last known, for `_still_there`
# px, the same with who stands close to him: 70 to 114 and 33 to 77 where the view slid with him, in six places. From the side he is 18 wide; drawn
# small 10 to 13, that is 14 and more times SMALL, in 160 of 1600 shapes as high as he, and 11 were less.
HEIGHT, WIDTH = (58, 125), (14, 85)
# In some places all people are drawn smaller. Real: on the roofs at night 45 to 56 px high, 440 to 540 points, elsewhere 64 to 82 px and 1000
# or more. By the sizes above he was not learned there, nor found where the view stands still, though he stood in plain sight.
SMALL = 0.7  # as large as elsewhere: all these sizes and THIN are multiplied by it. 58 becomes 41
SHADES = 8, 10  # steps, of 32, that a shadow takes from each colour of the ground, down to none; in two places, by 8 at two points of three
# px: how far his middle and lower end, without his shadow, are from where he is. The median was 2 to 6 aside and 0 to 5 below in 11 places, large or
# small. With the shadow -4 to 12 and 0 to 14, and learned in each place, that of somebody else at times: a third of 1000 looks were 12 px off and more.
FOOT = 5, 3
# px: lower than FEET, where the view kept him in a court after a story had moved it: it went down with him as he was, until he turned back up. His lower end,
# without his shadow, was 16 to 20 below FEET then, in 42 of 45 looks with one person's height in sight; elsewhere 0 to 8 in 1245 of 1439, 12 to 24 in 15. In 6000 looks of 14 other recordings never BEGUN in a row.
LOWER, LOWER_BY = 16, (12, 24)
# px: how far apart one print of his was often learned twice by mistake, before it was known that others stand 48 px below him and that he may be 16 px off
# FEET. Of 151 800 prints 3300 were known twice 16 px apart sideways, 4000 up and down, and a tenth of it 15 and 17.
TWICE = (16, 0), (-16, 0), (0, 16), (0, -16), (0, 48), (0, -48)
SEEMS, AT_MOST = 3, 8  # looks more in which he was small than large, for a place to be one of these; looks that count at most
CLOSE = 20  # px to either side of his middle: he reaches to 16 there, and who walks beside him mostly begins at 27
KNOWN_BY = 6  # prints of his that have to agree on where he is …
SURELY = 18  # … and if that is not near where he was a moment ago
CLEARLY = 0.85  # of the prints at the better of two places: with more at the other one neither is better. 0.5 to 0.73 where it was he; 1.0 in a fight, twice 11 on the same man
# Share of the different prints at a place that are at a better one as well, for nobody to be there, see `_once`. Real: 0.94 to 1.0 on some stairs where nobody was, 0.46 to
# 0.58 of a companion who was there. In 3600 looks where the view kept him in the middle he had fewer there than elsewhere 500 times: 0.7 at most, and once 0.91 with 23 against 24.
SAME = 0.8
WHOSE = 4  # looks at most that count for whose a print is, his or a companion's: so another one can take the lead
EMPTY = 0.1  # share of the points up and down the middle of BODY that are not as on the map: with less nobody stands there. With him 0.5 mostly, and less than this in 2 of 1531 looks at most; 0 to 0.16 in ten places with nobody
BUTTON = (slice(0, 48), slice(600, None))  # rows and columns where the game's own arrow for the menu lies over the picture
EDGE = (slice(None), slice(0, 2))  # the game leaves the first two columns black
UNSEEN = 10  # looks since he was last seen: after more than that it is not known where he went out, unless the arrow keys sent him that way: 17 and 19 behind a rock and in the dark mouth of a cave
BEGUN = 3  # places in a row that it takes to see which way he goes: with fewer the arrow keys tell. One who stands still has more of them, all the same
COVERED = 0.2  # of the picture that is not as on the map: a box lies over it. He and other people are no more than a few hundredths
ACROSS, ROWS = 0.9, 70  # share of a row that is not as on the map, so many such rows one below the other: 140 with a box in three runs, none in 893 pictures of the lake of blood
JUMP = 60  # px between two looks: farther than that he has not walked …
FAST, LATEST = 330, 0.6  # … unless they were so far apart: px he walks in a second, at a slant (8 px each way in 0.035 s); s that count at most. In recordings 80 to 102 px in 0.34 to 0.48 s
DOOR = 100  # px: an exit that was noted no farther than this from where he went out is the same one. Real: up to 96 px apart
# Two maps are of one place if a picture is on both, and all that both have is alike, square by square.
# Share of squares that are not alike: none in seven pairs of maps that were of one place, also in the lake of blood, which flows; 0.34 to
# 0.77 in four pairs of places of which only parts are painted alike, 38 squares at most: with no more than that on both there is no telling.
SQUARE, ALIKE, OTHERS, ENOUGH = 80, 0.3, 0.05, 45  # px; share of its points that are the same; share of squares that may be below that; squares
STAIRS = 200  # px: farther apart than that they are two ways between the same two places. Five stairs join two levels of a temple, 236 px apart at least; the points where he went out by one lie up to some 130 px apart
PATHS = 8  # unknown places, menus and the like that are kept until one of them becomes known
TILE = 320, 240  # px: a painting is as many times as wide and as high, all 60 known from edge to edge are
# px: the view does not always come to a halt at the same place. Real: down some stairs, in one visit of many, it went 8 px farther than ever, into the
# black; in a cave it was 1 px lower for a while. From then on more seemed to lie beyond the edge, and he, who walked up to 190 px away from the middle
# there, was said to be in it. Of 358 maps 209 have no such rest, in two places 1 and 2 px are left, in two 8 and 16. A map with less known has a rest as
# well: then it only is not taken for granted that he is in the middle, as near to its edge as that.
SPARE = 16
GRID = FEET[0] % STEP, FEET[1] % STEP


def cell(p: Pos) -> Pos:
    """The point of the grid nearest to this position."""
    return round((p[0] - GRID[0]) / STEP), round((p[1] - GRID[1]) / STEP)


def middle(c: Pos) -> Pos:
    return c[0] * STEP + GRID[0], c[1] * STEP + GRID[1]


def _slim(x: np.ndarray) -> np.ndarray:
    """Which prints, from his middle, are close enough to it to be his? A print is 6 px wide."""
    return abs(x + 2) <= SLIM


def shapes(d: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) of each thing in this mask, for what hangs together by squares of 8 px."""
    h, w = d.shape[0] // 8, d.shape[1] // 8
    left = {(int(x), int(y)) for y, x in np.argwhere(d[: h * 8, : w * 8].reshape(h, 8, w, 8).sum((1, 3)) >= 6)}
    out = []
    while left:
        one = [left.pop()]
        for x, y in one:
            near = left & {(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
            left -= near
            one += near
        xs, ys = [x for x, _ in one], [y for _, y in one]
        x0, y0 = min(xs) * 8, min(ys) * 8
        rows, columns = (np.nonzero(d[y0 : max(ys) * 8 + 8, x0 : max(xs) * 8 + 8].any(i))[0] for i in (1, 0))
        out.append((x0 + int(columns[0]), y0 + int(rows[0]), x0 + int(columns[-1]) + 1, y0 + int(rows[-1]) + 1))
    return out


def parted(d: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """`shapes` takes for one what is up to 15 px apart. This is that thing cut where columns of it are empty."""
    x0, y0, x1, y1 = box
    full = np.flatnonzero(np.diff(np.r_[False, d[y0:y1, x0:x1].any(0), False]))  # where each part begins and ends
    out = []
    for a, b in zip(full[::2].tolist(), full[1::2].tolist()):
        rows = np.nonzero(d[y0:y1, x0 + a : x0 + b].any(1))[0]
        out.append((x0 + a, y0 + int(rows[0]), x0 + b, y0 + int(rows[-1]) + 1))
    return out


class Atlas:
    def __init__(self, folder: Path | None = None):
        self.folder = folder
        self.areas: dict[int, Area] = {}
        self.places, self.looks = Prints(), Prints()  # of the paintings; of him
        self.area: Area | None = None
        self.view: Pos = (0, 0)  # where on the painting the corner of the screen is
        self.pos: Pos | None = None  # of the hero
        self.sure = False  # both as the last picture shows them
        self.changed = 0
        self.late = 0.12  # s from a key to the first picture that shows him go; measured whenever he sets out
        self._maybe: dict[tuple[int, int, int], Pos] = {}  # prints that may be his: where he was then
        self._whose: dict[int, int] = {}  # print → more than 0: it is his; less: of somebody who walks after him, see `_tell_apart`
        self._by: set[int] = set()  # the prints he was known by in the last picture, if it was by them
        self._unseen = 0  # looks since he was last seen
        self._last_seen: Pos | None = None
        self._guessed: list[Pos] = []  # where he must have been since, behind a tree
        self._sent = False  # the arrow keys have told some of that, see `_across`
        self._alone = False  # the view has gone on without a key for some of that
        self._steps: list[Pos] = []  # where he has just been in this area
        self._when = 0.0  # s, the time of the last of them
        self._told: tuple[int | None, float] = None, 0.0  # which way the arrow keys last sent him, and when they were last seen to
        self._now = 0.0  # s, the time of the picture looked at last
        self._gap = 0.0  # s from the one before to that
        self._last: tuple[np.ndarray, Pos] | None = None  # the picture before, and where it was
        self._strange: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Pos | None]] = []  # pictures of a place not known yet
        self._paths: list[tuple[Prints, list[Pos]]] = []  # places not known since he left the last one that is: a picture of each, and where he has been on it
        self._entry: tuple[Area, Pos] | None = None  # the place that has just become known, and where he came in there
        self._left: tuple[Area, Pos | None, int | None] | None = None  # where he was,and which way he went, when the place was lost from sight
        self._entered: tuple[Area, Pos | None, int | None] | None = None  # the same for the place before, if he was not seen at all in the one now lost
        self._views: dict[int, Pos] = {}  # area → where the view was when it was last lost from sight
        self.doubt = False  # there are more places with this painting, and nothing tells in which of them he is
        self.otherwise: tuple[Area, Area, Area] | None = None  # he went out of the first and came to the second, but the last time to the third
        self._votes: list[tuple[int, int, Pos]] = []  # on which maps the last picture is, best first
        self._compared: dict[tuple[int, int], Pos] = {}  # two maps → where the view was when they were last compared
        self.joined: tuple[Area, str] | None = None  # the map that has just taken another one in, and how that was called
        self._link: tuple[Area, Pos] | None = None  # the exit he came here by
        self._fought: Prints | None = None  # the ground of the last fight
        self._dirty: set[int] = set()
        self._all = prints(np.zeros((8, 8), np.uint32))  # those of the picture looked at last, with MANY
        self._held = False, False  # sideways, up and down: does the view keep him in the middle, see `_holds`
        self._feet: Pos = FEET  # on the screen: where the view keeps him now, see `_keeps_him_at`
        self._other = 0  # looks in a row in which he stood at the other height
        self._went_along = False, False  # sideways, up and down: has the view slid with him in the middle since it was last put here
        self._aside = self._was_aside = False  # … and if not: does he stand elsewhere, see `_put_aside`; has he since then
        self._clear: list[Pos] = []  # where somebody well known stands then
        if folder and folder.exists():
            self._load()

    # --- looking -------------------------------------------------------------------------------------------------------------
    def look(self, f: np.ndarray, clean: np.ndarray | None = None, now: float = 0.0, way: int | None = None) -> bool:
        """Find out from this picture where he is. `clean`: the points that belong to the place, and not to a box or a button on
        top of it; None: all. `now`: when it was taken, in s. `way`: which way the arrow keys that are down send him, in degrees
        from up to the right. Returns whether the place is known."""
        f, self._gap, self._now = packed(f), now - self._now, now
        told = self._told if way is None else (way, now)  # counts only where the place is still to be seen
        if self._last is not None and np.array_equal(self._last[0], f):
            self._when, self._told = now if self._unseen == 0 else self._when, told  # he still stands there
            return True
        k, x, y = self._all = prints(f, MANY)
        few = (k & FEW) == 0
        k, x, y = k[few], x[few], y[few]
        found = self._where(k, x, y)
        if found is None:
            self.sure = False
            if self.area:
                self._leave()
            found = self._begin(f, k, x, y)
            if found is None:
                return False
        area, at = self._as_one(*found, len(k))
        clean = np.ones((H, W), bool) if clean is None else clean.copy()
        clean[BUTTON] = clean[EDGE] = False
        if self.area and self.area is not area:
            self._leave()  # straight into another one that is known
        came = self.area is not area
        if came:
            if self._entered and self._left and self._left[0] is area:
                self._left = self._entered
            self._entered = None
            if not self._left or self._left[0] is not area:
                self._link = None
        before = self._left[1] if came and self._left and self._left[0] is area else None if came or not self._steps else self._steps[-1]
        self.area, self.view, self.sure = area, at, True
        area.room(at[0], at[1], at[0] + W, at[1] + H)
        self._held = self._holds(0, at), self._holds(1, at)
        body = self._body(f, at, clean) if any(self._slid(at)) else None
        self._feet = self._keeps_him_at(at, body)
        if self._views.get(area.id) != at if came else math.dist(self._last[1], at) > FAST * LATEST:  # farther than he can have walked
            self._went_along, self._was_aside = (False, False), False
        self._aside = self._put_aside(f, at)
        if self._aside:
            self._held, self._was_aside = self._went_along, True
        follows, feet = self._learn_him(f, at, clean, body), (at[0] + self._feet[0], at[1] + self._feet[1])
        seen = self._him(f, at, before) or (feet if follows else None) or self._still_there(f, at, before) or self._followed(f, at, before, clean)
        if seen:
            self._went_along = tuple(self._went_along[i] or self._slid(at)[i] != 0 and abs(seen[i] - feet[i]) <= 3 for i in (0, 1))
        if all(self._held) and told[0] is not None and now - told[1] <= LATEST and self._stands_out(f, at, feet):
            seen = feet  # even if a wall hides all of him but the head. In a story the view may go on alone, but then no key is down
        elif seen:
            seen = tuple(feet[i] if self._held[i] else seen[i] for i in (0, 1))
        self.pos = seen or self._behind(at, before, came)
        slid = self._last is not None and self._last[1] != at
        if slid or area.differs(f, at).mean() <= COVERED:  # a box that lies over the place is not painted; nobody walks under one
            self._put(area, f, at, clean, k, x, y)
        if came:
            if not self.pos:
                before = None  # the view is elsewhere, and so is he: from where he was nothing can be reckoned
            self._steps, self._guessed, self._last_seen, self._unseen, self._sent, self._alone = [before] if before else [], [], before, 0, False, False
        if self._left and (self.pos or self._left[0] is area):
            self._came(area)
        self._unseen = 0 if seen else self._unseen + 1
        keys = told[0] is not None and now - told[1] <= LATEST
        if seen:
            near = before is not None and math.dist(before, seen) <= JUMP
            # It was he, all the way. By the keys it is less exact: 40 px off after 144 behind a bridge, where the rock turned him aside.
            path = [*self._guessed, seen] if near and (self._sent or math.dist(before, seen) <= 2 * STEP) else [seen]
            last = self._last_seen if near and (len(path) > 1 or not self._guessed) else None
            hidden = [self._last_seen, *self._guessed, seen] if near and keys and not self._alone and self._last_seen else []
            self._guessed, self._last_seen, self._sent, self._alone = [], seen, False, False
            for p in path:
                if area.tread(last, p):
                    self._touch(area)
                last = p
            if hidden and area.reckon(hidden):
                self._touch(area)
            walked = near or before is not None and math.dist(before, seen) <= FAST * min(now - self._when, LATEST)
            self._steps, self._when = [*self._steps[-7:], seen] if walked else [seen], now
        elif self.pos and self.pos != before:
            self._guessed.append(self.pos)
            self._alone |= not keys
            self._steps, self._when = [*self._steps[-7:], self.pos], now
        self._last, self._told = (f, at), told
        return True

    def fight(self, f: np.ndarray) -> None:
        """This picture shows a fight, so its ground is no place, not when the buttons are gone for a while either. In one fight two of
        the party were taken for him, one after the other, and as he seemed to walk the ground became a map."""
        self._all = prints(packed(f), MANY)
        few = (self._all[0] & FEW) == 0
        k, x, y = (v[few] for v in self._all)
        self.sure, self._strange = False, []
        if self.area:
            self._leave()
        if (found := self._where(k, x, y)) and self._small(found[0]) and not found[0].name and not found[0].marks:
            self._drop(found[0])  # from before this was known
        self._fought = Prints()
        self._fought.add(k, 0, x, y)

    def fought_here(self) -> bool:
        """Does the last picture show the ground of the last fight? While it goes on 0.5 to 0.9 of the prints are of it, with magic in front of it
        less, but not below SHARE for more than 0.4 s, in 5 runs; once it is over 0.03 at most."""
        few = (self._all[0] & FEW) == 0
        return self._of_the_fight(*(v[few] for v in self._all))

    def _of_the_fight(self, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> bool:
        return self._fought is not None and any(n >= max(AGREE, SHARE * len(k)) for n, _, _ in self._fought.votes(k, x, y)[:1])

    def covered(self) -> bool:
        """Does something large, such as the box somebody talks in, lie over the place, all across the screen? Real: a lake of blood that
        flows differs from the map as much as a box does, up to 0.39 of the picture, but there are always rocks in it that do not."""
        if not (self.sure and self._last):
            return False
        f, at = self._last
        known = (self.area.sure[self.area._part(at)] > 0).sum(1)
        full = (known > W // 2) & (self.area.differs(f, at).sum(1) >= ACROSS * known)
        return bool(np.convolve(full, np.ones(ROWS, int), "valid").max() == ROWS)

    def _leave(self) -> None:
        """Out of sight. Going out he is often behind a wall already: then it is from where he was last seen. Behind an exit a fight
        may begin before he has been made out there: back from it, it still counts that he came in by that exit."""
        self._entered = None if self._steps else self._left
        self._left = self.area, self._last_seen if self._out_of_view() else self._steps[-1] if self._steps else None, self._way_out()
        self._views[self.area.id] = self.view
        self.area, self._last = None, None
        self._feet, self._other = FEET, 0
        self._paths, self._entry, self._held = [], None, (False, False)  # of an unknown place nobody knows where its edges are
        self._forget(self._left[0])

    def _out_of_view(self) -> bool:
        """He is hidden, and goes the way of the one key that is down along a slanted wall, where the view stands at the edge of the painting: it
        only shows how far he gets to the side. Real: up behind a wall and out of the hall; the view went 64 px to the right, and before that
        his companion behind him had been taken for him once, so he seemed to walk down to the right, against the key, and no exit was noted.
        So it is where he was last seen, and the way of the key: from there the same key takes him out again."""
        (told, when), was = self._told, self._last_seen
        if not self._unseen or was is None or not self._steps or told is None or told % 90 or self._now - when > LATEST:
            return False
        i, now = int(told % 180 == 0), self._steps[-1]
        return not self._held[i] and now[i] == was[i] and now[1 - i] != was[1 - i]

    def _way_out(self) -> int | None:
        """Which way he was walking when the place was lost from sight; None: he did not walk out, or there is no telling."""
        if self._out_of_view():
            return self._told[0]
        way, (told, when) = self._heading(), self._told
        if told is not None and self._now - when > LATEST:
            told = None
        # Nobody has looked for a while. Real: with the mouse button held, before that was watched, he went 144 px to the right and out in 1.5 s, and the
        # exit was noted where he had stood before, to the left as he had come there; that way led into another room. In six such walks it was 22 to
        # 226 px off, and never the right way.
        if told is None and self._gap > LATEST:
            return None
        if self._unseen <= UNSEEN:
            return told if way is None and len(self._steps) < BEGUN else way
        # Not seen for long: in a film the view goes on alone. But then no key sends him the way it goes.
        return way if way is not None and told is not None and abs((way - told + 180) % 360 - 180) <= 45 else None

    def _heading(self) -> int | None:
        """Which way he has just been walking."""
        if len(self._steps) < 2 or math.dist(self._steps[0], self._steps[-1]) < STEP:
            return None
        (x, y), (x2, y2) = self._steps[0], self._steps[-1]
        return round(math.degrees(math.atan2(x2 - x, y - y2)) / 45) % 8 * 45

    def _touch(self, area: Area) -> None:
        self.changed += 1
        self._dirty.add(area.id)

    def _where(self, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[Area, Pos] | None:
        if len(k) < AGREE:
            return None
        self._votes = self.places.votes(k, x, y)
        for n, owner, at in self._votes:
            if n >= max(AGREE, SHARE * len(k)):
                return self._which(self.areas[owner]), at
        return None

    def twins(self, a: Area) -> list[Area]:
        """All places with this painting."""
        return [b for b in self.areas.values() if b is a or a.like and b.like == a.like]

    def _which(self, a: Area) -> Area:
        """In which of the places with this painting is he? In the one he was in, or in the one that the exit he took leads to."""
        same = self.twins(a)
        if len(same) == 1:
            return a
        was, p = (self.area, self._steps[-1] if self._steps else None) if self.area else self._left[:2] if self._left else (None, None)
        for b in same:
            if b is was:
                return b
        far: dict[int, float] = {}  # to which of them exits lead from there, and how far these are from where he was
        for c, (to, _) in was.exits.items() if was else ():
            if any(b.id == to for b in same):
                far[to] = min(far.get(to, math.inf), math.dist(middle(c), p) if p else 0.0)
        best = min(far, key=far.get, default=None)
        self.doubt = best is None or far[best] > DOOR or not p and len(far) > 1
        return same[0] if best is None else self.areas[best]

    def apart(self, name: str, other: Area | None = None, doors: list[Area] = ()) -> Area:
        """The player knows that he is not in the place it was taken for, but in this `other` one, or in one not known yet, which looks
        the same. The exit he came in by leads to it, and so do those from and to `doors`. Where one can walk is the same too.
        Real: a cave that led to two others by the same exit, and travel_to took him to the wrong end."""
        a, b = self.area, other
        if b is None:
            b = Area(self._next_id(), name, a.canvas.copy(), a.sure.copy(), a.origin, set(a.trail), set(a.dim), dict(a.blocked), set(a.refused))
            a.like = b.like = a.like or a.id
            b.small = a.small
            self.areas[b.id] = b
            rows = self.places.of(a.id)
            self.places.add(rows[:, 0], b.id, rows[:, 2], rows[:, 3])
        moved = [c for c, (to, _) in a.exits.items() if any(to == d.id for d in doors)]
        for d in doors:
            d.exits = {c: (b.id, q) if to == a.id else (to, q) for c, (to, q) in d.exits.items()}
        if self._link and self._link[1] in self._link[0].exits:
            old, c = self._link
            _, q = old.exits[c]
            old.exits[c] = b.id, q
            if cell(q) in a.back and a.exits[cell(q)][0] == old.id and cell(q) not in moved:
                moved.append(cell(q))
        for c in moved:
            b.exits[c] = a.exits[c]
            b.heads[c] = a.heads.get(c, 0)
            b.back |= {c} & a.back
            a.shut(c)
        if self._link and self._link[1] in self._link[0].exits:
            self._way_back(*self._link)
        self.area, self.doubt = b, False
        self._touch(a)
        self._touch(b)
        return b

    def _as_one(self, a: Area, at: Pos, n: int) -> tuple[Area, Pos]:
        """The picture, with `n` prints, is on map `a` at this place. Is it on another one as well, because he has come into one place from
        two sides? Then the two become one. Returns the map, and where the view is on it. Real: with 200 prints on both maps he was now
        on one, now on the other, 14 times in 80 s, and each time an exit was noted."""
        for votes, i, there in self._votes:
            b = self.areas.get(i)
            by = there[0] - at[0], there[1] - at[1]
            if b is None or b is a or a.like or b.like or votes < max(AGREE, SHARE * n) or by[0] % STEP or by[1] % STEP:
                continue
            if (was := self._compared.get((a.id, i))) and math.dist(was, at) < SQUARE:
                continue
            self._compared[a.id, i] = at
            if self._alike(a, b, by):
                keep = self._join(a, b, by)
                return keep, at if keep is a else there
        return a, at

    def _alike(self, a: Area, b: Area, by: Pos) -> bool:
        """Positions on the map `b` are `by` farther than on `a`: is all that both have the same?"""
        (x0, y0, x1, y1), (x2, y2, x3, y3) = a.seen_box(), b.seen_box()
        x0, y0, x1, y1 = max(x0, x2 - by[0]), max(y0, y2 - by[1]), min(x1, x3 - by[0]), min(y1, y3 - by[1])
        if x1 - x0 < SQUARE or y1 - y0 < SQUARE:
            return False
        p, q = a._part((x0, y0), x1 - x0, y1 - y0), b._part((x0 + by[0], y0 + by[1]), x1 - x0, y1 - y0)
        known = (a.sure[p] > 0) & (b.sure[q] > 0)
        high, wide = (n // SQUARE for n in known.shape)
        count = lambda m: m[: high * SQUARE, : wide * SQUARE].reshape(high, SQUARE, wide, SQUARE).sum((1, 3))  # noqa: E731
        n = count(known)
        there = (n >= 0.9 * SQUARE**2) & (count(known & (a.canvas[p] != 0)) >= SQUARE**2 / 2)  # black is alike everywhere
        alike = count(known & (a.canvas[p] == b.canvas[q]))[there] >= ALIKE * n[there]
        return len(alike) >= ENOUGH and (~alike).mean() <= OTHERS

    def _join(self, a: Area, b: Area, by: Pos) -> Area:
        """Two maps of one place become one. The older one takes the other in, or the one that has a name if only one has. Returns it."""
        keep, gone = (a, b) if (not a.name, a.id) < (not b.name, b.id) else (b, a)
        dx, dy = by if keep is b else (-by[0], -by[1])
        go = lambda p: p and (p[0] + dx, p[1] + dy)  # noqa: E731
        step = lambda c: (c[0] + dx // STEP, c[1] + dy // STEP)  # noqa: E731
        x0, y0, x1, y1 = gone.seen_box()
        keep.room(x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        p, q = keep._part((x0 + dx, y0 + dy), x1 - x0, y1 - y0), gone._part((x0, y0), x1 - x0, y1 - y0)
        new = (keep.sure[p] == 0) & (gone.sure[q] > 0)
        keep.canvas[p][new], keep.sure[p][new] = gone.canvas[q][new], gone.sure[q][new]
        rows = self.places.of(gone.id)
        self.places.drop(gone.id)
        self.places.add(rows[:, 0], keep.id, rows[:, 2] + dx, rows[:, 3] + dy)
        keep.trail |= {step(c) for c in gone.trail}
        keep.dim |= {step(c) for c in gone.dim}
        keep.blocked = {c: t for c, t in ({step(c): t for c, t in gone.blocked.items()} | keep.blocked).items() if c not in keep.trail}
        keep.refused |= {(step(c), h) for c, h in gone.refused}
        keep.marks = {n: go(m) for n, m in gone.marks.items()} | keep.marks
        keep.small = keep.small or gone.small
        keep.also += [*gone.also, str(gone.id), *([gone.name] if gone.name else [])]
        self.areas.pop(gone.id)
        for c in [c for c, (to, _) in keep.exits.items() if to == gone.id]:
            keep.shut(c)  # he never went out there
        for c, (to, m) in gone.exits.items():
            if to != keep.id and step(c) not in keep.exits:
                keep.exits[step(c)], keep.heads[step(c)] = (to, m), gone.heads.get(c, 0)
                keep.back |= {step(c)} if c in gone.back else set()
                keep.missed |= {step(c): gone.missed[c]} if c in gone.missed else {}
        for o in self.areas.values():
            o.exits = {c: (keep.id, go(m)) if to == gone.id else (to, m) for c, (to, m) in o.exits.items()}
        if self.area is gone:  # all that is known of him was told on that map
            self.area, self.pos, self._last_seen = keep, go(self.pos), go(self._last_seen)
            self._steps, self._guessed = [*map(go, self._steps)], [*map(go, self._guessed)]
            self._last = self._last and (self._last[0], go(self._last[1]))
        self._left, self._entered = ((keep, go(o[1]), o[2]) if o and o[0] is gone else o for o in (self._left, self._entered))
        if self._entry and self._entry[0] is gone:
            self._entry = keep, go(self._entry[1])
        self._link = self.otherwise = None
        self.joined = keep, gone.label
        self._dirty.discard(gone.id)
        self._touch(keep)
        return keep

    def _begin(self, f: np.ndarray, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[Area, Pos] | None:
        """A place that is not known becomes one of ours once it has slid by, or, if it is no larger than the screen, once he has
        walked in it: a fight, a menu or a film does neither."""
        if len(k) < AGREE:
            self._strange = []
            return None
        if self._of_the_fight(k, x, y):
            return None  # its magic may shake it
        him = self._him(f, (0, 0), None)
        if him:
            self._walks_unknown(k, x, y, him)
        for g, k2, x2, y2, there in reversed(self._strange):
            one = Prints()
            one.add(k2, 0, x2, y2)
            for n, _, (dx, dy) in one.votes(k, x, y)[:1]:
                slid = n >= max(AGREE, 0.3 * len(k)) and SLID <= max(abs(dx), abs(dy)) <= 400
                walked = not (dx or dy) and n >= max(AGREE, 0.6 * len(k)) and him and there and math.dist(him, there) >= 2 * STEP
                if slid or walked:
                    self._strange = []
                    a = self._found(g, k2, x2, y2)
                    if walked:
                        a.trail = {cell(there), cell(him)}
                    self._came_in(a, k2, x2, y2)
                    return a, (dx, dy)
                if not (dx or dy) and g is self._strange[-1][0] and him == there:
                    return None  # nothing new
        self._strange = [*self._strange[-11:], (f, k, x, y, him)]
        return None

    def _walks_unknown(self, k: np.ndarray, x: np.ndarray, y: np.ndarray, him: Pos) -> None:
        """He is seen here on a picture of a place that is not known yet: keep where he has been on it since he came. A menu or a fight may come in between."""
        for one, way in self._paths:
            for n, _, (dx, dy) in one.votes(k, x, y)[:1]:
                if n >= max(AGREE, 0.3 * len(k)):
                    if (p := (him[0] + dx, him[1] + dy)) != way[-1]:
                        way.append(p)
                    return
        if len(self._paths) < PATHS:
            one = Prints()
            one.add(k, 0, x, y)
            self._paths.append((one, [him]))

    def _came_in(self, a: Area, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
        """This place has just become one of ours, by a picture with these prints at (0, 0). He came in where he was first seen on it. Real: he was 100 px
        and more from there by now, once at another door, after a look at the menu; that was noted as the way back, and `travel_to` did not get out there."""
        for one, way in self._paths:
            for n, _, (dx, dy) in one.votes(k, x, y)[:1]:
                if n >= max(AGREE, 0.3 * len(k)):
                    way, last = [(u - dx, v - dy) for u, v in way], None
                    self._entry = a, way[0]
                    for p in way:
                        a.tread(last if last and math.dist(last, p) <= JUMP else None, p)
                        last = p
                    return

    def _next_id(self) -> int:
        """A number that no map has or had: the player may have noted it."""
        return 1 + max([0, *self.areas, *(int(n) for a in self.areas.values() for n in a.also if n.isdecimal())])

    def _found(self, f: np.ndarray, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> Area:
        a = Area(self._next_id())
        use = np.ones((H, W), bool)
        use[BUTTON] = use[EDGE] = False
        a.paint(f, (0, 0), use)
        self.places.add(k, a.id, x, y)
        self.areas[a.id] = a
        self._touch(a)
        return a

    def _put(self, a: Area, f: np.ndarray, at: Pos, clean: np.ndarray, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
        # Where he is not made out he most likely stands where the view keeps him. Painted there, somebody new to lead the party left
        # his likeness behind him on the map with every step, and what then differed from the map reached 12 px below his feet
        # instead of 3 to 7: so he was never learned.
        use = clean.copy()
        # Nor is anybody who is well known, as long as it is not sure that he is in the middle. Real: he was painted there, and so was not seen to stand there.
        for x0, y0 in (self.pos or (at[0] + self._feet[0], at[1] + self._feet[1]), *self._clear):
            px, py = x0 - at[0], y0 - at[1]
            if px + ROOM[2] > 0 and py + ROOM[3] > 0:
                use[max(0, py + ROOM[1]) : max(0, py + ROOM[3]), max(0, px + ROOM[0]) : max(0, px + ROOM[2])] = False
        new = a.paint(f, at, use)
        if new.any():
            fresh = new[np.minimum(y + 3, H - 1), np.minimum(x + 2, W - 1)]
            if fresh.any():
                self.places.add(k[fresh], a.id, x[fresh] + at[0], y[fresh] + at[1])
            self._touch(a)

    # --- him -------------------------------------------------------------------------------------------------------------------
    def _body(self, f: np.ndarray, at: Pos, clean: np.ndarray) -> tuple[int, int] | None:
        """Where the one who stands at FEET begins and ends, up and down, from there, without his shadow. None: that is not as high as one person."""
        x0, y0, x1, y1 = FEET[0] - CLOSE, FEET[1] + ROOM[1], FEET[0] + CLOSE, FEET[1] + 60
        there, part = (at[0] + x0, at[1] + y0), f[y0:y1, x0:x1]
        full = (self.area.differs(part, there) & clean[y0:y1, x0:x1] & ~self.area.shaded(part, there)).sum(1) >= 3
        rows = np.nonzero(full)[0] + y0 - FEET[1]
        for one in np.split(rows, np.nonzero(np.diff(rows) > 3)[0] + 1):
            if len(one) and one[0] <= -30 <= one[-1]:
                return (int(one[0]), int(one[-1]) + 1) if TALL[0] <= one[-1] + 1 - one[0] <= TALL[1] else None
        return None

    def _keeps_him_at(self, at: Pos, body: tuple[int, int] | None) -> Pos:
        """Where on the screen the view keeps him. Real: a story had moved it, and for 4 s he stood 16 px lower than elsewhere, in all of its slides down, and was
        said to be 16 px too high on the map. Once it goes up he is at FEET again."""
        if not self._held[1] or self._slid(at)[1] < 0:
            self._other = 0
            return FEET
        if body:
            low = LOWER_BY[0] <= body[1] <= LOWER_BY[1]
            self._other = self._other + 1 if low == (self._feet == FEET) else 0
            if self._other >= BEGUN:
                self._other = 0
                return (FEET[0], FEET[1] + LOWER) if low else FEET
        return self._feet

    def _learn_him(self, f: np.ndarray, at: Pos, clean: np.ndarray, body: tuple[int, int] | None = None) -> bool:
        """The view has slid: then he is at FEET, and what has not slid with it there is he. Returns whether somebody is there:
        that is he, even if he has never looked like that, as when the story lets somebody else lead."""
        if self._last is None or self._last[1] == at or self.area is None:
            return False
        g, was = self._last
        dx, dy = at[0] - was[0], at[1] - was[1]
        if max(abs(dx), abs(dy)) > JUMP:
            return False
        x0, y0, x1, y1 = self._feet[0] + BODY[0], self._feet[1] + BODY[1], self._feet[0] + BODY[2], self._feet[1] + BODY[3]
        if not clean[y0:y1, x0:x1].all():
            return False
        # Not as it is on the map; and not what was there before either, only slid on: on the map there may still be a picture of him.
        him = self.area.differs(f[y0:y1, x0:x1], (at[0] + x0, at[1] + y0)) & (f[y0:y1, x0:x1] != g[y0 + dy : y1 + dy, x0 + dx : x1 + dx])
        self._measure(him)
        scale = self.area.scale
        if scale < 1:  # they walk closer together too
            him[:, : -BODY[0] - CLOSE] = him[:, CLOSE - BODY[0] :] = False
        if him.mean() < THIN * scale:
            return False
        rows, columns = np.nonzero(him.sum(1) >= 3)[0], np.nonzero(him)[1]
        if len(rows) == 0:
            return False
        # Somebody else, or the view stands still one way and he is not in the middle. If it does go with him that way, he is, and what
        # lies lower or to the side is his shadow.
        with_x, with_y = dx or self.pos and self.pos[0] - was[0] == self._feet[0], dy or self.pos and self.pos[1] - was[1] == self._feet[1]
        floor, aside = rows[-1] + 1 + BODY[1], abs(columns.mean() + BODY[0])
        if floor < -FLOOR_BY or floor > FLOOR_BY and not with_y or aside > (2 * MIDDLE_BY if with_x else MIDDLE_BY):
            return False
        people = self._people(at)
        if self._beside_the_middle(at, people):
            return any(math.dist(p, (at[0] + self._feet[0], at[1] + self._feet[1])) <= 2 * STEP for _, p, _ in people)  # it is he, but nothing is to be learned at FEET
        k, x, y = self._own(f[y0:y1, x0:x1], him, (x0, y0))
        if body and all(self._held) and 0 <= body[1] + FEET[1] - self._feet[1] <= FLOOR_BY:  # all of him is in sight, and that is where he is
            on = abs(x + BODY[0]) <= CLOSE
            self._unlearn(k[on], x[on] + BODY[0], y[on] + BODY[1])
        if len(k) >= KNOWN_BY:
            mine = ~np.isin(k, self._of_others(at, people))
            self._his(k[mine], x[mine] + BODY[0], y[mine] + BODY[1], (at[0] + self._feet[0], at[1] + self._feet[1]))
        return TALL[0] * scale <= rows[-1] - rows[0] and len(k) >= KNOWN_BY

    def _beside_the_middle(self, at: Pos, people: list[tuple[int, Pos, list[int]]]) -> bool:
        """Is he known to be somewhat off FEET, or was he a moment ago, the way the view does not slide? Real: down some stairs at the left edge he was 16 px
        to the left, and somebody beside him made up for it: 25 prints were learned 16 px off. In a court the view kept him 16 px lower for a while, in all
        of its slides: 400 more. Of 142 000 kept ones 2700 were known twice like that, 16 px apart sideways, 2000 up and down, and a tenth of it 15 and 17."""
        slid, feet = self._slid(at), (at[0] + self._feet[0], at[1] + self._feet[1])
        n, now = next(((len(set(keys)), p) for _, p, keys in people if math.dist(p, feet) <= 2 * STEP), (0, None))
        now = now or self.pos and self._unseen == 0 and (self.pos[0] + slid[0], self.pos[1] + slid[1])
        return bool(now) and any((n >= SURELY or not slid[i] and not self._held[i]) and abs(now[i] - feet[i]) > STEP // 2 for i in (0, 1))

    def _of_others(self, at: Pos, people: list[tuple[int, Pos, list[int]]]) -> list[int]:
        """Prints of those who walk after him, while the view keeps him at FEET. Real: when he goes up the screen a companion is 48 px below him, with the head
        in the box around him. It was learned as his, and then he himself was known in two places, 48 px apart."""
        here = at[0] + self._feet[0], at[1] + self._feet[1]
        his = {k for _, p, keys in people if math.dist(p, here) <= 2 * STEP for k in keys}
        return [k for _, p, keys in people if math.dist(p, here) > 2 * STEP for k in keys if k not in his]

    def _measure(self, him: np.ndarray) -> None:
        """The view has slid, and this is what stands around FEET. Is he drawn small in this place? Only where his feet can be seen."""
        rows = np.nonzero(him[:, -BODY[0] - CLOSE : CLOSE - BODY[0]].sum(1) >= 3)[0]
        if len(rows) and abs(rows[-1] + 1 + BODY[1]) <= FLOOR_BY and (tall := rows[-1] - rows[0]) >= TALL[0] * SMALL:
            self.area.small = max(-AT_MOST, min(AT_MOST, self.area.small + (1 if tall < TALL[0] else -1)))

    def _him(self, f: np.ndarray, at: Pos, before: Pos | None) -> Pos | None:
        found = self._once([one for one in self._people(at) if self._stands_out(f, at, one[1])])
        stays = {p for _, p, keys in found if self._stays(at, p, keys)}
        self._tell_apart(at, found, stays)
        by = {p: set(keys) for _, p, keys in found}
        self._by = set()
        found = [(n, p, max(0, self._belongs(keys)) if p in stays else self._belongs(keys)) for n, p, keys in found if not self._strays(at, p) and (p in stays or not self._somebody_else(keys))]
        if not found:
            return None
        n, best, _ = found[0]
        # He does not jump. Those who walk after him stand 36 px from him and may be known better. Real: he stood at the edge of a stone,
        # and was taken for one of them in every other look, so that the program thought he went to and fro, and tried for 5 s.
        far = FAST * min(max(0.0, self._now - self._when), LATEST)
        worth = lambda one: one[0] / (1 + (max(0.0, math.dist(before, one[1]) - far) / STEP) ** 2)  # noqa: E731
        near = [one for one in found if before is not None and math.dist(before, one[1]) <= JUMP]
        if near:  # Who is known to lead goes before who is not known. Real: she walked 80 px behind him with 10 prints, he had 8, and was not believed for 7 s
            best = max([one for one in near if one[2] > 0] or near, key=worth)[1]
            self._by = by[best]
            return best
        if before is not None and n < SURELY:
            return None
        # In two places at once: a pattern, not he. But no point of the picture is of two people: what is known as his in both places counts for the better one.
        # Real: 48 agreed on where he stood, 32 on 48 px above that, and 29 of these were the same, learned there of a companion.
        if any((m > CLEARLY * n or min(m, len(by[p] - by[best])) > 0.6 * n) and math.dist(best, p) > 2 * STEP for m, p, _ in found[1:]):
            return None
        self._by = by[best]
        return best

    @staticmethod
    def _once(found: list[tuple[int, Pos, list[int]]]) -> list[tuple[int, Pos, list[int]]]:
        """Without the places that are only another one's shadow: nearly all that is known there is known at a clearly better one too, learned wrong once. This
        has to be seen before anybody is left out. Real: she led up some stairs, her companion 48 px lower was left out as one who walks after her, and what
        had been learned of him 48 px too high was taken for her, 40 px off, for 0.3 s."""
        ones = [(len(set(keys)), set(keys)) for _, _, keys in found]
        return [one for one, (n, keys) in zip(found, ones) if not any(n <= CLEARLY * m and len(keys & more) >= SAME * n for m, more in ones)]

    def _stays(self, at: Pos, p: Pos, keys: list[int]) -> bool:
        """He was seen here in the picture before, and most of what is seen of him is as it was then: nobody else has got there. Real: he
        turned round where he stood, 30 of his 38 prints were new, 7 a companion's, and so all of them were taken for that one's."""
        return self._unseen == 0 and self._last is not None and self._last[1] == at and p == self._last_seen and len(self._by.intersection(keys)) >= max(KNOWN_BY, len(set(keys)) / 2)

    def _slid(self, at: Pos) -> Pos:
        """How far the view has gone since the picture before, if it is as far as he can walk."""
        slid = (0, 0) if self._last is None else (at[0] - self._last[1][0], at[1] - self._last[1][1])
        return slid if max(map(abs, slid)) <= JUMP else (0, 0)

    def _holds(self, i: int, at: Pos) -> bool:
        """The view goes with him until it comes to the edge of the painting. So where more of the place is known on both sides of it, he
        is in the middle, wherever his companions are. Real: in twelve recordings he was, in 11 700 looks of 12 100, and in the others
        somebody else had been taken for him. High walls hid them up to the shoulders, his place jumped by 56 px to that of a companion
        and back, the green points went through the wall, and he tried for 38 s to follow them."""
        return self.area.goes_on(i, at, -1) and self.area.goes_on(i, at, 1)

    def _put_aside(self, f: np.ndarray, at: Pos) -> bool:
        """A story has put the view here, and he does not stand in the middle of it: nobody does, and he is well known elsewhere. Real: he stood
        80 px to the right of it and 32 px lower, and was said to be in the middle, until he had walked there. Not the way the view has gone with
        him since: under a roof nobody is to be seen in the middle either, and who walked behind him was 48 px off, as well known as he."""
        self._clear, (x, y) = [], self._feet
        if not all(self._held) or all(self._went_along):
            return False
        known = [(p, keys) for _, p, keys in self._people(at) if len(set(keys)) >= SURELY and self._stands_out(f, at, p)]
        self._clear = [p for p, _ in known]
        away = lambda p: [abs(p[i] - at[i] - self._feet[i]) > STEP + 3 for i in (0, 1)]  # noqa: E731
        if not any(any(away(p)) and not any(a and b for a, b in zip(away(p), self._went_along)) and not self._somebody_else(keys) for p, keys in known):
            return False
        return self.area.differs(f[y + BODY[1] : y + BODY[3], x - STEP : x + STEP], (at[0] + x - STEP, at[1] + y + BODY[1])).mean() < EMPTY

    def _in_the_middle(self, at: Pos, p: Pos) -> bool:
        """The view slides, or is held, and this one is where it keeps him."""
        slid = self._slid(at)
        return (any(slid) or all(self._held)) and all(not (slid[i] or self._held[i]) or abs(p[i] - at[i] - self._feet[i]) <= 3 for i in (0, 1))

    def _people(self, at: Pos) -> list[tuple[int, Pos, list[int]]]:
        """Where prints of his agree that he is: (how many, where, which ones), best first. Whoever has led the party once is known as
        he, and all of them walk together. They stand on the grid; some prints have been learned a point beside it."""
        off, which = self.looks.matches(*self._all, 40)
        if not len(off):
            return []
        p = np.array(at) - off[:, 1:]
        q = p - at
        there = (q[:, 0] >= -20) & (q[:, 0] < W + 20) & (q[:, 1] >= 0) & (q[:, 1] < H + 40)
        p, which = p[there], which[there]
        places, back, count = np.unique(p, axis=0, return_inverse=True, return_counts=True)
        on = np.rint((places - GRID) / STEP).astype(np.int64) * STEP + GRID
        stands = np.where((np.hypot(*(on - places).T) <= 3)[:, None], on, places)
        out: list[tuple[int, Pos, list[int]]] = []
        # His hair is alike a step aside: of two so near to one another only the better one counts, and that is the one in the middle,
        # if the view slides, unless it is much the worse.
        ones = [(int(count[j]), (int(stands[j, 0]), int(stands[j, 1]))) for j in np.nonzero(count >= KNOWN_BY)[0]]
        for n, r in sorted(ones, key=lambda one: -one[0] * (1 + 2 * (not self._aside and self._in_the_middle(at, one[1])))):
            if all(math.dist(r, one[1]) > 2 * STEP for one in out):
                keys = self._all[0][np.unique(which[(stands[back.ravel()] == r).all(1)])].tolist()
                if len(set(keys)) >= KNOWN_BY:  # Real: one print of his, 8 times in the edge of a carpet; he was said to have come in there, 330 px from the door
                    out.append((n, r, keys))
        return sorted(out, key=lambda one: -one[0])

    def _tell_apart(self, at: Pos, found: list[tuple[int, Pos, list[int]]], stays: set[Pos] = frozenset()) -> None:
        """While the view slides it keeps the one who leads in the middle, and who is elsewhere walks after him. So it is known whose
        their prints are, also when it stands still. `stays`: where he himself still stands, see `_stays`."""
        whose = self._whose
        # Real: in a story she stood in the middle, he 86 px from there, and for 30 looks all that is known of him was taken for a companion's.
        far = any(math.dist(p, (at[0] + self._feet[0], at[1] + self._feet[1])) > JUMP for p in self._clear)
        if any(self._slid(at)) or all(self._held) and not far:
            lead =[one for one in found if self._in_the_middle(at, one[1])]
            if len(lead) == 1:
                for one in found:
                    if one is lead[0] or self._strays(at, one[1]):
                        by = 1 if one is lead[0] else -1
                        whose.update({k: max(-WHOSE, min(WHOSE, whose.get(k, 0) + by)) for k in one[2]})
            return
        for _, p, keys in found:  # as they stand they look different: what is new on somebody known is his as well
            if (by := self._belongs(keys)) and not (by < 0 and p in stays):
                whose.update({k: by for k in keys if k not in whose})

    def _belongs(self, keys: list[int]) -> int:
        """1: to him who leads; -1: to somebody else; 0: not known."""
        his, others = (sum(self._whose.get(k, 0) * by > 0 for k in keys) for by in (1, -1))
        return 1 if his >= KNOWN_BY and his > 3 * others else -1 if others >= KNOWN_BY and others > 3 * his else 0

    def _somebody_else(self, keys: list[int]) -> bool:
        return self._belongs(keys) < 0

    def _strays(self, at: Pos, p: Pos) -> bool:
        """The view slides, and this one is not where it keeps him: somebody who walks after him, though he may have led the party once
        and be known from then. He himself is at FEET, or ahead of it where the view comes to the edge: not while more of the place is
        known that way. Real: 48 px behind; 32 px ahead, when they had just turned round."""
        if any(self._held[i] and abs(p[i] - at[i] - self._feet[i]) > STEP + 3 for i in (0, 1)):
            return True
        if self._last is None:
            return False
        slid = [at[i] - self._last[1][i] for i in (0, 1)]
        if max(map(abs, slid)) > JUMP:
            return False
        for i in (0, 1):
            ahead = (p[i] - at[i] - self._feet[i]) * (1 if slid[i] > 0 else -1)
            if slid[i] and (ahead < -2 * STEP or ahead > 2 * STEP and self.area.goes_on(i, at, slid[i])):
                return True
        return False

    def _stands_out(self, f: np.ndarray, at: Pos, p: Pos) -> bool:
        """Is something there that does not belong to the painting? A chest that was once learned as his does."""
        if self.area is None:
            return True
        x0, y0 = max(0, p[0] - at[0] + BODY[0]), max(0, p[1] - at[1] + BODY[1])
        x1, y1 = min(W, p[0] - at[0] + BODY[2]), min(H, p[1] - at[1] + BODY[3])
        if x1 - x0 < STEP or y1 - y0 < STEP:
            return True
        there = at[0] + x0, at[1] + y0
        known = (self.area.sure[self.area._part(there, x1 - x0, y1 - y0)] > 0).mean()
        return known < 0.5 or self.area.differs(f[y0:y1, x0:x1], there).mean() >= THIN / 2

    def _still_there(self, f: np.ndarray, at: Pos, before: Pos | None) -> Pos | None:
        """He stands as we have not seen him stand yet: where he was a moment ago something of his size is in front of the painting."""
        if before is None:
            return None
        x0, y0 = before[0] - at[0] + BODY[0] - ASIDE, before[1] - at[1] + BODY[1] - ASIDE
        x1, y1 = before[0] - at[0] + BODY[2] + ASIDE, before[1] - at[1] + BODY[3] + ASIDE
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            return None
        part = f[y0:y1, x0:x1]
        him = self.area.differs(part, (at[0] + x0, at[1] + y0))
        rows, columns = np.nonzero(him.sum(1) >= 3)[0], np.nonzero(him.sum(0) >= 3)[0]
        if len(rows) == 0 or len(columns) == 0:
            return None
        tall, broad = (rows[-1] - rows[0]) / self.area.scale, (columns[-1] - columns[0]) / self.area.scale
        if not (TALL[0] <= tall <= TALL[1] and BROAD[0] <= broad <= BROAD[1]):
            return None
        p = middle(cell((at[0] + x0 + int(np.nonzero(him)[1].mean()), at[1] + y0 + int(rows[-1]) - 1)))
        if self._strays(at, p):
            return None
        if p == before == (at[0] + self._feet[0], at[1] + self._feet[1]):  # where the view keeps him: nobody else can stand there
            k, x, y = self._own(part, him, (x0, y0))
            self._his(k, x + x0 + at[0] - p[0], y + y0 + at[1] - p[1], p)
        return p

    def _near(self, f: np.ndarray, at: Pos, p: Pos, clean: np.ndarray, reach: float = JUMP, heaps: bool = False) -> list[tuple[int, int, int, int]]:
        """What is as large as he, near this place, and not on the map: (x0, y0, x1, y1), as positions. `heaps`: what is too large for
        one and not for two instead."""
        far = round(reach)
        x0, y0 = max(0, p[0] - at[0] - far - WIDTH[1]), max(0, p[1] - at[1] - far - HEIGHT[1])
        x1, y1 = min(W, p[0] - at[0] + far + WIDTH[1]), min(H, p[1] - at[1] + far + 30)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return []
        there = at[0] + x0, at[1] + y0
        part, scale = f[y0:y1, x0:x1], self.area.scale
        d = self.area.differs(part, there) & clean[y0:y1, x0:x1] & ~self.area.shaded(part, there)
        found = shapes(d)
        least, most = WIDTH if scale == 1 else (WIDTH[0], BROAD[1])  # drawn small he is 31 px wide at most, and two side by side are 41 or more
        if scale < 1:  # Real: two stood 3 to 11 px apart, and it was chance whether they were one thing or two
            found = [part for box in found for part in (parted(d, box) if box[2] - box[0] > most * scale else [box])]
        if heaps:
            fits = lambda w, h: (h > TALL[1] or w > BROAD[1]) and HEIGHT[0] <= h <= 2 * TALL[1] and w <= 2 * BROAD[1]  # noqa: E731
        else:
            fits = lambda w, h: HEIGHT[0] <= h <= HEIGHT[1] and least <= w <= most  # noqa: E731
        return [(a + there[0], b + there[1], c + there[0], d + there[1]) for a, b, c, d in found if fits((c - a) / scale, (d - b) / scale)]

    def _followed(self, f: np.ndarray, at: Pos, before: Pos | None, clean: np.ndarray) -> Pos | None:
        """He walks across the screen as we have not seen him walk yet: the only thing of his size near where he was a moment ago. Real:
        he was said to be 100 px from where he stood, and no way led on from there. Of two such things he is the one that is where the view
        keeps him, if it does so sideways or up and down. Real: at the upper edge of the roofs his companion stood 32 px beside him, and he
        was not known for 8 s. He is not one who stood elsewhere already, nor one who is where the arrow keys do not send him. Real: she
        turned to the left and was 12 px wide, her companion came to a halt 32 px to the right of her, and was taken for her.
        The mouse sends him as far as the keys do, and then the view slides. Real: 64 px in 0.3 s, too far without a key: his place stayed 130 px off."""
        if before is None or self._last is None and self._views.get(self.area.id) != at:
            return None
        walks = self._told[0] is not None and self._now - self._told[1] <= LATEST
        reach = max(JUMP, FAST * min(self._now - self._when, LATEST)) if walks or any(self._slid(at)) else JUMP
        boxes = self._near(f, at, before, clean, reach)
        if not boxes and (others := [p for _, p, keys in self._people(at) if self._strays(at, p) or self._somebody_else(keys)]):
            # Real: who walked behind her at a slant touched her, and the two were one thing 135 px high: at the lower edge she was lost for good, 130 px off.
            clean = clean.copy()
            for x, y in others:
                clean[max(0, y - at[1] + BODY[1]) : max(0, y - at[1] + BODY[3]), max(0, x - at[0] - SLIM) : max(0, x - at[0] + SLIM)] = False
            boxes = self._near(f, at, before, clean, reach)
        found = [(box, middle(cell(((box[0] + box[2]) // 2 - FOOT[0], box[3] - FOOT[1])))) for box in boxes]
        if len(found) > 1:
            found = [one for one in found if all(not self._held[i] or abs(one[1][i] - at[i] - self._feet[i]) <= STEP for i in (0, 1))]

        def stood(box: tuple[int, int, int, int]) -> bool:
            """Was that there in the picture before as well? Back from the menu or a fight, with the view where it was, nobody has moved."""
            if self._last is None:
                return True
            s = slice(max(0, box[1] - at[1]), box[3] - at[1]), slice(max(0, box[0] - at[0]), box[2] - at[0])
            return self._last[1] == at and (self._last[0][s] == f[s]).mean() > 0.9

        known = [one for one in found if self._last_seen and max(math.dist(q, before) for q in (one[1], self._last_seen)) <= STEP and stood(one[0])]
        if len(found) > 1 and known:  # both stand, and he was seen in this place
            found = known
        found = [one for one in found if not self._strays(at, one[1]) and (math.dist(one[1], before) <= 2 * STEP or not stood(one[0]))]
        if walks:
            to = math.sin(math.radians(self._told[0])), -math.cos(math.radians(self._told[0]))
            # Where he was only reckoned to be he may not have got to. Real: she slid along a wall, and was refused for being 11 px behind that.
            short = lambda p: self._unseen and math.dist(p, before) <= 2 * STEP  # noqa: E731
            found = [one for one in found if sum((one[1][i] - before[i]) * to[i] for i in (0, 1)) >= -STEP or short(one[1])]
        if len(found) != 1:
            return None
        box, p = found[0]
        # Drawn small he has no shadow, so what is larger than one person is two, and if it lies where the view keeps him he may be one of
        # them. Real: a thief on the roof ran into him, the two were 65 px high, and his companion was taken for him, 40 px off.
        if self.area.scale < 1 and not known:
            for heap in self._near(f, at, before, clean, reach, heaps=True):
                if heap != box and all(not self._held[i] or heap[i] <= at[i] + self._feet[i] <= heap[i + 2] for i in (0, 1)):
                    return None
        return None if math.dist(p, before) > reach else p

    def _behind(self, at: Pos, before: Pos | None, came: bool) -> Pos | None:
        """Not to be seen, behind a tree or a house. The way the view slides it keeps him at FEET; the other way he is where he was. Back
        from the menu or a fight he has not moved if the view has not. Real: at the right edge of the roofs two stood close together, and
        the first look after the menu did not say where."""
        if before is None or came or self._last is None:
            return before if before == (at[0] + self._feet[0], at[1] + self._feet[1]) or came and self._views.get(self.area.id) == at else None
        slid = at[0] - self._last[1][0], at[1] - self._last[1][1]
        # Real: in a story the view went on to somebody else, and he, who had stood 100 px to the left of the middle, was said to be in it.
        if max(map(abs, slid)) > JUMP or self._was_aside and any(slid[i] and not self._went_along[i] for i in (0, 1)):
            return None
        walks = self._told[0] is not None and self._now - self._told[1] <= LATEST
        return tuple(at[i] + self._feet[i] if slid[i] or walks and self._held[i] else self._across(i, at, before, abs(slid[1 - i])) for i in (0, 1))

    def _across(self, i: int, at: Pos, before: Pos, n: int) -> int:
        """Where he is, sideways (i = 0) or up and down (1), while the view slides `n` px the other way only. Two arrow keys send him as
        far both ways, so at the edge of the painting he goes on across the screen. Real: under a bridge he came to be 144 px from
        where he had vanished, and was not known again. Where he was seen, he went on in 143 of 159 such looks if he was off FEET
        already. From FEET he only does so at the edge: elsewhere it is a wall that keeps him, or the view would go with him.
        With one key down he slides along a slanted wall, and how far across is not known: 8 px while the view went 32."""
        way, when = self._told
        to = 0 if way is None or way % 90 == 0 or self._now - when > LATEST else round((math.sin if i == 0 else lambda a: -math.cos(a))(math.radians(way)))
        aside = before[i] - at[i] - self._feet[i]
        if not to or abs(aside) <= STEP // 2 and not self._ends(i, at, to):
            return before[i]
        self._sent, p = True, before[i] + to * n
        if aside * to < -STEP // 2:  # back to where the view goes with him again
            return min(p, at[i] + self._feet[i]) if to > 0 else max(p, at[i] + self._feet[i])
        return min(max(p, at[i]), at[i] + (W, H)[i])

    def _ends(self, i: int, at: Pos, to: int) -> bool:
        """Is the view at the edge of the painting on this side, as far as that can be told: is all of it known this way?"""
        (low, high, spare), size = self.area.sides(i, self.area.seen_box()), (W, H)[i]
        return high - low - spare > size and (high - low - spare) % TILE[i] == 0 and (at[i] + size >= high - spare if to > 0 else at[i] <= low + spare)

    def _his(self, k: np.ndarray, x: np.ndarray, y: np.ndarray, p: Pos) -> None:
        """Prints that seem to be his, where he is at `p`. They are once they have been with him at another place too: the ground
        that he has just stepped off looks new as well, and so does somebody else who stands where he has gone out of sight. Who walks
        behind him is with him everywhere, so what is not close to his middle does not count. Real: the edge of 林月如 was learned as
        his, and when she walked alone he was said to be 48 px ahead of her."""
        k, x, y = (v[_slim(x)] for v in (k, x, y))
        if len(self._maybe) > 50_000:
            self._maybe = {}
        ones = list(zip(k.tolist(), x.tolist(), y.tolist()))
        sure = np.array([self._maybe.setdefault(one, p) != p for one in ones], bool)
        self.looks.add(k[sure], 0, x[sure], y[sure])

    def _unlearn(self, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
        """These prints are on him, here. Where they are known from somewhere else as well, as far off as in TWICE, that was learned by mistake."""
        here = set(zip(k.tolist(), x.tolist(), y.tolist()))
        wrong = {(one, u + dx, v + dy) for one, u, v in here for dx, dy in TWICE} - here
        self.looks.remove([(one, 0, u, v) for one, u, v in wrong])

    def _own(self, part: np.ndarray, him: np.ndarray, corner: Pos) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The prints that lie on him with all of their points, and nowhere else in the picture: the border of a box repeats itself."""
        k, x, y = prints(part, MANY)
        inside = np.ones(len(k), bool)
        for px, py in _AT:
            inside &= him[y + py, x + px]
        k2, x2, y2 = self._all
        around = (x2 < corner[0]) | (x2 >= corner[0] + part.shape[1]) | (y2 < corner[1]) | (y2 >= corner[1] + part.shape[0])
        inside &= ~np.isin(k, k2[around])
        return k[inside], x[inside], y[inside]

    def _forget(self, a: Area) -> None:
        """No larger than the screen, and nobody has walked in it: it was a fight or a picture, no place."""
        if self._small(a) and len(a.trail) < 2 and not a.marks and not a.exits:
            self._drop(a)

    @staticmethod
    def _small(a: Area) -> bool:
        x0, y0, x1, y1 = a.seen_box()
        return x1 - x0 <= W and y1 - y0 <= H

    def _drop(self, a: Area) -> None:
        self.areas.pop(a.id, None)
        self.places.drop(a.id)
        self._dirty.discard(a.id)
        for b in self.areas.values():
            for c in [c for c, to in b.exits.items() if to[0] == a.id]:
                b.shut(c)
        self.changed += 1
        if self._left and self._left[0] is a:
            self._left = None

    # --- from place to place ---------------------------------------------------------------------------------------------------
    def _came(self, area: Area) -> None:
        old, p, head = self._left
        entry = self._entry[1] if self._entry and self._entry[0] is area else self.pos
        self._left = self._entry = None
        if old is not area:
            self._link = self.otherwise = None
        if old is area or p is None or self.pos is None or head is None:
            return  # without having walked there: the story has put him here
        c = cell(p)
        # Real: an exit had been noted 130 px from where she went out, with no point of her track near it. It leads to the same door as the one she takes now.
        lost = lambda q: math.dist(old.exits[q][1], entry) <= DOOR and all(math.dist(q, t) > 5 for t in old.trail)  # noqa: E731
        for q in [q for q, (to, _) in old.exits.items() if math.dist(q, c) <= 5 or (to == area.id and math.dist(q, c) * STEP <= STAIRS and (q in old.back or lost(q)))]:
            if q not in old.back and (to := self.areas.get(old.exits[q][0])) and to is not area:
                self.otherwise = old, area, to
            old.shut(q)
        self._link = old, c
        old.exits[c] = area.id, entry
        old.heads[c] = head
        self._way_back(old, c)
        self._touch(old)

    def _way_back(self, old: Area, c: Pos) -> None:
        """Where he came in by this exit he should get out again, if none is known there that leads back. There may be others farther off."""
        to, q = old.exits[c]
        area = self.areas.get(to)
        if area and cell(q) not in area.exits and not any(i == old.id and math.dist(middle(e), q) <= STAIRS for e, (i, _) in area.exits.items()):
            area.exits[cell(q)] = old.id, middle(c)
            area.heads[cell(q)] = (old.heads.get(c, 0) + 180) % 360
            area.back.add(cell(q))
            self._touch(area)

    # --- keeping it --------------------------------------------------------------------------------------------------------------
    def save(self) -> None:
        if not self.folder:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        for i in sorted(self._dirty & set(self.areas)):
            a = self.areas[i]
            x0, y0, x1, y1 = a.seen_box()
            s = a._part((x0, y0), x1 - x0, y1 - y0)
            tmp = self.folder / f"{i}.tmp.png"
            Image.fromarray(np.dstack([colours(a.canvas[s]), np.where(a.sure[s] > 0, 255, 0).astype(np.uint8)])).save(tmp, compress_level=1)
            os.replace(tmp, self.folder / f"{i}.png")
        known = {
            str(a.id): {
                "name": a.name, "corner": self._corner(a), "trail": sorted(a.trail), "dim": sorted(a.dim),
                "blocked": sorted(a.blocked), "refused": [[*c, h] for c, h in a.refused], "marks": a.marks, "exits": [[*c, i, list(q)] for c, (i, q) in a.exits.items()], "heads": [[*c, h] for c, h in a.heads.items()], "back": sorted(a.back), "missed": [[*c, n] for c, n in a.missed.items()], "like": a.like, "also": a.also, "small": a.small,
            }
            for a in self.areas.values()
        }  # fmt: skip
        tmp = self.folder / "atlas.tmp"
        tmp.write_text(json.dumps({"areas": known, "late": round(self.late, 3), "saved": round(time.time())}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.folder / "atlas.json")
        np.save(self.folder / "looks.npy", self.looks.of(0))
        self._dirty = set()

    @staticmethod
    def _corner(a: Area) -> list[int]:
        return list(a.seen_box()[:2])

    def _load(self) -> None:
        path = self.folder / "atlas.json"
        if not path.exists():
            return
        kept = json.loads(path.read_text(encoding="utf-8"))
        self.late = kept.get("late", self.late)
        for i, d in kept["areas"].items():
            f = np.asarray(Image.open(self.folder / f"{i}.png").convert("RGBA"))
            x, y = d["corner"]
            a = Area(int(i), d["name"], packed(f[..., :3]), np.where(f[..., 3] > 0, SURE, 0).astype(np.uint8), (-x, -y))
            a.trail = {(u, v) for u, v in d["trail"]}
            a.dim = {(u, v) for u, v in d.get("dim", ())}
            a.blocked = {(u, v): -math.inf for u, v in d["blocked"]}
            a.refused = {((u, v), h) for u, v, h in d["refused"]}
            a.marks = {n: tuple(p) for n, p in d["marks"].items()}
            a.exits = {(u, v): (to, tuple(q)) for u, v, to, q in d["exits"]}
            a.heads = {(u, v): h for u, v, h in d.get("heads", ())}
            a.back = {(u, v) for u, v in d.get("back", ())}
            a.missed = {(u, v): n for u, v, n in d.get("missed", ())}
            a.like, a.also, a.small = d.get("like", 0), d.get("also", []), d.get("small", 0)
            self.areas[a.id] = a
            k, px, py = prints(a.canvas)
            seen = a.sure[np.minimum(py + 3, len(a.sure) - 1), np.minimum(px + 2, a.sure.shape[1] - 1)] > 0
            self.places.add(k[seen], a.id, px[seen] + x, py[seen] + y)
        for a in list(self.areas.values()):
            for c in list(a.exits):
                self._way_back(a, c)
        if (him := self.folder / "looks.npy").exists():
            rows = np.load(him)
            rows = rows[_slim(rows[:, 2])]  # the others were learned before this was known
            self.looks.add(rows[:, 0], 0, rows[:, 2], rows[:, 3])
