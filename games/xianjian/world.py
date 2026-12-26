"""The map the player would sketch on paper, built from what scrolled past on screen.

The camera follows the hero, so the background scroll *is* the hero's movement, always a
whole number of steps: one step = 16 px sideways and 8 px up/down at native resolution.
Tiles are addressed as (u, r): u counts steps along UP ↗, r along RIGHT ↘, relative to
where the hero first stood in that area.
"""

from __future__ import annotations

import heapq
import json
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pal_llm.pictures import differing

from .vision import FEET, HERO, OUT_H, OUT_W, SX, SY, H, W, font

Pos = tuple[int, int]
DIRS: dict[str, Pos] = {"up": (1, 0), "right": (0, 1), "down": (-1, 0), "left": (0, -1)}
SAME_PLACE = 0.55  # match quality above which two views show the same place (cuts score ~0.1-0.3)
DARK = 32  # a fading screen is nearly black and would match any dark corner of any map
KNOWN_AREA = 0.80  # to recognise a place where we expect it
SURELY_KNOWN = 0.92  # …and anywhere else: two cave entrances that only look alike reached 0.89
# To recognise the very tile we stood on, or one beside it. With a big monster in the picture and on the map it fits by 0.74
# to 0.86; of 7283 pictures from behind an exit, held against the tile before that exit, 7 reached 0.72.
NOT_MOVED = 0.72
# A picture that is mostly pond fitted the water at the edge of four other maps by 1.0, and as well a step or two beside. Of
# 722 places found again far from where we were every one fitted better by 0.12 and more than the tiles around it (all but
# one by 0.157), and 75 pieces of plain water by 0.071 at most.
STANDS_OUT = 0.1
SWAYING = 0.65 # rows that slide show the right place by 0.74 and more, that monster included, a wrong one by 0.55 at most

_mask = np.ones((H, W), bool)
_mask[50:125, 136:186] = False  # the hero's sprite does not scroll
_PROBES = np.argwhere(_mask)[np.random.default_rng(7).choice(int(_mask.sum()), 120, replace=False)]  # (y, x)
_yy, _xx = np.mgrid[-4:5, -8:9]
_DIAMOND = 2 * abs(_yy) + abs(_xx) <= 8  # the middle of a floor tile
# The posts of a stone bridge stand 3 steps apart: another bridge fitted by 0.97, and by 0.95 three steps on. Of 178 places found
# again far away one fitted so well (by 0.09) 3 steps on, and that one beside it already; all others were better there by 0.16 and more.
_BESIDE = [(u, r) for u in range(-3, 4) for r in range(-3, 4) if 0 < abs(u) + abs(r) <= 2 or (abs(u) + abs(r) == 3 and 0 in (u, r))]
# What _ground says about open water of the pond with the drifting leaves, always exactly this. Of all tiles walked on in two
# games only those of that pond come within 1 of it; the next ones, on the same maps, are 4 and more away.
WATER = (26, 28, 29, 6, 7, 8)
BRIGHT = 64  # no pixel of that water is brighter
# Bright pixels that two views have in common at least, if they show the same place. On 271 maps in two games every tile hung together
# with the rest by 31 and more (a dark tunnel; 1595 on a map with water), an island drawn onto the map of the pond by 0.
SHARED = 10
RIPPLE = 5  # how far, in pixels, a rippling picture (water, heat) moves a row to either side
CELL = 8  # side of the small squares in which a map is corrected
# Share of pixels that differ in a square where something else is drawn now. Of 33,000 squares under water 97% had less than
# 0.3 (ripples), hardly any 0.3 to 0.6, and those with a monster or a friend on the map up to 1.
STRANGE = 0.4
LOOKS = 3  # from so many tiles. With 2 a place full of lava once fitted its map by only 0.65 afterwards, with 3 by 0.93
WALL = 100.0  # what a step costs that was refused before: a railing between two floors, or only somebody in the way
# The same for a step refused twice in this very walk, half a second apart. Under a stone path that crosses above, the known way round led
# through another area and was 180 steps long: with WALL alone travel never took it. Not for good: of 50 tiles that had refused us
# and were walked on later, 40 let us in by the same step, and the tiles of that crossing are walked by the step that was refused below.
SHUT = 10_000.0
# The same for a step that was refused on what may be another floor. In a house with a gallery the passage below runs under it for 14
# tiles. Three steps refused below lay on the only way above: with WALL for them there as well, travel never took the stairs, a way of 60
# steps, and once above it went down again to try from below. A railing seen from its other side should still count a little.
HEARD = 10.0
# A gap in the walked ground of at most so many tiles is crossed before travel goes round through rooms that share a map because they
# look the same: which door leads where is not known there. The story had walked the hero across 3 tiles from a city wall to the next
# roof, and travel took a way of 500 steps instead. On 45 other maps so small a gap and such a way round came together on three only,
# all in the pond. If the gap cannot be crossed, that is known after a few bumps, and travel goes round after all.
GAP = 3
RETRY = 40.0  # what an old obstacle costs once there is no way without one: as much as 40 known steps, and path's limit allows two or three
# What a step on walked ground costs, on the way to walked ground that no walked way leads to (the story had walked the hero across
# the gap). With 1 the way led straight across an island into a corner, with 0.5 to 0.2 over 20 unknown tiles, with 0.17 and less
# over the 5 of the gap. On 333 such ways on older maps 0.125 took 41% fewer unknown tiles than 1, and met as many obstacles.
KEEP = 0.1
# Two floors that cross in one picture share the tiles of the crossing: a city wall above a street, 2 tiles wide and 1 tile wide where
# streets were walked below it. Where walked ground lies on both sides over a longer stretch it is a square, and one floor.
WIDE = 4
LIKELY = 20  # maps worth a close look. In 135 recorded pictures the right one came first or second, sixth at worst in the colours of night
PATTERN_BITS = 18  # room for as many different small patterns
ALIKE = 12.0  # colour distance below which two floors count as the same kind
# The same for ground shown as never tried, where a wrong guess would mislead. Held against 41 older copies of the maps: of
# 4400 tiles walked on later 54% were like at least USUAL of the walked ones and hardly like any obstacle, of 852 tiles that
# refused us later 7%. With 12, no such share and obstacles up to half it was 80% and 42%: behind a tree we "walk" on leaves.
SAME_FLOOR = 6.0
USUAL = 0.05
UNTRIED, ENDS, UNSURE = (70, 140, 255), (255, 150, 0), (190, 90, 220)  # their colours on the big map
# Steps walked straight on over an assumed exit that show there is none, the same as when travel tries it. With 3 the real one was often
# right there: for 8 of the 13 with just 3 walked beyond, on the latest maps. On those stored with 58 recordings 4 and more were
# walked beyond 10 exits assumed to lead to another area, and none of these was ever walked. Of 312 exits that were walked, on the
# maps of the second game, only one has so much walked ground beyond it, on a bridge.
OVER = 4
BESIDE = 3  # steps. Ground this close to where we walked was in full view and leads nowhere by itself
# How well a picture fits itself one step aside, see _plain. On the lawn outside a wood every tile looks the same: steps were taken for
# obstacles, and we were up to 14 tiles from where we thought. On the way out it was 0.94, 0.96, 0.96 and we still knew the tile, then
# 0.985 and more and we did not. Of 99,000 walked tiles on the other maps of two games the plainest had 0.912, a yard at night, and
# of 4800 recorded pictures 0.929, the red carpet of a throne hall.
PLAIN = 0.936
# Pixels in the hero's box that differ from the map drawn from other tiles. Behind a wall or a tree top 0 (8 times), with only his head in
# sight 66 to 73 (3 times), in full view 338 and more (17 times). Whoever is hidden cannot be seen to turn.
IN_VIEW = 200
ALL_PLAIN = 0.98  # we are out there already, from a saved game for example: no way is better than another, so none is refused


def add(p: Pos, d: Pos, n: int = 1) -> Pos:
    return (p[0] + d[0] * n, p[1] + d[1] * n)


def dist(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def to_px(p: Pos) -> tuple[int, int]:
    """Native pixel offset of a tile relative to the area's origin tile."""
    return 16 * (p[0] + p[1]), 8 * (p[1] - p[0])


def tile_at(x: float, y: float) -> Pos:
    """Tile offset from the hero for a point in the 960x720 picture."""
    a, b = (x / SX - FEET[0]) / 16, (y / SY - FEET[1]) / 8
    return round((a - b) / 2), round((a + b) / 2)


def on_screen(offset: Pos) -> tuple[float, float]:
    dx, dy = to_px(offset)
    return (FEET[0] + dx) * SX, (FEET[1] + dy) * SY


@dataclass
class Area:
    id: int
    name: str = ""
    visited: set[Pos] = field(default_factory=set)
    blocked: set[Pos] = field(default_factory=set)
    marks: dict[str, Pos] = field(default_factory=dict)
    # Tile we left from → (direction walked, area we arrived in, tile we arrived on)
    exits: dict[Pos, tuple[str, int, Pos]] = field(default_factory=dict)
    several: bool = False  # one door has led to two places: rooms that look the same share this map
    guesses: set[Pos] = field(default_factory=set)  # exits assumed to lead back where we came from, never walked
    walls: set[tuple[Pos, Pos]] = field(default_factory=set)  # steps refused between tiles walked before: a railing

    def __post_init__(self):
        self.busy: set[Pos] = set()  # someone is standing there right now; forgotten at the next walk
        self.bumped: set[Pos] = set()  # the part of `blocked` found or tried again in this very walk
        self.held: list[tuple[Pos, Pos]] = []  # the steps between tiles walked before that were refused in this very walk
        self.trail: set[Pos] = set()  # where we have walked since we came here: all on one floor
        # Floors found to cross the rest of the walked ground, see refused. Not stored: which tile belongs to which is partly a guess.
        self.floors: list[set[Pos]] = []
        self.floor = 0  # the one we are on, counted from 1; 0: the rest of the ground
        # (tiles walked, steps refused between tiles walked before) for each floor on which that happened. Of two floors that lie on top of
        # each other over a longer stretch a step refused on one may go well on the other. `walls` has what goes for no floor we know of.
        self.storeys: list[tuple[set[Pos], set[tuple[Pos, Pos]]]] = []
        self.storey = -1  # the one we are on; -1: none of these, -2: no telling
        self.origin = (640, 480)  # canvas pixel of tile (0,0)'s frame corner
        self.canvas = np.zeros((1160, 1600, 3), np.uint8)
        self.seen = np.zeros((1160, 1600), bool)
        self._patterns: np.ndarray | None = None
        # Small squares that no longer look as drawn: how they look now, and the tiles we saw that from
        self._doubts: dict[tuple[int, int], tuple[np.ndarray, set[Pos]]] = {}

    @property
    def label(self) -> str:
        return f"#{self.id}" + (f"「{self.name}」" if self.name else "")

    # --- picture ----------------------------------------------------------
    def _corner(self, p: Pos) -> tuple[int, int]:
        dx, dy = to_px(p)
        return self.origin[0] + dx, self.origin[1] + dy

    def _fit(self, p: Pos) -> None:
        x, y = self._corner(p)
        ch, cw = self.seen.shape
        l, t = max(0, 320 - x), max(0, 200 - y)
        r, b = max(0, x + W + 320 - cw), max(0, y + H + 200 - ch)
        if l or t or r or b:
            l, t, r, b = ((v + 799) // 800 * 800 if v else 0 for v in (l, t, r, b))
            self.canvas = np.pad(self.canvas, ((t, b), (l, r), (0, 0)))
            self.seen = np.pad(self.seen, ((t, b), (l, r)))
            self.origin = (self.origin[0] + l, self.origin[1] + t)

    def trim(self) -> None:
        """Give back the memory of the empty margins, three quarters of all; _fit adds new ones when needed."""
        ys, xs = np.nonzero(self.seen.any(1))[0], np.nonzero(self.seen.any(0))[0]
        if len(ys) and (ys[-1] - ys[0] + 1) * (xs[-1] - xs[0] + 1) < 0.8 * self.seen.size:
            part = np.s_[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
            self.canvas, self.seen = self.canvas[part].copy(), self.seen[part].copy()
            self.origin = (self.origin[0] - int(xs[0]), self.origin[1] - int(ys[0]))

    def paint(self, frame: np.ndarray, p: Pos, q: float = 1.0) -> None:
        """Add the frame to the map. `q`: how well it matches what the map already holds. If not nearly perfect
        (a picture dissolving into a battle), only parts never seen before are added. A rippling picture is put
        straight first: painted as it is, it would leave a map so torn that nobody finds the place again."""
        self._fit(p)
        x, y = self._corner(p)
        canvas, seen = self.canvas[y : y + H, x : x + W], self.seen[y : y + H, x : x + W]
        # Behind the hero the background is unknown: show the sprite until we see that spot properly.
        use = _mask | ~seen
        both = _mask & seen
        if both.any() and frame[both].mean() < 0.95 * canvas[both].mean():
            return  # still fading in: a map painted darker would not be recognised later
        if q < 0.9:
            use = ~seen
        show = _mask
        if (slides := self._slides(frame, x, y)) is not None:
            col = np.arange(W) - slides[:, None]
            inside = (col >= 0) & (col < W)
            frame = np.take_along_axis(frame, np.clip(col, 0, W - 1)[..., None], 1)
            use, show = ~seen & inside, _mask & inside
        if q >= KNOWN_AREA and (q < 0.9 or slides is not None):  # with less we may stand somewhere else
            use |= self._outdated(frame, show & seen, p, canvas)
        canvas[use] = frame[use]
        seen |= show
        self._patterns = None

    def _outdated(self, frame: np.ndarray, known: np.ndarray, p: Pos, canvas: np.ndarray) -> np.ndarray:
        """Where only unseen parts are added, a monster or friend once painted would stay for good, and the place be harder
        to recognise every time. So a small square that looks different from the map, but the same from LOOKS tiles, is
        drawn anew. Whoever follows us is somewhere else at every step. Returns the pixels to paint."""
        off = known & (np.abs(canvas.astype(np.int16) - frame).max(2) > 14)
        share, full = (m.reshape(H // CELL, CELL, W // CELL, CELL).mean((1, 3)) for m in (off, known))
        dx, dy = to_px(p)  # multiples of CELL: the squares of all frames coincide
        strange, new = (full == 1) & (share > STRANGE), np.zeros((H, W), bool)
        for i, j in list(self._doubts):
            y, x = i - dy // CELL, j - dx // CELL
            if 0 <= y < H // CELL and 0 <= x < W // CELL and full[y, x] == 1 and not strange[y, x]:
                del self._doubts[i, j]
        for y, x in np.argwhere(strange).tolist():
            at, part = (y + dy // CELL, x + dx // CELL), np.s_[y * CELL : (y + 1) * CELL, x * CELL : (x + 1) * CELL]
            look, tiles = self._doubts.get(at, (None, set()))
            if look is None or (np.abs(look.astype(np.int16) - frame[part]).max(2) > 14).mean() > 0.2:  # a friend in white is alike all over
                look, tiles = frame[part].copy(), set()
            tiles.add(p)
            self._doubts[at] = look, tiles
            if len(tiles) >= LOOKS:
                new[part] = True
                del self._doubts[at]
        return new

    def patterns(self) -> np.ndarray:
        """What this map is made of: for each number that _patterns can give, whether it occurs here. A step moves the
        picture by a multiple of eight rows, so every fourth row does, as long as they are the same as in the frame."""
        if self._patterns is None:
            rows = np.s_[self.origin[1] % 4 :: 4]
            has = np.zeros(1 << PATTERN_BITS, bool)
            has[_patterns(self.canvas[rows], self.seen[rows])] = True
            self._patterns = has
        return self._patterns

    def _slides(self, frame: np.ndarray, x: int, y: int) -> np.ndarray | None:
        """How far each row of a rippling frame has to slide to lie on the map. None: the picture does not ripple."""
        def equal(d: int, step: int) -> tuple[np.ndarray, np.ndarray]:
            cut = np.s_[y : y + H : step, x + d : x + d + W : step]
            a, b = self.canvas[cut].astype(np.int16), frame[::step, ::step].astype(np.int16)
            ok = self.seen[cut] & _mask[::step, ::step] & (np.maximum(a, b).max(2) > DARK)
            return ok.sum(1), ((np.abs(a - b).max(2) <= 14) & ok).sum(1)

        n, same = equal(0, 4)
        if n.sum() < 350 or (plain := same.sum() / n.sum()) >= 0.9:
            return None
        rows = [equal(d, 1) for d in range(-RIPPLE, RIPPLE + 1)]
        n, same = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        slid = _best_slide(n, same)
        if slid < KNOWN_AREA or 1 - slid > 0.7 * (1 - plain):  # something else than a ripple
            return None
        fit = np.where(n >= 20, same / np.maximum(n, 1), 0.0) - 0.001 * abs(np.arange(len(n)) - RIPPLE)[:, None]
        return _go_on(fit.argmax(0) - RIPPLE, fit.max(0) > 0.5)

    def snapshot(self, p: Pos, size: tuple[int, int]) -> tuple[np.ndarray, dict]:
        """The map around tile p, unseen parts black, and what lies in it as pixel positions in that picture."""
        w, h = size
        cx, cy = self._corner(p)
        x0, y0 = cx + FEET[0] - w // 2, cy + FEET[1] - h // 2
        ch, cw = self.seen.shape
        out = np.zeros((h, w, 3), np.uint8)
        l, t, r, b = max(0, x0), max(0, y0), min(cw, x0 + w), min(ch, y0 + h)
        if r > l and b > t:
            out[t - y0 : b - y0, l - x0 : r - x0] = self.canvas[t:b, l:r] * self.seen[t:b, l:r, None]

        def xy(q: Pos) -> tuple[int, int]:
            dx, dy = to_px((q[0] - p[0], q[1] - p[1]))
            return w // 2 + dx, h // 2 + dy

        def near(ps) -> list[tuple[int, int]]:
            return [c for q in tuple(ps) if 0 <= (c := xy(q))[0] < w and 0 <= c[1] < h]

        return out, {
            "walked": near(self.visited),
            "blocked": near(self.blocked),
            "marks": [[xy(q), n] for n, q in tuple(self.marks.items())],
            "exits": [[xy(q), i] for q, (_, i, _) in tuple(self.exits.items())],
        }

    def match(self, frame: np.ndarray, p: Pos) -> float:
        """0..1: how well the frame fits the stitched picture if the hero stood on p."""
        x, y = self._corner(p)
        ch, cw = self.seen.shape
        x0, y0, x1, y1 = max(0, x), max(0, y), min(cw, x + W), min(ch, y + H)
        if x1 - x0 < 60 or y1 - y0 < 50:
            return 0.0
        c, s = np.s_[y0:y1:4, x0:x1:4], np.s_[y0 - y : y1 - y : 4, x0 - x : x1 - x : 4]
        a, b = self.canvas[c].astype(np.int16), frame[s].astype(np.int16)
        ok = self.seen[c] & _mask[s] & (np.maximum(a, b).max(2) > DARK)  # shared darkness says nothing
        if ok.sum() < 350:
            return 0.0
        q = float((np.abs(a - b).max(2) <= 14)[ok].mean())
        # Under water, in a pool of blood or in a drugged head every row of the picture sways by itself. Letting each row
        # slide a little brings the right place from 0.5–0.7 to over 0.9, and no wrong place beyond 0.7.
        if not 0.25 <= q < 0.95:
            return q
        slid = self._rippling(b, _mask[s], (x0, y0, x1, y1))
        return slid if slid > (q if q >= 0.5 else SWAYING) else q

    def shows_hero(self, frame: np.ndarray, p: Pos) -> bool:
        """Is he in full view on tile p, or hidden behind something? False as well if we do not know what is behind him."""
        self._fit(p)
        x, y = self._corner(p)
        canvas, seen = self.canvas[y : y + H, x : x + W][HERO], self.seen[y : y + H, x : x + W][HERO]
        return int((differing(canvas, frame[HERO]) & seen).sum()) >= IN_VIEW

    def _rippling(self, b: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
        x0, y0, x1, y1 = box
        canvas, seen = (np.pad(m[y0:y1:4], ((0, 0), (RIPPLE, RIPPLE), *((0, 0),) * (m.ndim - 2))) for m in (self.canvas, self.seen))
        n, same = [], []
        for d in range(2 * RIPPLE + 1):
            cut = np.s_[:, x0 + d : x1 + d : 4]
            a = canvas[cut].astype(np.int16)
            ok = seen[cut] & mask & (np.maximum(a, b).max(2) > DARK)
            n.append(ok.sum(1))
            same.append(((np.abs(a - b).max(2) <= 14) & ok).sum(1))
        return _best_slide(np.array(n), np.array(same))

    def walked(self, p: Pos, d: Pos, n: int) -> None:
        """n steps from p in direction d went well: no railing there."""
        for i in range(n):
            a, b = add(p, d, i), add(p, d, i + 1)
            self.walls -= {(a, b), (b, a)}
            if self.storey >= 0 and (a, b) in self.storeys[self.storey][1]:  # it was only somebody in the way, or this is another floor
                del self.storeys[self.storey]
                self.storey = -1

    def refused(self, p: Pos, d: Pos) -> None:
        """A step from p in direction d did not go. Ground we have walked on before is only taken by someone for the
        moment, or belongs to another floor drawn right beside this one."""
        q = add(p, d)
        if q not in self.visited:
            self.blocked.add(q)
            self.bumped.add(q)
            return
        self.busy.add(q)
        self.held.append((p, q))
        found = {(p, q), (q, p)}
        for side in ((d[1], d[0]), (-d[1], -d[0])):
            if (add(p, side, -1), add(q, side, -1)) in self.walls:  # two in a row: no person but a railing, and it goes on
                a, b = add(p, side), add(q, side)
                while a in self.visited and b in self.visited:
                    found |= {(a, b), (b, a)}
                    a, b = add(a, side), add(b, side)
        self.walls |= found
        if self.storey == -1:  # refused at the same step as before, we are most likely on the same floor, come in by another door
            same = (i for i, (tiles, steps) in enumerate(self.storeys) if p in tiles and (p, q) in steps)
            self.storey = next(same, len(self.storeys))
            if self.storey == len(self.storeys):
                self.storeys.append((set(), set()))
            self.storeys[self.storey][0].update(self.trail)
        if self.storey >= 0:
            self.storeys[self.storey][1].update(found)
        if back := self._back_end(p, d):
            x = add(back, d)
            if (x, back) in self.held:  # both sides refuse us: the other ground passes below us, or above
                others = {add(p, d, -n) for n in range(dist(p, x) + 1)}  # the crossing itself belongs to both
                for t, way in ((q, d), (back, (-d[0], -d[1]))):  # a bit of both sides, to show which way the other floor runs
                    while t in self.visited and t not in self.trail and dist(t, p) <= 2 * WIDE:
                        others.add(t)
                        t = add(t, way)
                mine, other = self._parted(self.trail, others)
                self.floors.append(min(mine, other, key=len))  # what neither of them reaches is more likely part of the larger one
                self.floor = len(self.floors) if self.floors[-1] is mine else 0
                shared = self.floors[-1] - self._only(self.floors[-1])
                self.walls = {(a, b) for a, b in self.walls if (a in shared) == (b in shared)}  # no railing: from the other floor it goes

    def not_refused(self, p: Pos, d: Pos) -> None:
        """Take back what `refused` has noted: there the hero could not move at all."""
        q = add(p, d)
        for tiles in (self.blocked, self.bumped, self.busy):
            tiles.discard(q)
        self.held = [step for step in self.held if step != (p, q)]
        self.walked(p, d, 1)

    # --- floors that cross ------------------------------------------------
    def _crossed(self, floor: set[Pos], p: Pos, d: Pos) -> bool:
        """Does other walked ground cross this floor at p, going in direction d?"""
        def across(t: Pos) -> bool:
            if t not in floor or (q := add(t, d)) in floor or q not in self.visited:
                return False
            back = next((b for n in range(1, WIDE + 1) if (b := add(t, d, -n)) not in floor), t)
            return back != t and back in self.visited

        if not across(p):
            return False
        n = 1
        for side in ((d[1], d[0]), (-d[1], -d[0])):
            t = add(p, side)
            while n <= WIDE and across(t):
                n, t = n + 1, add(t, side)
        return n <= WIDE

    def _back_end(self, p: Pos, d: Pos) -> Pos | None:
        """A step from p in direction d onto walked ground was refused. Is there walked ground on the other side of our trail as well?
        Then maybe another floor crosses here. The tile where it goes on, behind us; None if there is none, or if we know already."""
        if self.floor or not self._crossed(self.trail, p, d):
            return None
        while p in self.trail:
            p = add(p, d, -1)
        return p

    def across(self, p: Pos, d: Pos) -> int:
        """How many steps back from p, after a step in direction d was refused, to find out whether another floor crosses here: 0 if
        there is no reason to try."""
        back = self._back_end(p, d)
        return dist(p, back) if back and (add(back, d), back) not in self.held else 0

    def _parted(self, trail: set[Pos], others: set[Pos]) -> tuple[set[Pos], set[Pos]]:
        """The walked tiles of two floors that cross, of which we know a bit each: every tile goes to the one that reaches it first on walked
        ground, and those where one goes on behind the other to both. Under a gate where somebody bars the way the street ends
        below the wall, so walked ground hangs together there as well: just following it from one side both floors were one again."""
        mine, other = edges = [set(trail), set(others)]
        while edges[0] or edges[1]:
            edges = [self._next(mine, other, edges[0]), self._next(other, mine, edges[1])]
        return mine, other

    def _next(self, own: set[Pos], other: set[Pos], edge: set[Pos]) -> set[Pos]:
        """One step further from the tiles `edge` of a floor. Adds the tiles to `own`, and returns those to go on from."""
        new, later = set(), set()
        for p in edge:
            for d in DIRS.values():
                line = [add(p, d, n) for n in range(1, WIDE + 2)]
                n = next((n for n, q in enumerate(line) if q in own or q not in other), 0)
                if line[n] in own and own.issuperset(line[:n]) or line[n] in other or line[n] not in self.visited or (p, line[0]) in self.walls:
                    continue
                if self._crossed(own, p, d):
                    later.add(p)  # what is behind us may turn out to be this floor too
                else:
                    new |= set(line[: n + 1])
        own |= new
        return new | later if new else new

    def _only(self, floor: set[Pos]) -> set[Pos]:
        """The tiles of this floor without those where other ground crosses it."""
        out = set(floor)
        for p in floor:
            for d in DIRS.values():
                if add(p, d) in self.visited and self._crossed(floor, p, d):
                    t = p
                    while t in floor:
                        out.discard(t)
                        t = add(t, d, -1)
        return out

    def floor_at(self, p: Pos) -> int:
        """The floor that tile p belongs to. Where two cross there is no telling: 0."""
        return next((i for i, floor in enumerate(self.floors, 1) if p in floor and p in self._only(floor)), 0)

    def away(self, floor: int) -> set[Pos]:
        """Walked tiles that no step leads to from this floor."""
        if floor:
            return self.visited - self.floors[floor - 1]
        return {p for f in self.floors for p in self._only(f)}

    def tread(self, before: Pos | None, p: Pos, fresh: bool) -> None:
        """We are on tile p now, and were on `before`. `fresh`: in between we did not know where we were. After a fight we stand where
        we stood, but any passage leads 2 steps on at least, maybe to another floor."""
        if before not in self.trail or (fresh and dist(before, p) > 1):
            self.trail, self.floor, self.storey = {p}, self.floor_at(p), self.storey_at(p)
            return
        line = {p}
        if 0 in (off := add(p, before, -1)):
            n = max(map(abs, off))
            line |= {(before[0] + off[0] * i // n, before[1] + off[1] * i // n) for i in range(1, n)}
        self.trail |= line
        if self.storey >= 0:
            self.storeys[self.storey][0].update(line)
        if self.floor:
            self.floors[self.floor - 1] |= line
        elif other := self.floor_at(p):
            if self.trail <= self.floors[other - 1]:
                self.floor = other  # we came here right on the crossing
            else:
                del self.floors[other - 1]  # one floor after all

    def forget_floors(self) -> None:
        self.floors, self.trail, self.floor = [], set(), 0
        self.storeys, self.storey = [], -1

    def storey_at(self, p: Pos) -> int:
        """Which of `storeys` we are on when we arrive at tile p. -1: none. -2: there is no telling, for several have it."""
        near = {p, *(add(p, d) for d in DIRS.values())}  # we come down some stairs a step beside where we go up
        found = [i for i, (tiles, _) in enumerate(self.storeys) if near & tiles]
        return found[0] if len(found) == 1 else -2 if found else -1

    def wall(self, p: Pos, q: Pos, storey: int) -> float:
        """What the step from p to its neighbour q costs on top on this storey, for a longer route."""
        step = (p, q)
        if (storey >= 0 and step in self.storeys[storey][1]) or (storey == self.storey == -2 and step in self.walls and step in self.held):
            return SHUT if self.held.count(step) > 1 else WALL
        return HEARD if step in self.walls else 0.0

    def _shortlist(self, frame: np.ndarray, candidates: list[Pos], keep: int = 12) -> list[Pos]:
        """Compare a few dozen scattered pixels for all candidates at once and keep the most promising."""
        c = np.array(candidates)
        n, same = self._probe(frame, c, _PROBES[:30])  # most places are nothing like it, which a few pixels show
        c = c[(n < 6) | (same > 0.25 * n)]
        n, same = self._probe(frame, c, _PROBES)
        score = np.where(n >= 12, same / np.maximum(n, 1), 0.0)
        return [(int(c[i, 0]), int(c[i, 1])) for i in np.argsort(-score, kind="stable")[:keep] if score[i] > 0.35]

    def _probe(self, frame: np.ndarray, c: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For every candidate tile: how many of these pixels are known there, and how many of them look the same."""
        x = self.origin[0] + 16 * (c[:, 0] + c[:, 1])[:, None] + at[:, 1]
        y = self.origin[1] + 8 * (c[:, 1] - c[:, 0])[:, None] + at[:, 0]
        h, w = self.seen.shape
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        x, y = np.where(inside, x, 0), np.where(inside, y, 0)
        a, b = self.canvas[y, x].astype(np.int16), frame[at[:, 0], at[:, 1]].astype(np.int16)
        ok = inside & self.seen[y, x] & (np.maximum(a, b).max(2) > DARK)
        return ok.sum(1), ((np.abs(a - b).max(2) <= 14) & ok).sum(1)

    def stands_out(self, frame: np.ndarray, p: Pos, q: float) -> bool:
        """Does the frame fit tile p, by q, clearly better than the tiles around it? If not, it does not show where we are."""
        return all(q - self.match(frame, add(p, d)) >= STANDS_OUT for d in _BESIDE)

    def locate(self, frame: np.ndarray, candidates, only_here: bool = False) -> tuple[float, Pos | None]:
        """The tile that fits best. `only_here`: only tiles that stand out."""
        best: tuple[float, Pos | None] = (0.0, None)
        candidates = list(candidates)
        if len(candidates) > 24:
            candidates = self._shortlist(frame, candidates)
        for p in candidates:
            q = self.match(frame, p)
            if q > best[0] and (not only_here or self.stands_out(frame, p, q)):
                best = (q, p)
        return best

    def _dark(self, p: Pos) -> bool:
        """Black void in the picture: outside the map."""
        x, y = self._corner(p)
        x, y = x + FEET[0], y + FEET[1]
        if not (2 <= y < self.seen.shape[0] - 2 and 4 <= x < self.seen.shape[1] - 4):
            return False
        return bool(self.seen[y, x] and self.canvas[y - 2 : y + 3, x - 4 : x + 5].max() < 16)

    def _ground(self, p: Pos) -> np.ndarray | None:
        """What a tile's floor looks like: mean and spread of its colours."""
        x, y = self._corner(p)
        x, y = x + FEET[0], y + FEET[1]
        if not (4 <= y < self.seen.shape[0] - 5 and 8 <= x < self.seen.shape[1] - 9):
            return None
        m = _DIAMOND & self.seen[y - 4 : y + 5, x - 8 : x + 9]
        if m.sum() < 20:
            return None
        px = self.canvas[y - 4 : y + 5, x - 8 : x + 9][m].astype(np.float32)
        return np.concatenate([px.mean(0), px.std(0)])

    def _at_sea(self, p: Pos) -> bool:
        """Open water of the pond on all sides: only a leaf that carries us gets there, and none is ever boarded there."""
        near = (self._ground(q) for q in (p, *(add(p, d) for d in DIRS.values())))
        return all(g is not None and np.abs(g - WATER).max() <= 2 for g in near)

    def views(self, tiles) -> np.ndarray:
        """The part of the canvas that is on screen from these tiles."""
        out = np.zeros_like(self.seen)
        for p in tiles:
            x, y = self._corner(p)
            out[y : y + H, x : x + W] = True
        return out

    def view(self, p: Pos) -> np.ndarray:
        """The picture from tile p as the map has it, black where nothing was seen."""
        self._fit(p)
        x, y = self._corner(p)
        return self.canvas[y : y + H, x : x + W] * self.seen[y : y + H, x : x + W, None]

    def erase(self, tiles: set[Pos]) -> None:
        """These tiles were never here, nor what only they show."""
        gone = self.views(tiles)
        self.visited = self.visited - tiles
        self.seen = self.seen & ~(gone & ~self.views(self.visited))
        self.canvas = self.canvas * self.seen[..., None]
        self._patterns = None

    def _plain_tiles(self) -> set[Pos]:
        """Walked tiles from where the map shows PLAIN ground all over: _plain for all of them at once."""
        for p in self.visited:
            self._fit(p)
        cut = np.s_[self.origin[1] % 4 :: 4, self.origin[0] % 4 :: 4]  # a step moves the picture by multiples of 4
        px, seen, mask = self.canvas[cut].astype(np.int16), self.seen[cut], _mask[::4, ::4]
        out = set(self.visited)
        for a, b in ((np.s_[2:, :-4], np.s_[:-2, 4:]), (np.s_[:-2, :-4], np.s_[2:, 4:])):
            ok = seen[a] & seen[b] & (np.maximum(px[a], px[b]).max(2) > DARK)
            same, show = ok & (np.abs(px[a] - px[b]).max(2) <= 14), mask[a] & mask[b]
            for p in tuple(out):
                x, y = (v // 4 for v in self._corner(p))
                part = np.s_[y : y + H // 4 - 2, x : x + W // 4 - 4]
                n = (ok[part] & show).sum()
                if n < 350 or (same[part] & show).sum() < PLAIN * n:
                    out.discard(p)
        return out

    def _mow(self, tiles: set[Pos]) -> None:
        """Where all these tiles show is plain ground, draw it over what stands there by itself: a friend, or a bit of a wood that is
        somewhere else. What reaches beyond, like the edge of the wood itself, stays. Anything real is drawn again when next seen."""
        self._patterns = None
        known = self.views(tiles) & self.seen
        ys, xs = np.nonzero(known)
        at, grass = ys % 16 * 32 + xs % 32, np.zeros((512, 3), np.uint8)  # the ground repeats like this
        for i in range(512):
            if len(px := self.canvas[ys[at == i], xs[at == i]]):
                grass[i] = np.median(px, axis=0)
        h, w = (n // CELL for n in self.seen.shape)
        rows, cols = np.indices((h * CELL, w * CELL), np.int32)
        lawn = grass[rows % 16 * 32 + cols % 32]
        off = self.seen[: h * CELL, : w * CELL] & (np.abs(self.canvas[: h * CELL, : w * CELL].astype(np.int16) - lawn).max(2) > 14)
        strange, inside = (m[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL) for m in (off, known))
        strange, inside = strange.any((1, 3)), inside.all((1, 3))
        for start in np.argwhere(strange & inside).tolist():
            queue = [tuple(start)] if strange[tuple(start)] else []
            for i, j in queue:
                for n in ((i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)):
                    if 0 <= n[0] < h and 0 <= n[1] < w and strange[n]:
                        strange[n] = False
                        queue.append(n)
            if all(inside[n] for n in queue):
                for i, j in queue:
                    part = np.s_[i * CELL : (i + 1) * CELL, j * CELL : (j + 1) * CELL]
                    self.canvas[part] = lawn[part]

    def lost_out_there(self) -> set[Pos]:
        """Walked tiles amid ground that looks the same everywhere, see PLAIN: older programs did not notice when they no longer knew the
        tile there. The first such tile from ground we can tell apart is right, walks stop there now. On the latest 211 maps, 45,000 tiles, only the lawn outside that wood has any."""
        def beyond() -> set[Pos]:
            plain = self._plain_tiles()
            return {p for p in plain if not any(add(p, d) in self.visited - plain for d in DIRS.values())} - set(self.exits)

        if not (tiles := beyond()):
            return tiles
        self._mow(tiles)  # friends drawn there hide how plain it is
        return beyond()

    def forget_tiles(self, tiles: set[Pos]) -> int:
        """We do not know that we walked there, nor that we bumped into anything from there. What the map shows stays: a saved game from
        there is still found by it. Returns how many obstacles are gone."""
        self.forget_floors()
        self.visited = self.visited - tiles
        near = {q: [add(q, d) for d in DIRS.values()] for q in self.blocked}
        gone = {q for q, ps in near.items() if tiles.intersection(ps) and not self.visited.intersection(ps)}
        self.blocked = self.blocked - gone
        self.walls = {step for step in self.walls if not tiles.intersection(step)}
        return len(gone)

    def double(self, p: Pos, q: Pos) -> Pos | None:
        """Is the place around p drawn a second time around q? Then how far apart the two drawings are. Asked of tiles that walked
        ground leads to from p, 10 to 40 steps away, where p's side alone fills the screen: they all have to say the same."""
        if dist(p, q) <= 40:  # too near to tell: what is around p is around q as well
            return None
        near, said = [x for x in self._reach(p) if 10 <= dist(x, p) <= 40], set()
        for x in near[:: max(1, len(near) // 6)]:  # nearly always the first one says no
            v = self.view(x)
            s, at = self.locate(v, _around({add(add(x, q), p, -1)}, 4))
            if at is None or s < KNOWN_AREA or not self.stands_out(v, at, s):  # 0.87 to 0.95 there: people on the street had moved
                return None
            said.add(add(at, x, -1))
        return said.pop() if len(near) >= 6 and len(said) == 1 else None

    def apart(self) -> set[Pos]:
        """Walked tiles that do not belong on this map: what is on screen there has nothing but open water in common with the
        views from the other tiles. A picture that was mostly water once fitted here, and another place was drawn on."""
        tiles = sorted(self.visited, key=lambda p: dist(p, (0, 0)))  # where the map was begun comes first, and stays
        for p in tiles:
            self._fit(p)
        at = np.array([self._corner(p) for p in tiles]).reshape(-1, 2)
        n = np.pad((self.seen & (self.canvas.max(2) > BRIGHT)).cumsum(0).cumsum(1), ((1, 0), (1, 0)))  # bright pixels above and left of each
        left, queue = np.arange(len(tiles)) > 0, [0]
        for i in queue if tiles else ():
            x0, y0 = np.maximum(at, at[i]).T
            x1, y1 = np.maximum(np.minimum(at, at[i]).T + [[W], [H]], (x0, y0))
            new = left & (n[y1, x1] - n[y0, x1] - n[y1, x0] + n[y0, x0] > SHARED)
            left &= ~new
            queue += np.nonzero(new)[0].tolist()
        out = {tiles[i] for i in np.nonzero(left)[0]}
        both = self.views(out) & self.views(self.visited - out) & self.seen
        return out if both.any() and np.abs(self.canvas[both].mean(0) - WATER[:3]).max() <= 2 else set()

    def _step_costs(self):
        """Cost of stepping on a tile never walked: 1.5 if floor that looks like it was always
        walkable, up to 6.5 if we always bumped into it. Only a preference, so a wrong guess does no harm."""
        alike = self._alike_ground(ALIKE)
        known: dict[Pos, float] = {}

        def cost(p: Pos) -> float:
            if p not in known:
                g = self._ground(p)
                yes, no = alike(g) if g is not None else (0, 0)
                known[p] = 1.5 + 5.0 * no / (yes + no) if yes + no else 2.5
            return known[p]

        return cost

    def _alike_ground(self, limit: float):
        """A function that tells how many walked tiles, and how many we bumped into, look like some ground."""
        samples = [np.array([g for p in tuple(ps) if (g := self._ground(p)) is not None]) for ps in (self.visited, self.blocked)]
        return lambda g: tuple(int((np.linalg.norm(s - g, axis=1) < limit).sum()) if len(s) else 0 for s in samples)

    def untried(self) -> tuple[dict[Pos, bool], dict[Pos, bool]]:
        """Where one could still go from the walked ground, judged by the picture alone: ground never stepped on that looks
        like it and hangs together with it, leaving out what lies right beside it, and the tiles where such ground (or
        walked ground) meets what was never on screen. True: looks walkable. False: hard to tell, or only to be reached
        across a tile that is. Such tiles are crossed one at a time: with three in a row whole woods and the void around
        a tomb were shown, and of 121 places where we later walked off older maps it marked 78 instead of 75."""
        alike = self._alike_ground(SAME_FLOOR)
        looks: dict[Pos, bool | None] = {}  # None: does not look like ground to walk on

        def look(p: Pos) -> bool | None:
            if p not in looks:
                yes, no = (0, 0) if self._dark(p) else alike(self._ground(p))
                usual = yes >= max(3, USUAL * len(self.visited)) and no <= 0.1 * (yes + no)
                looks[p] = True if usual else False if yes >= 3 and yes >= no else None
            return looks[p]

        ground: dict[Pos, bool] = {}
        ends: dict[Pos, bool] = {}
        done: set[Pos] = set()
        heap = [(False, 0, p, False) for p in self.visited]  # unsure?, steps from walked ground, tile, itself doubtful?
        while heap:  # first as far as sure ground goes, then on across the rest
            unsure, n, p, doubtful = heapq.heappop(heap)
            if p in done:
                continue
            done.add(p)
            if n > BESIDE:
                ground[p] = not unsure
            for d in DIRS.values():
                q = add(p, d)
                if q in done or q in self.blocked:
                    continue
                if self._ground(q) is None:
                    ends[p] = not unsure
                elif look(q):
                    heapq.heappush(heap, (unsure, n + 1, q, False))
                elif look(q) is False and not doubtful:
                    heapq.heappush(heap, (True, n + 1, q, True))
        return ground, ends

    # --- routes -----------------------------------------------------------
    def forget_exit(self, p: Pos) -> None:
        """There is no exit at tile p, and so none that was only assumed either."""
        self.exits.pop(p, None)  # on the way to it World.save may have found out already
        self.guesses.discard(p)

    def refuted(self) -> set[Pos]:
        """Exits only assumed, where we have walked on in their direction and bumped into something before OVER steps. The map keeps what we
        bumped into, so this is still known in the next game."""
        out = set()
        for t in self.guesses & set(self.exits):
            line = [add(t, DIRS[self.exits[t][0]], n) for n in range(1, OVER + 1)]
            end = next((q for q in line if q not in self.visited), None)
            if end in self.blocked:
                out.add(t)
        return out

    def _ways_out(self) -> set[Pos]:
        """Tiles that take us off the map as soon as we step on them. An exit is kept with the last tile seen before the
        picture changed: of 289 such tiles 274 were never once walked across. Where we arrived is only a guess."""
        return set(self.exits) - self.guesses - self._blinks()

    def _blinks(self) -> set[Pos]:
        """Exits that take us nowhere: on a bridge and in a gate the picture went dark, and we stood 1 to 6 steps further on, on ground
        that also leads there straight. Taken for ways off the map they shut the bridge for path, while _route went on across it,
        and travel looked for a way round in the flower beds for up to a minute, 8 times in one recording. Of 113 exits that stay on
        their map 12 are like this, on three maps. One more with walked ground in between comes out behind us, on the pond."""
        out = set()
        for p, (k, i, q) in self.exits.items():
            off = add(q, p, -1)
            if i != self.id or off[0] * DIRS[k][0] + off[1] * DIRS[k][1] <= 0:
                continue
            queue = [p]
            for x in queue:
                queue += [y for d in DIRS.values() if (y := add(x, d)) in self.visited and dist(y, q) < dist(x, q) and y not in queue]
            if q in queue:
                out.add(p)
        return out

    def path(self, start: Pos, goal: Pos, walked_only: bool = False, again: bool = False, retry: float = RETRY, known: float = 1.0) -> list[str] | None:
        """Cheapest route; tiles never stepped on cost more, tiles known to be blocked are avoided. `again`: only those
        bumped into in this walk are; the older ones may have been somebody who has left since, or an open menu.
        `retry`: what such an old one costs on top. `known`: what a step on walked ground costs, see KEEP."""
        shut = self.bumped if again else self.blocked
        if walked_only:  # else they only cost much, below: a few can be walked across after all
            shut = shut | self._ways_out() - {start, goal}
        away = self.away(self.floor) - {start}
        if walked_only:
            shut = shut | away
        if goal in shut or goal in self.busy or (walked_only and goal not in self.visited):
            return None
        unwalked = self._step_costs()
        doors: dict[Pos, float] = {}  # stepping here would leave the map, or may do so
        blinks = self._blinks()
        for p, (k, _, _) in self.exits.items():
            if p in blinks:
                continue
            t, side = add(p, DIRS[k]), DIRS["right" if k in ("up", "down") else "up"]
            for q in (add(t, side), add(t, side, -1), add(t, DIRS[k])):
                doors[q] = max(doors.get(q, 0.0), 20.0)
            doors[t] = 60.0
        doors |= dict.fromkeys(self._ways_out(), 60.0)
        for q in (start, goal):
            doors.pop(q, None)
        # Unknown ground has no end, so the search needs one. A known way may wind as much as it likes.
        limit = float("inf") if walked_only else 60 + 3 * (abs(goal[0] - start[0]) + abs(goal[1] - start[1]))
        heap = [(0.0, 0.0, start, "")]
        cost, prev = {(start, ""): 0.0}, {}
        while heap:
            _, g, p, last = heapq.heappop(heap)
            if g > cost.get((p, last), 1e9):
                continue
            if p == goal:
                out, key = [], (p, last)
                while key in prev:
                    out.append(key[1])
                    key = prev[key]
                return out[::-1]
            for k, d in DIRS.items():
                q = add(p, d)
                if q in shut or q in self.busy or (walked_only and q not in self.visited):
                    continue
                step = known if q in self.visited else (9.0 if self._dark(q) else unwalked(q))
                if q in self.blocked:
                    step += retry
                step += WALL if (q in away) != (p in away) else min(WALL, self.wall(p, q, self.storey))
                ng = g + step + (0.3 if last and k != last else 0.0) + doors.get(q, 0.0)  # fewer turns, no exits
                if ng < cost.get((q, k), 1e9) and ng <= limit * 2:
                    cost[(q, k)] = ng
                    prev[(q, k)] = (p, last)
                    h = known * dist(goal, q)
                    heapq.heappush(heap, (ng + h, ng, q, k))
        return None

    def _reach(self, start: Pos) -> list[Pos]:
        """All tiles that walked ground leads to, the nearest first."""
        found, queue, out = {start}, [start], self._ways_out() | self.away(self.floor)
        for p in queue:
            for d in DIRS.values():
                q = add(p, d)
                if q in self.visited and q not in found and q not in self.busy and q not in out and not self.wall(p, q, self.storey):
                    found.add(q)
                    queue.append(q)
        return queue

    def small_gap(self, start: Pos, goal: Pos) -> bool:
        """Is there a way that crosses GAP tiles never walked on at most, and nothing that is known to be shut?"""
        shut = self.blocked | self.busy | self._ways_out() - {goal} | self.away(self.floor)
        unknown, queue = {start: 0}, deque([start])
        while queue:
            p = queue.popleft()
            if p == goal:
                return True
            for d in DIRS.values():
                q = add(p, d)
                n = unknown[p] + (q not in self.visited)
                if q in shut or self.wall(p, q, self.storey) or n > GAP or n >= unknown.get(q, GAP + 1) or (q not in self.visited and self._dark(q)):
                    continue
                unknown[q] = n
                (queue.appendleft if q in self.visited else queue.append)(q)
        return False

    def nearest_known(self, start: Pos, goal: Pos) -> Pos:
        """Of all tiles that walked ground leads to, the one closest to the goal."""
        return min(self._reach(start), key=lambda p: dist(p, goal))  # the first of several: the shortest way

    def shut_doors(self, start: Pos, goal: Pos) -> list[tuple[Pos, str]]:
        """Where a single blocked tile parts the walked ground here from the walked ground around the goal: (tile before it,
        direction), the shortest way first. It may have been a door, and open by now."""
        if goal not in self.visited:
            return []
        there = set(self._reach(goal))
        found = [(p, k) for p in self._reach(start) for k, d in DIRS.items() if add(p, d) in self.blocked and add(p, d, 2) in there]
        return sorted(found, key=lambda x: dist(start, x[0]) + dist(x[0], goal))

    # --- persistence --------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        rgba = np.dstack([self.canvas, self.seen.astype(np.uint8) * 255])
        png, js = folder / f"{self.id:03d}.png", folder / f"{self.id:03d}.json"
        # Write beside the old file and swap, so stopping halfway cannot ruin a map.
        Image.fromarray(rgba, "RGBA").save(png.with_suffix(".tmp"), format="PNG", compress_level=1)
        os.replace(png.with_suffix(".tmp"), png)
        data = {
            "id": self.id,
            "name": self.name,
            "origin": self.origin,
            "visited": sorted(self.visited),
            "blocked": sorted(self.blocked),
            "marks": self.marks,
            "exits": [[p, k, a, q] for p, (k, a, q) in self.exits.items()],
            "several": self.several,
            "guesses": sorted(self.guesses),
            "walls": sorted(self.walls),
            "storeys": [[sorted(tiles), sorted(steps)] for tiles, steps in self.storeys],
        }
        js.with_suffix(".tmp").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(js.with_suffix(".tmp"), js)

    @classmethod
    def load(cls, path: Path) -> Area:
        d = json.loads(path.read_text(encoding="utf-8"))
        a = cls(d["id"], d["name"], {tuple(p) for p in d["visited"]}, {tuple(p) for p in d["blocked"]})
        a.marks = {k: tuple(v) for k, v in d["marks"].items()}
        a.exits = {tuple(p): (k, i, tuple(q)) for p, k, i, q in d["exits"]}
        a.several = d.get("several", False)
        a.guesses = {tuple(p) for p in d.get("guesses", [])}
        a.walls = {(tuple(p), tuple(q)) for p, q in d.get("walls", [])}
        a.storeys = [({tuple(p) for p in tiles}, {(tuple(p), tuple(q)) for p, q in steps}) for tiles, steps in d.get("storeys", [])]
        # Older maps hold some doors twice: right, and from one step further with the way back as direction. The right one
        # has walked ground behind it, the other one ground nobody has reached. If that does not tell, both stay.
        for p, (k, i, q) in list(a.exits.items()):
            t = add(p, DIRS[k])
            j, to, arrive = a.exits.get(t, ("", 0, q))
            if j and add(t, DIRS[j]) == p and to == i and dist(arrive, q) <= 4 and add(p, DIRS[k], -1) in a.visited and add(t, DIRS[k]) not in a.visited:
                a.forget_exit(t)
        # A picture going dark on some stairs was once taken for a tile up to 4 steps on, and the way back up from there for an
        # exit. Nobody walked to that tile: nothing around it is walked ground, and the right exit lies ahead, leads the opposite
        # way and comes out at the same place. Of all exits on the maps stored with 63 recordings only that one is like this: 14
        # others stand as alone but have no such partner, and the other such pairs have walked ground beside both.
        for t, (k, i, q) in list(a.exits.items()):
            if any(add(t, d) in a.visited for d in DIRS.values()):
                continue
            for n in range(2, 5):
                j, to, arrive = a.exits.get(add(t, DIRS[k], n), ("", 0, q))
                if j and add(DIRS[j], DIRS[k]) == (0, 0) and to == i and dist(arrive, q) <= 4:
                    a.forget_exit(t)
                    a.visited.discard(t)
                    break
        a.guesses &= set(a.exits)  # older maps hold some whose exit is gone: the next walk out beside one ended in an error
        rgba = np.asarray(Image.open(path.with_suffix(".png")).convert("RGBA"))
        a.canvas, a.seen, a.origin = rgba[..., :3].copy(), rgba[..., 3] > 0, tuple(d["origin"])
        a.trim()
        return a


class World:
    def __init__(self, folder: Path | None = None):
        self.folder = folder
        self.areas: dict[int, Area] = {}
        self.area: Area | None = None  # None = not on a map we know (menu, battle, new place…)
        self.pos: Pos = (0, 0)
        self.last: tuple[int, Pos] | None = None  # last place we knew
        self.map_tile_at = None  # set by map_picture when it draws the big map
        self.news = ""  # something about the maps that the player should know
        self.shut: set[tuple[int, Pos]] = set()  # exits that did not open when we last tried (area, tile)
        self.astray: set[tuple[int, Pos]] = set()  # exits whose door led somewhere else when we last went through it
        self._compared: dict[int, set[Pos]] = {}  # where we looked for the same place in other areas
        self._twins: dict[tuple[int, int, Pos], int] = {}  # (area, other area, offset) → times seen
        self._checked: set[int] = set()  # areas where separate has looked
        self._tidied: set[int] = set()  # areas where tidy_lawn has looked
        self.mended: set[int] = set()  # areas put right by _forget_doubles, to be stored together
        self.moved: dict[tuple[int, Pos], tuple[int, Pos]] = {}  # (area, tile) it took off a map → where that really is, for the saves
        self.joined: dict[int, tuple[int, Pos]] = {}  # area that is gone → where its tiles are now, until Game has read it
        if folder and folder.exists():
            for p in sorted(folder.glob("*.json")):
                if p.stem.isdigit():
                    a = Area.load(p)
                    self.areas[a.id] = a
            self._forget_rides()
            self._pull_back_exits()
            self._forget_halfway()
            for a in self.areas.values():
                self._forget_misled(a)
            self._forget_doubles()
            here =folder / "here.json"
            if here.exists():
                i, p = json.loads(here.read_text())
                self.last = self.moved.get((i, tuple(p)), (i, tuple(p))) if i in self.areas else None

    def _forget_rides(self) -> None:
        """Older maps hold the open water that a leaf once carried us across: as ground walked on, as exits, and as the place
        where an exit comes out. Travel went to such an exit and bumped into the edge of the pond for a minute. An exit that
        came out there now comes out where the tiles passed on that ride reach the shore, if they do."""
        sea = {i: {p for p in a.visited | set(a.exits) if a._at_sea(p)} for i, a in self.areas.items()}
        for a in self.areas.values():
            for p, (k, i, q) in list(a.exits.items()):
                queue = [q] if q in sea.get(i, ()) else []
                for x in queue:
                    if x not in sea[i]:
                        a.exits[p] = (k, i, x)
                        break
                    queue += [y for d in DIRS.values() if (y := add(x, d)) in self.areas[i].visited and y not in queue]
        for i, tiles in sea.items():
            a = self.areas[i]
            a.visited -= tiles
            a.guesses -= tiles
            a.exits = {p: e for p, e in a.exits.items() if p not in tiles}

    def _pull_back_exits(self) -> None:
        """A picture going dark on some stairs was once taken for a tile 3 steps on, and the exit kept there, where no walked
        way leads. It belongs to the last tile walked before it, and so does the place where the way back comes out. Of 1220
        exits on the maps stored with 64 recordings only that one is like this: walked through, nothing walked around it, and
        walked ground 2 to 4 steps behind. Those only assumed stand where we arrived, and that was seen. Where a leaf rests
        an exit stands alone as well once _forget_rides has been there, with the water of the pond in between."""
        for a in self.areas.values():
            for t, (k, i, q) in list(a.exits.items()):
                if t in a.guesses or t not in a.visited or any(add(t, d) in a.visited for d in DIRS.values()):
                    continue
                n = next((n for n in range(2, 5) if add(t, DIRS[k], -n) in a.visited), 0)
                p = add(t, DIRS[k], -n)
                if not n or p in a.exits or any(a._at_sea(add(t, DIRS[k], -j)) for j in range(1, n)):
                    continue
                a.forget_exit(t)
                a.visited.discard(t)
                a.exits[p] = (k, i, q)
                for b in self.areas.values():
                    b.exits = {at: (j, to, p if (to, x) == (a.id, t) else x) for at, (j, to, x) in b.exits.items()}

    def _forget_halfway(self) -> None:
        """On some stairs in an inn the game walks us up by itself. A picture from halfway was once taken for the place they lead to,
        and as travel turned round there, for the way down as well. No walked way leads on from that tile, so travel ran into
        walls on both floors. The right way down begins a few steps on, in the same direction and to the same place: there we
        come up. On the maps stored with 65 recordings only that one is like this: the two begin 3 steps apart and end 4 apart."""
        for a in self.areas.values():
            for t, (k, i, q) in list(a.exits.items()):
                led = any((to, at) == (a.id, t) for b in self.areas.values() for _, to, at in b.exits.values())
                if not led or any(add(t, d) in a.visited for d in DIRS.values()):
                    continue
                same = (p for p, (j, to, at) in a.exits.items() if p != t and (j, to) == (k, i) and dist(p, t) <= 5 and dist(at, q) <= 5)
                p = next((p for p in same if p in a.visited), None)
                if p is None:
                    continue
                a.forget_exit(t)
                a.visited.discard(t)
                for b in self.areas.values():
                    b.exits = {at: (j, to, p if (to, x) == (a.id, t) else x) for at, (j, to, x) in b.exits.items()}

    def _forget_misled(self, a: Area) -> None:
        """A story walked the hero on into a room before we first saw where he stood, and the way back was assumed there, in the direction
        he had come from last. The real one has been walked since: opposite to the way in, and out at the same door. Of 362
        assumed exits on the maps stored with 69 recordings only two are like this, coming out 2 and 3 steps from the real one, and
        both times we had walked on over the tile where the exit should be. Two doors of one gate tower, 4 steps apart outside, are
        both real: there the assumed one is opposite to the way in as well."""
        for t in a.guesses & set(a.exits):
            k, i, q = a.exits[t]
            way_in = self.areas[i].exits.get(q) if i in self.areas and i != a.id else None
            if not way_in or way_in[1] != a.id or add(DIRS[way_in[0]], DIRS[k]) == (0, 0):
                continue
            walked = (e for p, e in a.exits.items() if p not in a.guesses)
            if any(to == i and dist(at, q) <= 4 and add(DIRS[way_in[0]], DIRS[j]) == (0, 0) for j, to, at in walked):
                a.forget_exit(t)

    def _forget_walked_over(self, a: Area) -> None:
        """A way back was assumed where we arrived, and we have walked OVER steps on from there in its direction: there is no exit.
        One within the same map stays: a bridge where the picture goes dark is walked ground on both sides."""
        for t in a.guesses & set(a.exits):
            k, i, _ = a.exits[t]
            line = [add(t, DIRS[k], n) for n in range(OVER + 1)]
            if i != a.id and a.visited.issuperset(line[1:]) and not a.walls.intersection(zip(line, line[1:])):
                a.forget_exit(t)

    def _forget_doubles(self) -> None:
        """A bridge was once taken for another that looks the same, and the whole town behind it drawn a second time, beside itself on
        its own map, until a step led "out" of the second drawing into the first. Such an exit is known by what lies around it: the same
        picture as around the place it leads to. What is on the second drawing belongs to the first."""
        for a in list(self.areas.values()):
            for t, (_, i, q) in list(a.exits.items()):
                if i != a.id or t not in a.exits or t not in a.visited or q not in a.visited or not (off := a.double(t, q)):
                    continue
                tiles = {p for p in a.visited - {(0, 0)} if a.match(a.view(p), add(p, off)) >= KNOWN_AREA}
                queue = [t]  # near the exit both drawings are on screen
                for p in queue:
                    queue += [x for d in DIRS.values() if (x := add(p, d)) in a.visited - tiles and x not in queue]
                if (0, 0) in queue or q in queue or q in tiles:
                    continue
                tiles |= set(queue)
                here, rest = np.array(sorted(tiles)), np.array(sorted(a.visited - tiles))

                def moved(p: Pos) -> Pos:
                    return add(p, off) if abs(here - p).sum(1).min() < abs(rest - p).sum(1).min() else p  # noqa: B023 (used at once)

                for b in self.areas.values():
                    self._forget_bridge(a, b, tiles, off)
                a.exits = {p: e for p, e in a.exits.items() if p not in tiles and not (e[1] == a.id and e[2] in tiles)}
                a.guesses &= set(a.exits)
                self.mended.add(a.id)
                self.moved |= {(a.id, p): (a.id, add(p, off)) for p in tiles}
                for b in self.areas.values():
                    if any(j == a.id and x in tiles for _, j, x in b.exits.values()):
                        b.exits = {p: (k, j, add(x, off) if j == a.id and x in tiles else x) for p, (k, j, x) in b.exits.items()}
                        self.mended.add(b.id)
                a.erase(tiles)
                a.forget_floors()
                a.visited |= {add(p, off) for p in tiles}
                a.blocked = {moved(p) for p in a.blocked} - a.visited
                a.walls = {(moved(p), moved(x)) for p, x in a.walls}
                a.marks = {n: moved(p) for n, p in a.marks.items()}

    def _forget_bridge(self, a: Area, b: Area, tiles: set[Pos], off: Pos) -> None:
        """Exits from b to the second drawing on a, see above, that begin in a picture like the one they lead to: no exits, but steps
        on the bridge that was taken for another, and so was all that was walked between two of them."""
        into = {} if a is b else {p: add(x, off) for p, (_, i, x) in b.exits.items() if i == a.id and x in tiles}
        # 0.93 and 0.79 from the bridge, where nothing but the posts was to be seen. From inside a house 0.2 at most.
        looks = {p: a.locate(b.view(p), _around({x}, 9)) for p, x in into.items()}
        false = {p: at for p, (q, at) in looks.items() if at and q >= SAME_PLACE}
        for p, at in false.items():
            b.forget_exit(p)
            line = {x for x in b.visited for y in false if dist(p, x) + dist(x, y) == dist(p, y) and 0 in add(p, y, -1)} - {(0, 0)}
            for n in [n for n, x in b.marks.items() if x in line]:
                x = b.marks.pop(n)
                a.marks.setdefault(n, add(at, add(x, p, -1)))
            for x in sorted(line, key=lambda x: dist(x, p)):
                self.moved.setdefault((b.id, x), (a.id, add(at, add(x, p, -1))))
            b.erase(line)
            self.mended.add(b.id)

    def save(self, *others: Area) -> None:
        """Save the area we are in, and any others that changed. Every walk ends here, so this is where an assumed exit is given up,
        and one on an older map as soon as we get there."""
        if self.area:
            self._forget_walked_over(self.area)
        if self.folder and self.area:
            others = (*others, *(self.areas[i] for i in self.mended if i in self.areas))
            self.mended.clear()
            for a in {a.id: a for a in (self.area, *others)}.values():
                a.save(self.folder)
            (self.folder / "here.json").write_text(json.dumps([self.area.id, self.pos]))

    # --- where am I -------------------------------------------------------
    def stand(self, area: Area, p: Pos, frame: np.ndarray, q: float = 1.0, paint: bool = True) -> None:
        if self.last and self.last[0] != area.id and self.last[0] in self.areas:
            self.areas[self.last[0]].trim()
        area.tread(self.last[1] if self.last and self.last[0] == area.id else None, p, self.area is not area)
        self.area, self.pos, self.last = area, p, (area.id, p)
        area.visited.add(p)
        area.blocked.discard(p)
        area.bumped.discard(p)
        if paint:
            area.paint(frame, p, q)

    def lost(self) -> None:
        self.area = None

    def _likely(self, frame: np.ndarray, areas: list[Area]) -> list[Area]:
        """The maps that could show this frame: those that hold most of its small patterns. Most places are built from
        other pieces, and comparing the frame with every step of every map takes seconds once there are hundreds."""
        if len(areas) <= LIKELY:
            return areas
        here = _patterns(frame[::4], _mask[::4])
        return sorted(areas, key=lambda a: -int(a.patterns()[here].sum()))[:LIKELY]

    def recognise(self, frame: np.ndarray, near: bool = False) -> bool:
        """Is this a place we have been to? Where we just were, or where the exit there leads, needs less proof than
        anywhere else: caves are built from the same few pieces, and a wrong guess spoils two maps. The rest of the same
        map is no better: a cave next door fitted it by 0.93, 10 steps from the exit. `near`: do not look anywhere else."""
        likely: dict[int, set[Pos]] = {}
        if self.last and self.last[0] in self.areas:
            i, p = self.last
            likely[i] = {p}
            for at, (_, to, arrive) in self.areas[i].exits.items():
                if abs(at[0] - p[0]) + abs(at[1] - p[1]) <= 3 and to in self.areas:
                    likely.setdefault(to, set()).add(arrive)
        found = [(*self.areas[i].locate(frame, _around(ps, 4)), i) for i, ps in likely.items()]
        q, p, i = max(found, key=lambda x: x[0], default=(0.0, None, 0))
        here = p is not None and self.last and i == self.last[0] and p in _around({self.last[1]}, 1)
        if q < (NOT_MOVED if here else KNOWN_AREA):
            if near:
                return False
            anywhere = self._likely(frame, [a for a in self.areas.values() if a.visited])
            found = [(*a.locate(frame, _around(a.visited, 9)), a) for a in anywhere]
            for k, (q, p, a) in enumerate(found):
                if q >= SURELY_KNOWN and not a.stands_out(frame, p, q):  # plain water fits everywhere
                    found[k] = (*a.locate(frame, _around(a.visited, 9), only_here=True), a)
            q, p, i = max(((q, p, a.id) for q, p, a in found), key=lambda x: x[0], default=(0.0, None, 0))
            if q < SURELY_KNOWN:
                return False
        assert p is not None
        self.stand(self.areas[i], p, frame, q)
        return True

    def came_through(self, frame: np.ndarray, before: np.ndarray | None = None) -> bool:
        """Is this where an exit beside the last place we knew leads, and not that last place itself? `before`: an earlier picture
        that has to show the same tile."""
        if not self.last or self.last[0] not in self.areas:
            return False
        i, p = self.last
        for at, (_, to, arrive) in self.areas[i].exits.items():
            if dist(at, p) <= 3 and to in self.areas:
                q, here = self.areas[to].locate(frame, _around({arrive}, 4))
                if q >= KNOWN_AREA and here is not None and (to != i or dist(here, p) > 4):
                    if before is None or self.areas[to].match(before, here) >= KNOWN_AREA:
                        return True
        return False

    def new_area(self, frame: np.ndarray) -> Area:
        a = Area(max(self.areas, default=0) + 1)
        self.areas[a.id] = a
        self.stand(a, (0, 0), frame)
        return a

    # --- one place, two maps --------------------------------------------------
    def rejoin(self, frame: np.ndarray) -> None:
        """Entering a known place from an unknown side starts a second map of it. Once the two overlap, join them."""
        a = self.area
        assert a
        done = self._compared.setdefault(a.id, set())
        if any(abs(self.pos[0] - p[0]) + abs(self.pos[1] - p[1]) < 5 for p in done):
            return
        done.add(self.pos)
        for b in self._likely(frame, [b for b in self.areas.values() if b is not a]):
            q, p = b.locate(frame, _around(b.visited, 9))
            # A monster drawn on one of the maps left only 0.86. Many places that merely look alike fit that well, but _alike
            # turned down every one of them.
            if p is None or q < KNOWN_AREA or not b.stands_out(frame, p, q):  # plain water fits everywhere
                continue
            old, new, off = (b, a, add(p, self.pos, -1)) if b.id < a.id else (a, b, add(self.pos, p, -1))
            key = (new.id, old.id, off)
            self._twins[key] = self._twins.get(key, 0) + 1
            if self._twins[key] >= 2 and self._alike(new, old, off):
                self.merge(new, old, off)
                return

    @staticmethod
    def _overlap(new: Area, old: Area, off: Pos):
        """Pixels of `new` and where they fall on `old`, if tile p of new is tile p + off of old."""
        for p in tuple(new.visited):
            old._fit(add(p, off))
        dx, dy = to_px(off)
        ys, xs = np.nonzero(new.seen)
        y, x = ys + old.origin[1] - new.origin[1] + dy, xs + old.origin[0] - new.origin[0] + dx
        ok = (y >= 0) & (x >= 0) & (y < old.seen.shape[0]) & (x < old.seen.shape[1])
        return ys[ok], xs[ok], y[ok], x[ok]

    def _alike(self, new: Area, old: Area, off: Pos) -> bool:
        ys, xs, y, x = self._overlap(new, old, off)
        a, b = new.canvas[ys, xs].astype(np.int16), old.canvas[y, x].astype(np.int16)
        lit = old.seen[y, x] & (np.maximum(a, b).max(1) > DARK)
        if lit.sum() <= 25_000:
            return False
        q = (np.abs(a - b).max(1) <= 14)[lit].mean()
        if not 0.25 <= q <= 0.8:
            return bool(q > 0.8)
        # A rippling place: the maps were painted at different moments, so every short piece of a row slides by itself.
        piece = np.unique(ys * 4096 + xs // 64, return_inverse=True)[1]
        n, same = [], []
        for d in range(-RIPPLE, RIPPLE + 1):
            at = np.clip(x + d, 0, old.seen.shape[1] - 1)
            b = old.canvas[y, at].astype(np.int16)
            ok = old.seen[y, at] & (np.maximum(a, b).max(1) > DARK)
            n.append(np.bincount(piece, ok))
            same.append(np.bincount(piece, ok & (np.abs(a - b).max(1) <= 14)))
        slid = _best_slide(np.array(n), np.array(same))
        return bool(slid > 0.75 and 1 - slid < 0.7 * (1 - q))  # caves that only look alike gain next to nothing

    def merge(self, new: Area, old: Area, off: Pos) -> None:
        """Move everything known about `new` into `old`; tile p of new is tile p + off of old."""
        ys, xs, y, x = self._overlap(new, old, off)
        unseen = ~old.seen[y, x]  # what the old map shows stays: the new one may have been drawn from a rippling picture
        old.canvas[y[unseen], x[unseen]], old.seen[y, x] = new.canvas[ys[unseen], xs[unseen]], True
        old._patterns = None
        old.visited |= {add(p, off) for p in new.visited}
        old.blocked = (old.blocked | {add(p, off) for p in new.blocked}) - old.visited
        old.marks.update({n: add(p, off) for n, p in new.marks.items()})
        old.exits.update({add(p, off): e for p, e in new.exits.items()})
        old.several |= new.several
        old.guesses |= {add(p, off) for p in new.guesses}
        old.walls |= {(add(p, off), add(q, off)) for p, q in new.walls}
        old.storeys += [({add(p, off) for p in tiles}, {(add(p, off), add(q, off)) for p, q in steps}) for tiles, steps in new.storeys]
        if not old.name:
            old.name = new.name
        elif new.name and old.name not in new.name:  # notes and travel_to may still use it
            old.marks.setdefault(new.name, add((0, 0), off))
        del self.areas[new.id]
        changed = [old]
        for a in self.areas.values():
            for p, (k, i, q) in list(a.exits.items()):
                if i == new.id:
                    a.exits[p] = (k, old.id, add(q, off))
                    a.several = False  # the two places its door led to may have been these two
                    changed.append(a)
        same = [(p, q) for p, (_, i, q) in old.exits.items() if i == old.id]
        for p, q in [(p, q) for p, q in same if dist(p, q) <= 3 or len(old.path(p, q, walked_only=True) or ()) == dist(p, q)]:
            old.forget_exit(p)  # no exit at all, plain ground leads there: we had only failed to recognise where we stood
        if self.area is new:
            self.area, self.pos = old, add(self.pos, off)
            old.tread(None, self.pos, True)
        if self.last and self.last[0] == new.id:
            self.last = (old.id, add(self.last[1], off))
        self.joined[new.id] = (old.id, off)
        self._twins = {k: n for k, n in self._twins.items() if new.id not in k[:2]}
        self.shut.clear()
        self.astray.clear()
        self.map_tile_at = None  # the big map the player last looked at may be the one that is gone
        self.news = f"程序发现{new.label}和{old.label}是同一个地方，两张图已合并成{old.label}，格子坐标和标记都换算好了。"
        self.save(*changed)
        if self.folder:
            for ext in ("json", "png"):
                (self.folder / f"{new.id:03d}.{ext}").unlink(missing_ok=True)

    def separate(self) -> tuple[int, set[Pos], int] | None:
        """If the map we are on shows two places, give the second one a map of its own. All tiles keep their numbers. Returns
        (area, tiles that have left it, area where they are now)."""
        a = self.area
        if not a or a.id in self._checked:
            return None
        self._checked.add(a.id)
        if not (tiles := a.apart()):
            return None
        rest = np.array(sorted(a.visited - tiles))
        there = np.array(sorted(tiles))

        def moves(p: Pos) -> bool:
            return bool(abs(there - p).sum(1).min() < abs(rest - p).sum(1).min())

        def part(ps: set) -> set:
            return {p for p in ps if moves(p)}

        a.forget_floors()
        b = Area(max(self.areas) + 1, "", tiles, part(a.blocked), several=a.several, guesses=part(a.guesses))
        self.areas[b.id] = b
        b.marks = {n: p for n, p in a.marks.items() if moves(p)}
        b.exits = {p: e for p, e in a.exits.items() if moves(p)}
        b.walls = {(p, q) for p, q in a.walls if moves(p)}
        b.origin, b.seen = a.origin, a.seen & a.views(tiles)
        b.canvas = a.canvas * b.seen[..., None]
        a.visited = a.visited - tiles
        a.blocked, a.guesses, a.walls = a.blocked - b.blocked, a.guesses - b.guesses, a.walls - b.walls
        a.marks = {n: p for n, p in a.marks.items() if n not in b.marks}
        a.exits = {p: e for p, e in a.exits.items() if p not in b.exits}
        a.seen = a.seen & ~(b.seen & ~a.views(a.visited))
        a.canvas = a.canvas * a.seen[..., None]
        a._patterns = None
        a._doubts.clear()
        changed = [a, b]
        for c in self.areas.values():
            for p, (k, i, q) in list(c.exits.items()):
                if i == a.id and moves(q):
                    c.exits[p] = (k, b.id, q)
                    changed.append(c)
        if moves(self.pos):
            self.area, self.last = b, (b.id, self.pos)
        self._twins.clear()
        self.shut.clear()
        self.astray.clear()
        self.map_tile_at = None  # the big map the player last looked at showed both
        self.news = f"程序发现{a.label}的图上其实是两处地方，已拆成两个区域：{a.label}和新的{b.label}（还没有名字）。格子坐标没有变，标记和出口跟着各自的地方走。"
        self.save(*changed)
        return a.id, tiles, b.id

    def tidy_lawn(self) -> None:
        """Take off the map we are on what was noted where all the ground looks the same. Not while we stand there ourselves."""
        a = self.area
        if not a or a.id in self._tidied or self.news:  # one piece of news at a time
            return
        tiles = a.lost_out_there()
        if self.pos in tiles:
            return
        self._tidied.add(a.id)
        if tiles:
            n = a.forget_tiles(tiles)
            a.tread(None, self.pos, True)
            self.news = f"程序从{a.label}的图上去掉了 {len(tiles)} 个走过的格子和 {n} 处障碍：那里满屏都是一样的地面，以前记的位置不准。别的格子坐标没有变。"
            self.save()

    # --- longer routes ------------------------------------------------------
    def connect(self, i: int, p: Pos, k: str, to: int, q: Pos) -> None:
        """Walking off area i at tile p in direction k leads to tile q of area `to`."""
        a = self.areas[i]
        for at, (key, j, arrive) in a.exits.items():
            if key == k and dist(at, p) <= 3 and (j != to or dist(arrive, q) > 12):
                a.several = True
        a.exits[p] = (k, to, q)
        a.guesses.discard(p)
        # The guess was made where we had arrived. If the way back began one step further, that is the same way.
        if (before := add(p, DIRS[k], -1)) in a.guesses and a.exits[before][:2] == (k, to):
            a.forget_exit(before)

    def went(self, i: int, p: Pos) -> None:
        """We have just walked out of area i at tile p. The same door may be known from a tile before or after p as well,
        and have led to another place then (the same house ten years ago). That exit stays, for the door may change back,
        but as long as this one is the truth travel must not count on it."""
        a = self.areas[i]
        k, to, _ = a.exits[p]
        self.shut.discard((i, p))
        self.astray.discard((i, p))
        for n in (-3, -2, -1, 1, 2, 3):  # travel walks 4 steps from the tile of an exit at most
            at = add(p, DIRS[k], n)
            if at in a.exits and a.exits[at][0] == k:
                (self.astray.discard if a.exits[at][1] == to else self.astray.add)((i, at))
        self._forget_misled(a)

    def find_place(self, name: str) -> tuple[Area, Pos | None] | None:
        """A mark by name, or an area by name or #id."""
        key = name.strip().strip("「」")
        order = sorted(self.areas.values(), key=lambda a: a is not self.area)
        for a in order:
            if key in a.marks:
                return a, a.marks[key]
        for a in order:
            if key and key in (a.name, f"#{a.id}", str(a.id), a.label):
                return a, None
        return None

    def route(self, goal: int, tile: Pos | None = None) -> list[Pos] | None:
        """Exit tiles to take, first one first, to get to an area or to a tile in it. Follows ground walked before,
        so stairs and ferries within one area count as exits too. [] = just walk there."""
        # Ground we have walked beats guessing, even through an exit that did not open the last time.
        wrong = {(i, p) for i, p in self.shut if i in self.areas and p in self.areas[i].guesses}
        shut, wrong = self.shut | self.astray, wrong | self.astray
        tries = [(self._route, shut), (self._route, wrong), (self._area_route, shut), (self._area_route, self.astray), (self._area_route, set())]
        if any(a.floors for a in self.areas.values()):  # what we know about them may be wrong
            tries[2:2] = [(self._any_floor, shut), (self._any_floor, wrong)]
        # A refuted one may still be a door that was shut then, so it is only put off, not forgotten: as soon as nothing but gaps in the
        # walked ground would be left without it, it counts as before.
        if refuted := {(i, p) for i, a in self.areas.items() for p in a.refuted()}:
            tries[:0] = [(self._route, shut | refuted), (self._route, wrong | refuted)]
        for find, shut in tries:
            if (way := find(goal, tile, shut)) is not None:
                here = self.area
                if way and here and here.id == goal and tile in here.visited and self._shared(way) and here.small_gap(self.pos, tile):
                    return []
                return way
        return None

    def _shared(self, way: list[Pos]) -> bool:
        """Does this way lead through another area whose map is shared by places that look the same?"""
        assert self.area
        i = self.area.id
        for p in way:
            i = self.areas[i].exits[p][1]
            if i != self.area.id and self.areas[i].several:
                return True
        return False

    def _any_floor(self, goal: int, tile: Pos | None, shut: set) -> list[Pos] | None:
        return self._route(goal, tile, shut, False)

    def _route(self, goal: int, tile: Pos | None, shut: set, floors: bool = True) -> list[Pos] | None:
        """`floors`: change from one floor to another only through exits."""
        assert self.area
        target = self.areas[goal]
        if tile is not None and tile not in target.visited:
            tile = min(target.visited, key=lambda p: abs(p[0] - tile[0]) + abs(p[1] - tile[1]))
        away: dict[tuple[int, int], set[Pos]] = {}
        start = (self.area.id, self.pos, self.area.floor if floors else 0, self.area.storey, ())
        cost, prev, heap = {start: 0}, {}, [(0, start)]
        while heap:
            g, at = heapq.heappop(heap)
            if g > cost[at]:
                continue
            i, p, on, storey, left = at  # left: (area, storey, tile) we went out from last, if there is something to know about that storey
            if i == goal and tile in (None, p):
                out = []
                while at in prev:
                    at, took_exit = prev[at]
                    if took_exit:
                        out.append(at[1])
                return out[::-1]
            a = self.areas[i]
            if (i, on) not in away:
                away[i, on] = a.away(on) if floors else set()
            steps = [((i, q, on, storey, left), 1 + a.wall(p, q, storey), False) for d in DIRS.values() if (q := add(p, d)) in a.visited and q not in away[i, on]]
            if p in a.exits and a.exits[p][1] in self.areas and (i, p) not in shut:
                _, j, q = a.exits[p]
                # Towers that look the same inside share a map: going in at one and out at another is no short cut.
                b = self.areas[j]
                # Out of a door and in again we are on the same floor as before.
                again = left and left[0] == j and dist(left[2], q) <= 4
                to = (j, q, b.floor_at(q) if floors else 0, left[1] if again else b.storey_at(q), (i, storey, p) if storey >= 0 and j != i else ())
                steps.append((to, 500 if a.several else 5, True))
            for to, c, took_exit in steps:
                if g + c < cost.get(to, 1 << 30):
                    cost[to], prev[to] = g + c, (at, took_exit)
                    heapq.heappush(heap, (g + c, to))
        return None

    def _area_route(self, goal: int, _tile: Pos | None, shut: set) -> list[Pos] | None:
        """The same when the walked ground has gaps: only which area leads to which."""
        assert self.area
        queue, prev = [self.area.id], {self.area.id: None}
        for i in queue:
            if i == goal:
                out = []
                while prev[i] is not None:
                    i, tile = prev[i]
                    out.append(tile)
                return out[::-1]
            for tile, (_, j, _) in self.areas[i].exits.items():
                if j not in prev and j in self.areas and (i, tile) not in shut:
                    prev[j] = (i, tile)
                    queue.append(j)
        return None

    # --- text and pictures ----------------------------------------------------
    def _leads_to(self, i: int, q: Pos) -> str:
        """Where an exit leads. Within this area its name says nothing (four holes in two trees all read the same):
        give the tile we come out on."""
        return f"本区域 {q}" if self.area and i == self.area.id else self.areas[i].label

    def describe(self) -> str:
        a = self.area
        if not a:
            return "位置：不在认识的地图上。"
        lines = [f"区域{a.label}，格子 {self.pos}，这里走过 {len(a.visited)} 格。"]
        st = []
        for k, d in DIRS.items():
            q = add(self.pos, d)
            st.append(f"{k}={'挡住' if q in a.blocked else '走过' if q in a.visited else '未知'}")
        lines.append("旁边的格子：" + " ".join(st))
        if self.news:
            lines.append(self.news)
            self.news = ""
        if a.exits:
            lines.append("已知出口：" + "；".join(f"{p} {k} → {self._leads_to(i, q)}" for p, (k, i, q) in a.exits.items() if i in self.areas))
        if a.marks:
            lines.append("标记：" + "；".join(f"{n} {p}" for n, p in a.marks.items()))
        return "\n".join(lines)

    def overlay(self, img: Image.Image) -> Image.Image:
        """On the game picture: walked tiles (green), blocked tiles (red ×), marks and exits."""
        a = self.area
        if not a:
            return img
        d, f = ImageDraw.Draw(img), font(15)

        def xy(p: Pos):
            x, y = on_screen((p[0] - self.pos[0], p[1] - self.pos[1]))
            return (x, y) if 0 <= x < OUT_W and 0 <= y < OUT_H else None

        for p in a.visited:
            if (c := xy(p)) and p != self.pos:
                d.ellipse([c[0] - 3, c[1] - 3, c[0] + 3, c[1] + 3], fill=(90, 230, 90))
        for p in a.blocked:
            if c := xy(p):
                d.line([c[0] - 6, c[1] - 4, c[0] + 6, c[1] + 4], fill=(255, 60, 60), width=2)
                d.line([c[0] - 6, c[1] + 4, c[0] + 6, c[1] - 4], fill=(255, 60, 60), width=2)
        items = [(p, "→" + self._leads_to(i, q), (120, 220, 255)) for p, (_, i, q) in a.exits.items() if i in self.areas]
        items += [(p, n, (255, 200, 255)) for n, p in a.marks.items()]
        _labels(d, f, [(c, text, col) for p, text, col in items if (c := xy(p))], img.size)
        x, y = on_screen((0, 0))
        d.polygon([(x - 14, y), (x, y - 8), (x + 14, y), (x, y + 8)], outline=(255, 220, 0))
        return img

    def map_picture(self, size: tuple[int, int], labels: bool = True) -> Image.Image:
        """The stitched picture of the whole area seen so far."""
        a = self.area
        if not a:
            return Image.new("RGB", size, (24, 24, 24))
        ys, xs = np.nonzero(a.seen.any(1))[0], np.nonzero(a.seen.any(0))[0]
        x0, y0, x1, y1 = xs[0], ys[0], xs[-1] + 1, ys[-1] + 1
        s = min(size[0] / (x1 - x0), size[1] / ((y1 - y0) * 1.2), 2.0)
        img = Image.fromarray(a.canvas[y0:y1, x0:x1]).resize((max(1, int((x1 - x0) * s)), max(1, int((y1 - y0) * s * 1.2))))
        img = img.point(lambda v: int(v * 0.75))
        d, f = ImageDraw.Draw(img), font(14)

        def xy(p: Pos):
            cx, cy = a._corner(p)
            return (cx + FEET[0] - x0) * s, (cy + FEET[1] - y0) * s * 1.2

        r = max(1.0, 2.2 * s)
        ground, ends = a.untried() if labels else ({}, {})
        tint = Image.new("L", img.size)
        for certain, colour in ((False, UNSURE), (True, UNTRIED)):
            tint.paste(0, (0, 0, *img.size))
            fill = ImageDraw.Draw(tint)
            for p in (p for p, sure in ground.items() if sure == certain):
                x, y = xy(p)
                fill.polygon([(x - 16 * s, y), (x, y - 9.6 * s), (x + 16 * s, y), (x, y + 9.6 * s)], fill=110)
            img.paste(colour, mask=tint)
        for p in a.visited:
            x, y = xy(p)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(90, 230, 90))
        for p in a.blocked:
            x, y = xy(p)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 60, 60))
        for p, sure in sorted(ends.items(), key=lambda e: e[1]):
            x, y = xy(p)
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=ENDS if sure else UNSURE)
        if labels:
            for p, (_, i, q) in a.exits.items():
                if i == a.id:  # in here and out there, both on this picture: join the two, with a ring where we come out
                    (x, y), end = xy(q), (120, 220, 255)
                    d.line([*xy(p), x, y], fill=end, width=2)
                    d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=end, width=2)
        x, y = xy(self.pos)
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 220, 0), outline=(0, 0, 0))
        out = Image.new("RGB", size, (24, 24, 24))
        left, top = (size[0] - img.width) // 2, (size[1] - img.height) // 2
        out.paste(img, (left, top))
        if labels:
            hero = (x + left - 5, y + top - 5, x + left + 5, y + top + 5)
            items = [(p, "→" + self._leads_to(i, q), (120, 220, 255)) for p, (_, i, q) in a.exits.items() if i in self.areas]
            items += [(p, f"{n}{p}", (255, 200, 255)) for n, p in a.marks.items()]
            spots = [((xy(p)[0] + left, xy(p)[1] + top), text, col) for p, text, col in items]
            _labels(ImageDraw.Draw(out), f, spots, size, [hero])

        origin = a.origin  # it moves when the map grows

        def tile(x: float, y: float) -> Pos | None:
            """Inverse of xy, for points picked on this picture. None: we are in another area now."""
            if self.area is not a:
                return None
            cx, cy = (x - left) / s + x0 - FEET[0] - origin[0], (y - top) / (s * 1.2) + y0 - FEET[1] - origin[1]
            return round((cx / 16 - cy / 8) / 2), round((cx / 16 + cy / 8) / 2)

        if labels:  # not for the small map beside every game picture: points are picked on the last big one
            self.map_tile_at = tile
        return out


def _labels(d: ImageDraw.ImageDraw, f, items: list, size: tuple[int, int], taken=()) -> list[tuple]:
    """Write a text beside every point: items are (point, text, colour). A text that would run over another one, over a
    box in `taken` or out of the picture moves aside, and a thin grey line leads to its point. Returns the boxes."""
    boxes, put = list(taken), []
    for (x, y), text, colour in sorted(items, key=lambda item: item[0][1]):
        l, t, r, b = d.textbbox((0, 0), text, font=f, stroke_width=2)
        w, h = r - l, b - t
        spots = []
        for dy in range(0, size[1], 4):
            for down in (dy, -dy):
                for x0, extra in ((x + 4, 0), (x - 4 - w, 6)):  # right of the point if both sides are as good
                    x1, y1 = max(0, min(x0, size[0] - w)), max(0, min(y - h / 2 + down, size[1] - h))
                    spots.append((abs(x1 - x0) + dy + extra, len(spots), (x1, y1, x1 + w, y1 + h)))
        spots.sort()
        free = (s for _, _, s in spots if not any(s[0] < o[2] and o[0] < s[2] and s[1] < o[3] and o[1] < s[3] for o in boxes))
        box = next(free, spots[0][2])
        boxes.append(box)
        put.append((box, (box[0] - l, box[1] - t), text, colour))
        near = max(box[0], min(x, box[2])), max(box[1], min(y, box[3]))
        if abs(near[0] - x) + abs(near[1] - y) > 6:  # 4 when it stands right beside its point
            d.line([x, y, *near], fill=(190, 190, 190), width=1)
    for _, at, text, colour in put:
        d.text(at, text, font=f, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return [box for box, *_ in put]


def _best_slide(n: np.ndarray, same: np.ndarray) -> float:
    """Share of equal pixels if every row (second axis) slides to where it fits best (first axis: from -RIPPLE)."""
    fit = np.where(n >= 5, same / np.maximum(n, 1), 0.0) - 0.001 * abs(np.arange(len(n)) - RIPPLE)[:, None]
    best, row = fit.argmax(0), np.arange(n.shape[1])
    return float(same[best, row].sum() / max(1, n[best, row].sum()))


def _go_on(slides: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill in the rows of new ground at the edge. Waves repeat, so a row moves like the one a wave length away. Going by
    the row next to it instead would shift the map a little more with every step."""
    out, rows = slides.copy(), np.arange(len(slides))
    for lag in range(8, len(slides) // 2):
        both = known[lag:] & known[:-lag]
        if both.sum() >= 40 and abs(slides[lag:] - slides[:-lag])[both].mean() < 0.25 and np.ptp(slides[known]) > 0:
            rows = rows % lag  # rows with the same number move alike
            break
    at = np.nonzero(known)[0]
    for y in np.nonzero(~known)[0]:
        alike = at[rows[at] == rows[y]]
        pick = alike if len(alike) else at
        out[y] = slides[pick[abs(pick - y).argmin()]]
    return out


def _patterns(px: np.ndarray, known: np.ndarray) -> np.ndarray:
    """The small patterns in a picture, each as a number: four pixels of a row, three apart, in coarse colours."""
    c, known = (px >> 4).astype(np.uint32), known & (px.max(2) > DARK)
    c = (c[..., 0] << 8) | (c[..., 1] << 4) | c[..., 2]
    n = c.shape[1] - 9
    h, ok = np.zeros((len(c), n), np.uint32), np.ones((len(c), n), bool)
    for i in (0, 3, 6, 9):
        h = ((h ^ (h >> np.uint32(15))) + c[:, i : i + n]) * np.uint32(2654435761)
        ok &= known[:, i : i + n]
    return (h >> np.uint32(32 - PATTERN_BITS))[ok]


def _plain(frame: np.ndarray, d: Pos, n: int = 0) -> float:
    """How well does the part of a picture that is still on screen n steps on in direction d fit itself one step aside? The lower one
    of both axes: along the edge of a street every step looks alike, but not across it."""
    dx, dy = (n * v for v in to_px(d))
    part = np.s_[max(0, dy) : H + min(0, dy), max(0, dx) : W + min(0, dx)]
    f, mask, out = frame[part], _mask[part], []
    for a, b in ((np.s_[8::4, :-16:4], np.s_[:-8:4, 16::4]), (np.s_[:-8:4, :-16:4], np.s_[8::4, 16::4])):
        p, q = f[a].astype(np.int16), f[b].astype(np.int16)
        ok = mask[a] & mask[b] & (np.maximum(p, q).max(2) > DARK)
        if ok.sum() < 350:
            return 0.0
        out.append(float((np.abs(p - q).max(2) <= 14)[ok].mean()))
    return min(out)


def blind_ahead(frame: np.ndarray, d: Pos) -> bool:
    """Would the picture soon no longer show where we are, if we walk on in direction d?"""
    here = _plain(frame, d)
    return PLAIN <= here < ALL_PLAIN and _plain(frame, d, 3) > here


def _around(ps: set[Pos], n: int) -> set[Pos]:
    return {(u + i, r + j) for u, r in ps for i in range(-n, n + 1) for j in range(-n, n + 1)}
