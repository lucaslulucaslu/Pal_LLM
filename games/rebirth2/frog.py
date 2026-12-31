"""The little game at work, when what the frog's tongue has to catch does not stand still.

Two kinds are known (measured 2026-12-29). Things drift to and fro, each at its own height: steadily one way for 0.5 to 1.9 s,
then the other way; the player points at them once, and they are followed. Or things fall, all equally fast, and new ones
keep coming: they are found by their movement alone. In some rounds thieves walk about among what drifts: always straight towards the
nearest thing, 110 px a second, and take it. To catch one costs 50 points, unless it is blown up on the tongue with a bomb.

The tongue swings steadily; at a click it flies out the way it points, takes the first thing it touches and comes back.
So at each moment the program knows what a click now, or a little later, would bring, and how long the tongue would be away."""

from __future__ import annotations

from collections import deque

import numpy as np

from games.rebirth2 import signs

RADIUS = 34  # px around the middle of a thing by which it is known again
UNLIKE = 15  # mean difference from which on it is not the same thing: 2 to 4 is usual, and 30 for something else as pale
OF_A_KIND = 30  # the same for another thing of the same kind, not quite in the same place
PULLED = 230  # px/s: no thief walks as fast, the tongue pulls it in (300 to 330)
GONE = 0.35  # s without it: it has been caught
SOUGHT = 2.0  # s that a drifting thing is looked for before it counts as caught
DRAGGED = 16  # px up or down: the tongue has it
RUN = 0.5, 1.9  # s in one direction
MOVES = 40  # px/s: slower than this it stands still
WIDE, WIDER = 40, 62  # px from the middle within which the tongue takes a small thing for certain; a large one (75 to 117 were measured)
FLIES = 535.0  # px/s, the end of the tongue; it can be bought faster
IN_SIGHT = 240  # px: so far out signs.tongue sees the end of the tongue at every angle
REST = 55  # px from the middle of the head to the end of the tongue when it goes out
TURNS = 90  # degrees: here the tongue swings back
EDGES = -10, 1930  # they turn round when they are half out of the picture
FLOOR = 980  # px: what has fallen further is as good as gone
TOP = 170  # px: what falls comes in above this
WAITS = np.arange(0, 2.8, 0.04)  # s until a click that is thought about
TIMES = np.arange(0, 1.9, 0.04)  # s after it

_oy, _ox = (a.ravel() for a in np.mgrid[-RADIUS : RADIUS + 1 : 6, -RADIUS : RADIUS + 1 : 6])
_round = _oy**2 + _ox**2 <= RADIUS**2
_OY, _OX = _oy[_round], _ox[_round]
_DY, _DX = (a.ravel() for a in np.meshgrid([-4, -2, -1, 0, 1, 2, 4], np.arange(-9, 10), indexing="ij"))
_order = np.argsort(np.abs(_DX) + np.abs(_DY), kind="stable")  # of two places that fit equally well the nearer one
_DY, _DX = _DY[_order], _DX[_order]
_FY, _FX = (a.ravel() for a in np.meshgrid([-4, 0, 4], np.arange(-81, 82, 3), indexing="ij"))  # when the game goes on after it was held, all jump
_LY, _LX = (a.ravel() for a in np.meshgrid([-3, 0, 3], np.arange(-240, 241, 6), indexing="ij"))  # lost for longer than that
_runs = (np.arange(16)[:, None] * [1, 7, 11, 3, 5] % 16 + 0.5) / 16  # 16 ways in which it could go on, spread evenly


def _points(f: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return f[np.clip(y, 0, f.shape[0] - 1), np.clip(x, 0, f.shape[1] - 1), :3].astype(np.int16)


class Drifting:
    """A thing that goes to and fro. The player has pointed at it."""

    def __init__(self, name: str, x: float, y: float, good: bool, t: float, f: np.ndarray):
        self.name, self.x, self.y, self.good, self.gone = name, round(x), round(y), good, False
        self.worth = 1.0 if good else -1.5
        self.taken = False  # was the tongue there when it was last seen?
        self.wide = WIDE if good else WIDER  # rather too far from a bad one
        self.look = _points(f, self.x + _OX, self.y + _OY)
        self.path: deque[tuple[float, int]] = deque([(t, self.x)], 90)
        self.seen, self.turned, self.way, self.height, self.lost = t, t, 0, self.y, False
        self._paces: deque[float] = deque(maxlen=60)

    @property
    def pace(self) -> float:
        return float(np.median(self._paces)) if self._paces else 0.0

    def follow(self, t: float, f: np.ndarray, tongue: float | None = None) -> None:
        """`tongue`: which way it points, if it is out."""
        if self.gone or t <= self.seen:
            return
        before = self.lost
        self._follow(t, f)
        if (self.lost or self.gone) and not before:
            self.taken = tongue is not None and abs(signs.towards(self.x, self.y) - tongue) < 8

    def _follow(self, t: float, f: np.ndarray) -> None:
        dx, dy, unlike = self._nearest(f, _DX, _DY)
        self.lost = False
        if unlike > UNLIKE:
            dx, dy, unlike = self._nearest(f, _FX, _FY)
            if unlike > UNLIKE and t - self.seen > GONE:
                dx, dy, unlike = self._nearest(f, _LX, _LY)
            if unlike > UNLIKE:
                self.lost, self.gone = True, t - self.seen > SOUGHT
                return
            self.path.clear()
        self.x, self.y, self.seen = self.x + dx, self.y + dy, t
        self.gone = abs(self.y - self.height) > DRAGGED
        self.path.append((t, self.x))
        last = [p for p in self.path if t - p[0] <= 0.15]
        if len(last) < 4 or t - last[0][0] < 0.06:
            return
        speed = (last[-1][1] - last[0][1]) / (last[-1][0] - last[0][0])
        way = int(np.sign(speed)) if abs(speed) > MOVES else 0
        if way and way != self.way:
            self.turned, self.way = t - 0.08, way
        if way and (t - self.turned > 0.25 or not self._paces):
            self._paces.append(abs(speed))

    def _nearest(self, f: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> tuple[int, int, float]:
        """Of these steps the one after which it looks most like itself, and how unlike it still is."""
        x = self.x + dx[:, None] + _OX
        there = (x >= 0) & (x < f.shape[1])  # half of it may be out of the picture
        unlike = (np.abs(_points(f, x, self.y + dy[:, None] + _OY) - self.look).mean(2) * there).sum(1) / np.maximum(there.sum(1), 1)
        unlike[there.mean(1) < 0.4] = 255
        i = int(unlike.argmin())
        return int(dx[i]), int(dy[i]), float(unlike[i])

    def places(self, t: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray]:
        """Where it may be at these times after now: x and y, with one more axis at the end for the ways in which it could go on."""
        if not self.way:
            return np.full((*t.shape, len(_runs)), float(self.x)), np.full((*t.shape, 1), float(self.y))
        age, (short, long) = now - self.turned, RUN
        first = max(short, min(age, long))
        ends = np.cumsum(np.column_stack([first + _runs[:, 0] * (long - first) - age, short + _runs[:, 1:] * (long - short)]), 1)
        x = t[..., None] + 0.0
        for i in range(ends.shape[1]):
            x = x + 2 * (-1) ** (i + 1) * np.maximum(0, t[..., None] - ends[:, i])
        return np.clip(self.x + self.way * self.pace * x, *EDGES), np.full((*t.shape, 1), float(self.y))


class Thief:
    """Known by its colour. It walks straight on, and only slowly turns with what it is after."""

    def __init__(self, x: float, y: float, t: float):
        self.name, self.x, self.y, self.seen, self.first, self.wide = "小偷", x, y, t, t, WIDER
        self.path: deque[tuple[float, float, float]] = deque([(t, x, y)], 60)
        self.vx = self.vy = 0.0
        self.good, self.gone, self.lost, self.worth, self.taken = False, False, False, -3.0, False

    def goes(self, t: float, x: float, y: float, tongue: float | None = None) -> None:
        """`tongue`: which way it points, if it is out."""
        if t - self.seen > 0.2:  # the game was held: its clock and ours have parted
            self.path.clear()
        self.x, self.y, self.seen = x, y, t
        self.path.append((t, x, y))
        last = [p for p in self.path if t - p[0] <= 0.4]
        if last[-1][0] - last[0][0] >= 0.12:
            at = np.subtract([p[0] for p in last], t)
            self.vx, self.vy = (float(v) for v in np.polyfit(at, [p[1:] for p in last], 1)[0])
        ways = [np.hypot(p[1] - signs.FROG[0], p[2] - signs.FROG[1]) for p in self.path if t - p[0] <= 0.2]  # to the frog
        steps = [a - b for a, b in zip(ways, ways[1:], strict=False)]  # one that is much longer: two thieves run together on the picture
        pulled = len(steps) >= 4 and 0 < min(steps) and max(steps) < 35 and sum(steps) > 0.17 * PULLED
        self.taken = pulled and tongue is not None and abs(signs.towards(x, y) - tongue) < 5

    def places(self, t: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray]:
        t = now - self.seen + t[..., None]
        return self.x + self.vx * t, self.y + self.vy * t


class Thieves:
    """All that are on the picture. With bombs they are worth more than anything else: each takes one good thing after the other."""

    SMALL, BLOCK = 4, 5

    def __init__(self, bombs: int = 0):
        self.all: list[Thief] = []
        self.bombs = bombs

    def follow(self, t: float, f: np.ndarray, tongue: float | None = None) -> None:
        s = f[: FLOOR : self.SMALL, :: self.SMALL, :3].astype(np.int16)
        b, g, r = s[..., 0], s[..., 1], s[..., 2]
        found = _heaps((b > r - 4) & (r > g + 22) & (b > g + 32) & (r < 175), self.SMALL, self.BLOCK, 90, (2, 10), (2, 10))
        for q in sorted(self.all, key=lambda q: -q.seen):
            x, y = q.x + q.vx * (t - q.seen), q.y + q.vy * (t - q.seen)
            near = [p for p in found if np.hypot(p[0] - x, p[1] - y) < (90 if q.taken else 60)]
            if near:
                p = min(near, key=lambda p: np.hypot(p[0] - x, p[1] - y))
                found.remove(p)
                q.goes(t, *p, tongue)
        self.all = [q for q in self.all if t - q.seen < 0.6] + [Thief(x, y, t) for x, y in found]
        for q in self.all:
            q.good, q.worth = self.bombs > 0, 2.5 if self.bombs > 0 else -3.0

    def known(self) -> list[Thief]:
        """Without those on the tongue, and without what stands still: a dark picture that is just coming up has that colour, too."""
        return [q for q in self.all if q.seen - q.first > 0.15 and not q.taken and np.hypot(q.vx, q.vy) > MOVES]


class Fallen:
    """A thing that falls: seen `times` times, last at y at the time `seen`."""

    def __init__(self, name: str, x: float, y: float, t: float, speed: float):
        self.name, self.x, self.y, self.seen, self.speed, self.enters = name, x, y, t, speed, y < TOP
        self.first, self.wide = (t, y), WIDER
        self.times, self.missed, self.good, self.gone, self.lost = 1, 0, True, False, False
        self.worth = 1.0

    def at(self, t: float) -> float:
        return self.y + self.speed * (t - self.seen)

    def places(self, t: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray]:
        y = self.at(now) + self.speed * t[..., None]
        return np.full((*t.shape, 1), float(self.x)), np.where(y < FLOOR, y, 1e6)


class Rain:
    """Finds whatever falls: what was a little higher up a moment ago, and is not simply still there."""

    SMALL, BLOCK = 4, 5  # every fourth px; 5 of those make a block

    def __init__(self, avoid: list[np.ndarray] = ()):
        self.things: list[Fallen] = []
        self.speed, self.avoid = 0.0, list(avoid)
        self._speeds: list[float] = []
        self._longer: deque[float] = deque(maxlen=200)
        self._began = 0.0
        self._past: deque[tuple[float, np.ndarray]] = deque(maxlen=12)
        self._n = 0

    def follow(self, t: float, f: np.ndarray) -> None:
        if self._past and t - self._past[-1][0] < 0.025:
            return
        a = f[: FLOOR + 40 : self.SMALL, :: self.SMALL, :3].astype(np.int16)
        self._past.append((t, a))
        old = [p for p in self._past if 0.09 <= t - p[0] <= 0.25]
        if not old:
            return
        was, b = old[-1]
        changed = np.abs(a - b).sum(2) > 60
        if len(self._speeds) < 5:  # all of them fall equally fast: which shift explains most?
            fits = [int(((np.abs(a[s:] - b[:-s]).sum(2) < 30) & changed[s:]).sum()) for s in range(3, 40)]
            self._speeds.append(self.SMALL * (3 + int(np.argmax(fits))) / (t - was))
            self.speed = float(np.median(self._speeds))
            self._began = t
            if len(self._speeds) < 5:
                return
        s = max(1, round(self.speed * (t - was) / self.SMALL))
        moved = np.zeros_like(changed)
        moved[s:] = (np.abs(a[s:] - b[:-s]).sum(2) < 36) & changed[s:]
        for x, y in _heaps(moved, self.SMALL, self.BLOCK, 0, (2, 15), (2, 11)):
            near = [q for q in self.things if not q.gone and abs(q.x - x) < 45 and abs(q.at(t) - y) < 45]
            if near:
                q = min(near, key=lambda q: abs(q.x - x) + abs(q.at(t) - y))
                q.x, q.y, q.seen, q.times = 0.7 * q.x + 0.3 * x, 0.7 * q.at(t) + 0.3 * y, t, q.times + 1
                if q.enters and t - q.first[0] > 0.8:  # over a longer way the speed can be measured much better
                    self._longer.append((y - q.first[1]) / (t - q.first[0]))
                    self.speed = float(np.median(self._longer))
                elif y < TOP:
                    q.first = t, y  # it may still be half outside
                if q.times == 6 and self.avoid:
                    there = _points(f, round(q.x) + _DX[:, None] + _OX, round(q.y) + _DY[:, None] + _OY)
                    q.good = all(np.abs(there - look).mean((1, 2)).min() > OF_A_KIND for look in self.avoid)
            else:
                self._n += 1
                self.things.append(Fallen(str(self._n), x, y, t, self.speed))
                self.things[-1].enters |= t - self._began < 0.4  # was there before we looked
        for q in self.things:
            q.speed = self.speed
            q.missed += q.seen != t
            q.gone = q.gone or t - q.seen > (GONE if q.times >= 6 else 0.1) or q.at(t) > FLOOR + 30
        self.things = [q for q in self.things if not q.gone]

    def known(self) -> list[Fallen]:
        """Those that have been followed for a while: a hand that waves goes the same way for a moment, too, but it has not come in at the top."""
        return [q for q in self.things if not q.gone and q.times >= (6 if q.enters else 25) and q.times > 2 * q.missed]


def _heaps(m: np.ndarray, small: int, k: int, least: int, high: tuple[int, int], wide: tuple[int, int]) -> list[tuple[float, float]]:
    """The middle (px) of whatever hangs together in m, every `small`-th px of a picture: in blocks of k, `least` px and so many blocks high and wide."""
    h, w = (d // k for d in m.shape)
    n = m[: h * k, : w * k].reshape(h, k, w, k).sum((1, 3))
    todo, out = {(int(y), int(x)) for y, x in np.argwhere(n >= 6)}, []
    while todo:
        front = [todo.pop()]
        heap = list(front)
        while front:
            y, x = front.pop()
            near = {(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)} & todo
            todo -= near
            front += near
            heap += near
        ys, xs = np.array(heap).T
        if len(heap) < 3 or n[ys, xs].sum() < least or not high[0] <= np.ptp(ys) + 1 <= high[1] or not wide[0] <= np.ptp(xs) + 1 <= wide[1]:
            continue
        if least:  # by weight: smoother than the edges
            out.append(tuple(float((n[ys, xs] * (v + 0.5)).sum() / n[ys, xs].sum() * small * k) for v in (xs, ys)))
        else:
            out.append(((xs.min() + xs.max() + 1) / 2 * small * k, (ys.min() + ys.max() + 1) / 2 * small * k))
    return out


def best(things: list, now: float, angle: float, swings: float, flies: float = FLIES) -> tuple[float, float, float, float]:
    """The tongue points at `angle` and swings by `swings` degrees/s: how long to wait with the click, how likely it brings something
    good then, or something bad, and what such a click is worth: good things in a second."""
    things = [q for q in things if not q.gone and not (q.good and q.lost)]
    if not things:
        return 9.0, 0.0, 0.0, 0.0
    a = (angle + swings * WAITS + TURNS) % (4 * TURNS)  # to and fro between the two ends
    a = np.radians(np.where(a > 2 * TURNS, 4 * TURNS - a, a) - TURNS)[:, None]
    far = REST + flies * TIMES
    x, y = signs.FROG[0] + far * np.sin(a), signs.FROG[1] - far * np.cos(a)
    out = (x < 0) | (x > 1920) | (y < 0)
    ends = np.where(out.any(1), out.argmax(1), len(TIMES) - 1)
    ways = max(q.places(TIMES[:1], now)[0].shape[-1] for q in things)
    first = np.full((len(things), len(WAITS), ways), len(TIMES))
    after = WAITS[:, None] + TIMES
    for i, q in enumerate(things):
        qx, qy = q.places(after, now)
        touched = ((qx - x[..., None]) ** 2 + (qy - y[..., None]) ** 2 < q.wide**2) & ~out[..., None]
        first[i] = np.where(touched.any(1), touched.argmax(1), len(TIMES))
    one, when = first.argmin(0), first.min(0)
    some, good = when < len(TIMES), np.array([q.good for q in things])[one]
    likely, bad = (some & good).mean(1), (some & ~good).mean(1)
    brings = (some * np.array([q.worth for q in things])[one]).mean(1)
    away = 2 * TIMES[np.minimum(when, ends[:, None])].mean(1)
    worth = brings / (WAITS + away + 0.25)
    k = int(worth.argmax())
    return float(WAITS[k]), float(likely[k]), float(bad[k]), float(worth[k])


STEP = 0.08  # s, for a plan of several shots
AHEAD = 5.0  # s that are planned
LATER = 0.3  # good things in a second that will come in later and are not seen yet: a tongue that is back by then is worth that


def plan(things: list[Fallen], now: float, angle: float, swings: float, flies: float = FLIES) -> tuple[float, float, Fallen | None, float]:
    """The same as `best` for things of which it is known where they will be: how long to wait so that this shot and the next ones
    together bring the most. Returns the wait, what a click then brings (1 or 0), which thing, and how long the tongue is away."""
    after = np.arange(0, AHEAD, STEP)
    turns = 4 * TURNS / abs(swings)  # s for once to and fro
    phases = np.arange(round(turns / STEP))  # where the tongue is on its way to and fro, in steps
    begin = (angle + TURNS if swings > 0 else 3 * TURNS - angle) / abs(swings) / STEP  # 0: all the way to the left, going right
    a = ((phases + begin % 1) * STEP * abs(swings)) % (4 * TURNS)
    a = np.radians(np.where(a > 2 * TURNS, 4 * TURNS - a, a) - TURNS)
    far = REST + flies * TIMES
    x, y = (signs.FROG[0] + far * np.sin(a)[:, None]).astype(np.float32), (signs.FROG[1] - far * np.cos(a)[:, None]).astype(np.float32)
    out = (x < 0) | (x > 1920) | (y < 0)
    ends = np.where(out.any(1), out.argmax(1), len(TIMES) - 1)
    first = np.full((len(after), len(phases)), len(TIMES))
    good, whose = np.ones(first.shape, bool), np.full(first.shape, -1)
    for k, q in enumerate(things):
        fallen = q.at(now) + q.speed * (after[:, None] + TIMES)
        near = np.abs(x - q.x) < q.wide
        rows = np.nonzero(near.any(1))[0]
        if not len(rows):
            continue
        dx = (x[rows] - q.x) ** 2
        hit = (dx[None] + (y[rows][None] - fallen[:, None, :]) ** 2 < q.wide**2) & ~out[rows][None] & (fallen < FLOOR)[:, None, :]
        when = np.where(hit.any(2), hit.argmax(2), len(TIMES))
        sooner = when < first[:, rows]
        first[:, rows] = np.where(sooner, when, first[:, rows])
        good[:, rows] = np.where(sooner, q.good, good[:, rows])
        whose[:, rows] = np.where(sooner, k, whose[:, rows])
    brings = np.where(first < len(TIMES), np.where(good, 1.0, -1.5), 0.0)
    away = np.minimum((2 * TIMES[np.minimum(first, ends)] + 0.1) / STEP, 1e6).round().astype(int) + 1
    n = len(after)
    value = np.zeros((n + 1, len(phases)))
    value[n] = 0.0
    shoot = np.zeros((n, len(phases)), bool)
    column = np.arange(len(phases))
    for i in range(n - 1, -1, -1):
        back = i + away[i]
        over = np.maximum(0, back - n) * STEP
        click = brings[i] - 1e-3 + value[np.minimum(back, n), column] - LATER * over
        wait = np.roll(value[i + 1], -1) + LATER * STEP * min(1.0, max(0.0, i * STEP - 1) / 2)
        shoot[i] = click > wait
        value[i] = np.maximum(click, wait)
    at = int(begin) % len(phases)
    for i in range(n):
        j = (at + i) % len(phases)
        if shoot[i, j]:
            return i * STEP, float(brings[i, j]), things[whose[i, j]] if whose[i, j] >= 0 else None, float(2 * TIMES[min(first[i, j], ends[j])])
    return 9.0, 0.0, None, 0.0
