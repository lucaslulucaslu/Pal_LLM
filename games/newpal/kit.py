"""What the program can do in 《新仙剑奇侠传》: draw maps of the places the hero has walked through, and walk by them."""

from __future__ import annotations

import contextlib
import heapq
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pal_llm import kit
from pal_llm.kit import INT, NUM, STR, Report, Tool
from pal_llm.pictures import font, rulers, strips

from . import fight, talk
from .atlas import STEP, Area, Atlas, H, Pos, W, cell, colours, middle

GREEN, RED, YELLOW, BLUE, WHITE = (96, 230, 110), (255, 70, 70), (255, 225, 0), (110, 200, 255), (255, 255, 255)
ARROWS = {"up", "down", "left", "right"}
LOOK = 0.03  # s between two looks
PACE = 0.035  # s in which he walks a step of 8 px
TICK = 0.09  # s from one look to the next, all in all: a turn that is due before that is made by the clock
AHEAD = 64  # points of the way he looks along, to go as straight as he can
CHART = (1280, 800)  # px of the painting around him, for the recording
LARGEST = (1200, 900)  # of the map for the player
NEAR = 12  # px from the goal at which he has arrived: a step at a slant is 11
STUCK = 5  # steps he should have gone and has not
# A key works after 0 to 0.2 s, now and then after 0.6, but he takes as many steps as it was held for, to one or two. So the last ones to
# the goal, up to this many, he takes by the clock; before he looked all the time, ran past and swung round it for 6 s.
BLIND = 12
SLOW = 0.4  # s: if he has not taken any of them by then, he will not
HOLDS = 2.5  # s that a story holds him at most before a box opens or the picture changes: 0.8 in a recording
PAST = 24  # px nearer to the goal than where something was in his way: then he has got round it
STRAY, ODD = 6, 4  # steps from where he can be, looks in a row: until then it is not believed that he is there
SLID, ALONG = 14, 200  # px he goes another way than the key says: from here on it is a slanted wall that he slides along; and so far at most
SPOT, AROUND = 64, 8.0  # px, s: so long without coming to a spot where he has not been on this walk, and he only goes to and fro
BESIDE, TRIES = 48, 3.0  # px, s: the same this near to the goal: it is a thing that he stands beside
REFUSED = 60  # steps he may be refused in one action before he gives up
# What a point costs where nobody has walked yet, against one where he has, and close beside one where he has; and more for each wall
# beside it, so that he keeps clear of what is likely to go on.
UNKNOWN, CLOSE_BY, WALLED = 3.0, 1.15, 4.0
AGAIN, GOES_ON = 3.0, 4.0  # feeling his way along a wall: to go back near a point; for each point nearer to where he ran into it
# Each time he is refused, ground where nobody has walked costs twice as much, up to 32 times. From the gallery of the inn he tried for
# 36 s to get straight down over the railing, with the stairs he had often taken beside him: these cost 2 times as much.
DEARER = 5
LARGE = 60_000  # points looked at for a way, at most
BY_THE_DOOR = 150  # px from an exit: if the place is gone from sight there, he has gone out
LOADS = 4.0  # s for the next place to come up behind an exit
STRANGE = 1.0  # s that something unknown is there: then he takes a few steps
OUT = 0.8  # s he walks on at an exit, for each way he tries
LONGEST = 40.0  # s of walking in one action
DOORS = 4  # exits that do not lead where they should, in one journey
DARK = 6  # of 255: a picture between two places
GONE = 8  # looks in a row without knowing the place: something else is on the screen
AWAIT = 4.0  # s without a box before a talk is taken for finished: in the middle of one it was gone for up to 2.8
LONGEST_WAIT = 15.0
TYPED = 4.0  # s without another word before the flower is given up: it came 0.4 after the last one at most. A notice may stand as long
TURNS = 1.0  # s for the flower to go after the key: it takes 0.05
UNFOLDS = 0.3  # s for a notice to be there in full
MOST = 24  # sentences in one action: some three sheets, a minute
KEYS = {0: ("up",), 45: ("up", "right"), 90: ("right",), 135: ("down", "right"), 180: ("down",), 225: ("down", "left"), 270: ("left",), 315: ("up", "left")}
SIDES = ("上", "右上", "右", "右下", "下", "左下", "左", "左上")
WAYS = {h: (round(math.sin(math.radians(h))), -round(math.cos(math.radians(h)))) for h in KEYS}  # on the grid
HEADS = {way: h for h, way in WAYS.items()}


def _legs(a: Pos, b: Pos) -> list[tuple[int, int]]:
    """From one point of the grid to another in two straight lines at most: (which way, how many steps)."""
    x, y = b[0] - a[0], b[1] - a[1]
    n, m = min(abs(x), abs(y)), max(abs(x), abs(y))
    out = [(HEADS[(x > 0) - (x < 0), (y > 0) - (y < 0)], n)] if n else []
    if m > n:
        out.append((HEADS[((x > 0) - (x < 0), 0) if abs(x) > abs(y) else (0, (y > 0) - (y < 0))], m - n))
    return out


def _off(p: Pos, q: Pos, heading: int) -> bool:
    """Has he gone from p to q another way than this?"""
    dx, dy = WAYS[heading]
    x, y = q[0] - p[0], q[1] - p[1]
    return x * dx + y * dy < 0.8 * math.hypot(x, y) * math.hypot(dx, dy)  # 45 degrees and more


def _line(points: list[Pos]) -> list[Pos]:
    """All the points of the grid from the first to the last."""
    out = [cell(points[0])]
    for x, y in map(cell, points[1:]):
        (x0, y0), n = out[-1], max(abs(x - out[-1][0]), abs(y - out[-1][1]))
        out += [(x0 + round((x - x0) * i / n), y0 + round((y - y0) * i / n)) for i in range(1, n + 1)]
    return out


def _length(way: list[Pos]) -> float:
    return sum(math.dist(a, b) for a, b in zip(way, way[1:])) * STEP


class _Ground:
    """What it costs to walk on a map, as far as it is known now."""

    def __init__(self, area: Area, hits: list[tuple[Pos, int]] = (), felt: set[Pos] = frozenset(), refused: int = 0):
        """`hits`: where something has been in his way just now, and which way he went: a wall that goes on to both sides, most likely.
        `felt`: where he has felt his way along it since: he goes on the way he has begun, not to and fro. `refused`: how often he has
        been refused on this walk."""
        dearer = 2 ** min(refused, DEARER)
        self.unknown = UNKNOWN * dearer
        self.shut, self.refused, self.trail, self.sure, self.origin = area.blocked, area.refused, area.trail, area.sure, area.origin
        self.beside: dict[Pos, float] = {}
        around = [(dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)]
        for x, y in self.shut:
            for dx, dy in around:
                self.beside[(x + dx, y + dy)] = self.beside.get((x + dx, y + dy), 0.0) + WALLED
        self.now = {(x + dx, y + dy): AGAIN * dearer for x, y in felt for dx, dy in around}
        for (x, y), h in hits:
            (dx, dy), (sx, sy) = WAYS[h], WAYS[(h + 90) % 360]
            for i in range(-5, 6):
                c = x + dx + i * sx, y + dy + i * sy
                self.now[c] = max(self.now.get(c, 0.0), GOES_ON * dearer * (6 - abs(i)))
        self.close = set().union(*({(x + dx, y + dy) for x, y in self.trail} for dx, dy in around)) if self.trail else set()

    def step(self, c: Pos, h: int) -> float | None:
        """From this point one step this way; None: he cannot."""
        dx, dy = WAYS[h]
        n = c[0] + dx, c[1] + dy
        if n in self.shut or (c, h) in self.refused or (dx and dy and (n[0], c[1]) in self.shut and (c[0], n[1]) in self.shut):
            return None  # the last: between two points of a slanted wall
        each = 1.0
        if n not in self.trail:
            (x, y), (ox, oy) = middle(n), self.origin
            if not (0 <= y + oy < self.sure.shape[0] and 0 <= x + ox < self.sure.shape[1] and self.sure[y + oy, x + ox]):
                return None
            each = (CLOSE_BY if n in self.close else self.unknown) + self.beside.get(n, 0.0)
        each += self.now.get(n, 0.0)
        return each * 1.41 if dx and dy else each

    def along(self, c: Pos, legs: list[tuple[int, int]], most: float) -> float | None:
        """All of these lines, one after the other; None: he cannot, or it costs more than that."""
        cost = 0.0
        for h, n in legs:
            for _ in range(n):
                each = self.step(c, h)
                if each is None or (cost := cost + each) > most:
                    return None
                c = c[0] + WAYS[h][0], c[1] + WAYS[h][1]
        return cost

    def last(self, c: Pos, way: list[Pos]) -> list[tuple[int, int]] | None:
        """The last steps to where the way ends, in two lines at most, if they are few enough to be taken by the clock."""
        legs = _legs(c, way[-1])
        if not 0 < sum(n for _, n in legs) <= BLIND:
            return None
        most = 1.2 * sum(self.step(a, HEADS[b[0] - a[0], b[1] - a[1]]) or UNKNOWN for a, b in zip(way, way[1:])) + 1.5 * math.dist(c, way[0]) + 4
        return next((one for one in (legs, legs[::-1]) if self.along(c, one, most) is not None), None)

    def straight(self, c: Pos, way: list[Pos], heading: int | None) -> tuple[int, int, int | None] | None:
        """Which way to go from here to get along the way with as few turns as can be, for how many steps, and which way after that
        (None: that is the goal). None: from here he does not get to it."""
        costs = [0.0]
        for a, b in zip(way[:AHEAD], way[1 : AHEAD + 1]):
            costs.append(costs[-1] + (self.step(a, HEADS[b[0] - a[0], b[1] - a[1]]) or UNKNOWN))
        for j in range(len(costs) - 1, -1, -1):
            legs = _legs(c, way[j])
            if not legs:
                continue
            for one in sorted((legs, legs[::-1]) if len(legs) > 1 else (legs,), key=lambda o: (o[0][0] != heading, -o[0][1])):
                if self.along(c, one, 1.2 * costs[j] + 1.5 * math.dist(c, way[0]) + 4) is not None:
                    then = one[1][0] if len(one) > 1 else HEADS[way[j + 1][0] - way[j][0], way[j + 1][1] - way[j][1]] if j + 1 < len(way) else None
                    return *one[0], then
        return None


class _Watched:
    """The game window; every picture that is taken of it goes to the maps as well, also those in between while time goes by."""

    def __init__(self, win, see):
        self._win, self._see, self.seen = win, see, 0.0  # seen: when the last picture was taken
        self._held: set[str] = set()  # arrow keys that are down

    def __getattr__(self, name):
        return getattr(self._win, name)

    def key_down(self, k: str) -> None:
        self._held |= {k} & ARROWS
        self._win.key_down(k)

    def key_up(self, k: str) -> None:
        self._held.discard(k)
        self._win.key_up(k)

    @property
    def way(self) -> int | None:
        """Which way the arrow keys that are down send him."""
        return next((h for h, ks in KEYS.items() if set(ks) == self._held), None)

    def capture(self) -> np.ndarray:
        self.seen = self._win.now()
        f = self._win.capture()
        self._see(f)
        return f

    def wait(self, seconds: float) -> None:
        """Without a look, to be on time."""
        if seconds > 0:
            self._win.sleep(seconds)

    def sleep(self, seconds: float) -> None:
        end = self._win.now() + seconds
        while (left := end - self._win.now()) > 0:
            self._win.sleep(min(LOOK, left))
            self.capture()


class Kit(kit.Kit):
    size = (W, H)  # the game draws no more than this; its window has exactly this size
    crisp = True
    failed = ("没有走", "没走到", "没有记下")

    def __init__(self, win, info=None, state_dir: Path | None = None):
        self.atlas = Atlas(state_dir / "maps" if state_dir else None)
        self._saved = 0
        self._shown: tuple[Area, Pos, float] | None = None  # the map the player has seen last: which, where its corner lies, how much smaller
        super().__init__(_Watched(win, self._look), info, state_dir)

    _talking = False  # was the box open in the last picture?
    _dark = False  # was it black?

    def _look(self, f: np.ndarray) -> None:
        if f.shape == (H, W, 3):
            clean, self._talking, self._dark = None, talk.boxed(f), f[::16, ::16].mean() < DARK
            if self._talking:  # box and portraits are no part of the place
                clean = np.ones((H, W), bool)
                clean[talk.SPEAKER :] = False
            if fight.waits(f):
                self.atlas.fight(f)
            else:
                self.atlas.look(f, clean, self.win.seen, self.win.way)

    # --- seeing ---------------------------------------------------------------------------------------------------------------
    def sheet(self, pages: list[np.ndarray]) -> Image.Image:
        """Sentences in full: what stays the same on them, such as the name, matters too."""
        return strips(pages, whole={p.shape for p in pages if len(p) < H})

    def describe(self) -> str:
        a = self.atlas
        if not a.sure:
            return "（大地图认不出现在这个画面：在战斗、菜单、剧情里，或者是新地方，走动几步才记得下来。）"
        near = [n for n, p in a.area.marks.items() if a.pos and math.dist(p, a.pos) <= 40]
        where = f"，位置 {a.pos}" + ("（没看到人，是推算的）" if a._unseen else "") if a.pos else "，没看出人在哪里"
        same = [x.label for x in a.twins(a.area) if x is not a.area]
        which = f"和 {'、'.join(same)} 画面一样，" + ("分不清是哪一处。" if a.doubt else "是按走进来的出口认的。") if same else ""
        (old, now, then), a.otherwise = a.otherwise or (None, None, None), None
        news = f"从 {old.label} 的这个出口出来，这次到了 {now.label}，上次到的是 {then.label}。" if old and now is a.area else ""
        return f"大地图：{a.area.label}" + where + (f"，就在标记“{near[0]}”旁边" if near else "") + "。" + which + news

    def opening(self) -> str:
        self.win.capture()
        known = [x.label + (f"（标记：{'、'.join(x.marks)}）" if x.marks else "") for x in self.atlas.areas.values()]
        return "\n".join(filter(None, [self.describe(), "已有的大地图：" + "；".join(known) if known else ""]))

    def fresh(self) -> bool:
        return not self.atlas.areas

    def idle(self) -> None:
        with contextlib.suppress(PermissionError):  # it is tried again after the next action
            self.remember()

    def remember(self) -> None:
        if (changed := self.atlas.changed) != self._saved:
            self.atlas.save()
            self._saved = changed

    # --- shortcuts --------------------------------------------------------------------------------------------------------------------
    def same(self, a, b) -> bool:
        """While somebody talks the words come one by one, whatever is pressed: as long as all that was there still is, this step
        has not turned the page. Without this `same` took every new word for the effect of a key, and a short sentence that gave
        way to another, less than SAME of the picture, for nothing."""
        if talk.boxed(a) and talk.boxed(b):
            return not (talk.words(a) & ~talk.words(b)).any()
        return super().same(a, b)

    def halt(self, start: str, now: str, step: dict, same: bool, ok: bool) -> str:
        why = super().halt(start, now, step, same, ok)
        return "对话框开着，这一步没有起作用" if why and ok and same and self._talking else why

    # --- for the recording ------------------------------------------------------------------------------------------------------
    def here(self):
        a = self.atlas
        return (a.area.id, a.pos) if a.area and a.pos else None

    def chart(self):
        area, pos = self.atlas.area, self.atlas.pos
        if not area or not pos:
            return None

        def draw() -> tuple[np.ndarray, dict]:
            w, h = CHART
            x0, y0 = pos[0] - w // 2, pos[1] - h // 2
            ox, oy = area.origin
            crop = np.zeros((h, w, 3), np.uint8)
            ch, cw = area.sure.shape
            a, b, c, d = max(0, y0 + oy), min(ch, y0 + oy + h), max(0, x0 + ox), min(cw, x0 + ox + w)
            if a < b and c < d:
                crop[a - y0 - oy : b - y0 - oy, c - x0 - ox : d - x0 - ox] = colours(area.canvas[a:b, c:d])
            at = lambda p: [p[0] - x0, p[1] - y0]  # noqa: E731
            inside = lambda ps: [at(p) for p in ps if 0 <= p[0] - x0 < w and 0 <= p[1] - y0 < h]  # noqa: E731
            names = {i: x.name or x.label for i, x in list(self.atlas.areas.items())}
            info = {
                "walked": inside([middle(c) for c in tuple(area.trail)]),
                "blocked": inside([middle(c) for c in tuple(area.blocked)]),
                "marks": [[at(p), n] for n, p in tuple(area.marks.items())],
                "exits": [[at(middle(c)), i] for c, (i, _) in tuple(area.exits.items())],
            }
            return crop, {"area": area.id, "label": area.name, "pos": pos, "names": names, **info}

        return (area.id, pos, len(area.trail), len(area.blocked), len(area.marks), len(area.exits), area.name), draw

    # --- talking --------------------------------------------------------------------------------------------------------------------
    def _sentence(self, wait: float, pages: list[np.ndarray]) -> str:
        """Wait until a sentence is complete and put it on the pages, and before it the notices that come up meanwhile. "" if one
        is there, else why there is none."""
        w, notice, shown = self.win, None, 0.0  # notice: the picture of the one that is up, since when
        written, typed, gone = None, 0.0, w.now()  # the words in the box, since when they are the same; since when nothing is there
        while True:
            f, now = w.capture(), w.now()
            open_ = talk.boxed(f)
            if not open_ and talk.noticed(f):
                if notice is None:
                    shown = now
                if notice is None or now - shown <= UNFOLDS:
                    notice = f
                if now - shown > TYPED:
                    pages.append(notice)
                    return f"橙色的提示停在画面上，等了 {TYPED:g} 秒也没有消失"
                gone, written = now, None
            else:
                if notice is not None:
                    pages.append(notice)
                    notice = None
                if open_:
                    gone = now
                    if talk.complete(f):
                        pages.append(f[talk.BOX])
                        return ""
                    said = talk.words(f)
                    if written is None or (said != written).any():
                        written, typed = said, now
                    if now - typed > TYPED:
                        pages.append(f[talk.BOX])
                        return f"对话框还开着，字不再增加后等了 {TYPED:g} 秒，没有出现黄色小花"
                else:
                    written = None
                    if now - gone >= wait:
                        return f"{wait:g} 秒没有看到对话框"
            w.sleep(LOOK)

    def _turn(self) -> bool:
        """Go on from a complete sentence. Did it?"""
        w = self.win
        old = talk.words(w.capture())
        for _ in range(2):  # a key may get lost
            w.tap("space")
            end = w.now() + TURNS
            while w.now() < end:
                f = w.capture()
                if not talk.complete(f) or (talk.words(f) != old).any():
                    return True
                w.sleep(LOOK)
        return False

    def _read_dialogue(self, a: dict) -> Report:
        wait, most = max(1.0, min(LONGEST_WAIT, a.get("wait", AWAIT))), max(1, min(MOST, int(a.get("most", MOST))))
        pages: list[np.ndarray] = []
        turned, why = 0, self._sentence(wait, pages)
        if why:
            return Report(f"没有按键：{why}。", pages, ok=False)
        while not why:
            if turned == most:
                why = f"已经翻了 {most} 句，下一句还开着，没有翻"
            elif not self._turn():
                return Report(f"翻了 {turned} 句。最后一句按了两次空格都没有翻过去，小花还在。", pages, ok=False, acted=turned > 0)
            else:
                turned += 1
                why = self._sentence(wait, pages)
        stop = "" if turned == most or "没有看到对话框" in why else why  # then something is still on the screen
        return Report(f"翻了 {turned} 句。停下来是因为{why}。", pages, stop=stop, acted=True)

    # --- the large map --------------------------------------------------------------------------------------------------------------
    def _draw(self, area: Area) -> tuple[Image.Image, str]:
        x0, y0, x1, y1 = area.seen_box()
        by = min(1.0, LARGEST[0] / (x1 - x0), LARGEST[1] / (y1 - y0))
        im = Image.fromarray(colours(area.canvas[area._part((x0, y0), x1 - x0, y1 - y0)]))
        im = im.resize((max(1, round((x1 - x0) * by)), max(1, round((y1 - y0) * by))), Image.Resampling.LANCZOS)
        self._shown = area, (x0, y0), by
        d, f = ImageDraw.Draw(im), font(15)
        on = lambda p: ((p[0] - x0) * by, (p[1] - y0) * by)  # noqa: E731
        name = lambda p: "({:.0f}, {:.0f})".format(*on(p))  # noqa: E731

        def spot(p: Pos, colour, r: float, text: str = "") -> None:
            x, y = on(p)
            d.ellipse((x - r, y - r, x + r, y + r), fill=colour, outline=(0, 0, 0))
            if text:
                d.text((x + r + 2, y - 10), text, font=f, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))

        for c in area.trail:
            spot(middle(c), GREEN, max(1.2, 2.5 * by))
        for c in area.blocked:
            spot(middle(c), RED, max(1.2, 2.5 * by))
        for c, (i, _) in area.exits.items():
            spot(middle(c), BLUE, 6, "→" + self.atlas.areas[i].label)
        for n, p in area.marks.items():
            spot(p, WHITE, 5, n)
        lines = []
        if area is self.atlas.area and self.atlas.pos:
            spot(self.atlas.pos, YELLOW, 8)
            lines.append(f"你在 {name(self.atlas.pos)}")
        lines += [f"和 {x.label} 画面一样" for x in self.atlas.twins(area) if x is not area]
        lines += [f"标记“{n}” {name(p)}" for n, p in area.marks.items()]
        lines += [f"出口 {name(middle(c))} → {self.atlas.areas[i].label}" + ("（从那边来的，回去还没试过）" if c in area.back else "") for c, (i, _) in area.exits.items()]
        return rulers(im), f"{area.label} 的大地图。" + "；".join(lines) + "。"

    def _find(self, which: str) -> Area | None:
        which = which.strip().strip("#")
        return next((x for x in self.atlas.areas.values() if which in (str(x.id), x.name, x.label.strip("#"))), None)

    def _view(self, a: dict) -> Report:
        which = str(a.get("area", "")).strip()
        area = self._find(which) if which else self.atlas.area
        if area is None:
            self._large = None
            return Report("没有这张大地图。" if which else "现在这个画面不在大地图上。", ok=False)
        self._large, text = self._draw(area)
        return Report(text)

    _large: Image.Image | None = None

    # --- walking by it ----------------------------------------------------------------------------------------------------------------
    _down: tuple[str, ...] = ()

    def _keys(self, keys: tuple[str, ...] = ()) -> None:
        """Hold just these arrow keys down from now on."""
        for k in self._down:
            if k not in keys:
                self.win.key_up(k)
        for k in keys:
            if k not in self._down:
                self.win.key_down(k)
        if keys != self._down:
            self._orders = [*self._orders[-15:], (self.win.now(), next((h for h, ks in KEYS.items() if ks == keys), None))]
        self._down = keys

    def _due(self, seen: float, then: float) -> list[tuple[int, float]]:
        """Which way he should have gone, and how many steps, from a picture taken at one time to one at another. The keys work late:
        one pressed now shows after `atlas.late` seconds."""
        late, out = self.atlas.late, []
        for (t, h), (end, _) in zip(self._orders, [*self._orders[1:], (math.inf, None)]):
            span = min(end + late, then) - max(t + late, seen)
            if h is not None and span > 0:
                out.append((h, span / PACE))
        return out

    def _where(self, area: Area, at: tuple[Pos, float], then: float) -> Pos:
        """Where he is in a picture taken then, if he was seen here (place, when) and has done since what the keys said."""
        c, steps = cell(at[0]), 0.0
        for h, due in self._due(at[1], then):
            steps += due
            for _ in range(round(steps)):
                n = c[0] + WAYS[h][0], c[1] + WAYS[h][1]
                if n in area.blocked or (c, h) in area.refused:
                    break
                c = n
            steps -= round(steps)
        return c

    def _way(self, ground: _Ground, start: Pos, goal: Pos) -> list[Pos] | None:
        """From point to point of the grid: where he has been, wherever that leads there; else over ground that has been seen and has
        not refused him."""
        a, b = cell(start), cell(goal)
        cost, back, heap, looked = {a: 0.0}, {}, [(math.dist(a, b), a)], 0
        while heap and looked < LARGE:
            _, c = heapq.heappop(heap)
            looked += 1
            if c == b:
                way = [b]
                while way[-1] in back:
                    way.append(back[way[-1]])
                return way[::-1]
            for h, (dx, dy) in WAYS.items():
                if (each := ground.step(c, h)) is None:
                    continue
                n = c[0] + dx, c[1] + dy
                g = cost[c] + each
                if g < cost.get(n, math.inf):
                    cost[n], back[n] = g, c
                    heapq.heappush(heap, (g + math.dist(n, b), n))
        return None

    def _go(self, goal: Pos, leave: bool = False) -> tuple[bool, str]:
        """Walk to a place on this map by the arrow keys, looking all the time where he is. `leave`: it is an exit, so go on from there."""
        a, w = self.atlas, self.win
        w.capture()
        if self._talking:
            return False, "没有走：对话框开着。"
        if not (a.sure and a.pos):
            return False, "没有走：程序不知道人在哪里。"
        area, start, begin = a.area, a.pos, w.now()
        ground = _Ground(area)
        way = self._way(ground, a.pos, goal)
        if not way:
            return False, "没有走：图上找不到路。"
        at, odd = (a.pos, w.seen), 0  # where he was seen last, and when; pictures since in which he seems to be somewhere else
        still, moved, gone, refused, tries, last = a.pos, w.now(), 0, 0, 0, a.pos  # tries: how often he has gone the last steps
        been, there, slide = set(), w.now(), [a.pos]  # been: the spots he has come to, since when no new one; slide: where he has been since he goes another way than the key says
        told = lambda: f"走了 {math.dist(start, last):.0f} 点远，离目标还有 {math.dist(last, goal):.0f} 点{long_way()}"  # noqa: E731
        planned, walked = _length(way), 0.0
        held = None  # what was known when he came to stand; None while he gets on
        heading: int | None = None  # which way he is told to go
        side = ""  # where something was in his way last
        hits: list[tuple[Pos, int]] = []  # and all of it on this stretch of wall: where he stood, which way he went
        felt: set[Pos] = set()  # where he has been since
        since, presses = self._orders[-1][0] if self._orders else -1.0, 0  # since when: before that it may still be the last key
        out: tuple[Pos, float] | None = None  # where he stood when he set out, and when
        stood: Pos | None = None  # where he stood before he took his last steps by the clock

        def long_way() -> str:
            """Nobody sees him walk but those who read this."""
            return f"（绕了远路：本来约 {planned:.0f} 点，实际走了 {walked:.0f} 点）" if walked > 1.6 * planned + 150 else ""

        def no_wall() -> None:
            """It was the game that held him: what has been taken for walls since he stands is taken back."""
            if held:
                area.blocked = {c: t for c, t in area.blocked.items() if c in held[0]}
                area.refused &= held[1]
                area.trail |= held[2]

        def press(h: int | None) -> None:
            nonlocal heading, since, presses, moved, slide, out
            if h == heading:
                return
            if heading is None:
                out = cell(at[0]), w.now()
            if heading is None:
                moved = w.now()
            heading, since, presses, slide = h, w.now(), presses + 1, [at[0]]
            self._keys(KEYS[h] if h is not None else ())

        def shut(c: Pos, h: int) -> None:
            """From here he does not get on this way."""
            nonlocal way, refused, side, held
            held = held or (set(area.blocked), set(area.refused), set(area.trail), w.now())
            dx, dy = WAYS[h]
            if (c, h) in area.refused or (c[0] + dx, c[1] + dy) in area.blocked:
                self._close_gap(area, way or [])
            if dx and dy:
                area.refused.add((c, h))
            else:
                area.trail.discard((c[0] + dx, c[1] + dy))  # somebody may stand there now
                area.blocked[(c[0] + dx, c[1] + dy)] = w.now()
            hits.append((c, h))
            way, refused, side = None, refused + 1, f"{SIDES[h // 45]}边有东西挡着，"

        def anew() -> bool:
            """Look the way up from where he stands."""
            nonlocal ground, way, moved
            ground = _Ground(area, hits, {c for c in felt if math.dist(c, cell(at[0])) >= 4}, refused)
            way = self._way(ground, at[0], goal)
            moved = w.now()
            return bool(way)

        try:
            while w.now() - begin < LONGEST:
                if a.area is not None and a.area is not area:
                    return leave, f"{'到了' if leave else '没走到：途中换了地方，现在在'} {a.area.label}{long_way()}。"
                if self._talking:  # before asking where he is: in 8 of 53 recorded talks that was not known
                    no_wall()  # a story may hold him before the box opens: 0.8 s in a recording
                    return False, f"停下来了：对话框打开了。之前{told()}。"
                if a.sure and a.pos and odd < ODD and not self._likely(area, at, a.pos):
                    odd += 1  # somebody else, or he was found in the wrong place: on by the clock, for some looks
                    w.sleep(LOOK)
                    continue
                if not a.sure or a.pos is None:
                    gone += 1
                    if gone >= GONE:
                        was = heading
                        press(None)
                        if leave and math.dist(last, goal) <= BY_THE_DOOR and self._arrives(area, was or 0):
                            continue
                        if a.sure:
                            return False, f"停下来了：还在 {a.area.label}，但看不出人在画面的哪里。之前{told()}。"
                        no_wall()
                        return False, f"停下来了：认不出现在的画面，可能进了战斗、有剧情，或者到了新地方。之前{told()}。"
                    w.sleep(LOOK)
                    continue
                if odd >= ODD:
                    slide = [a.pos]
                walked += math.dist(at[0], a.pos)
                gone, odd, last, at = 0, 0, a.pos, (a.pos, w.seen)
                if a.pos != still:
                    if presses == 1 and still == start:  # his first step: so late do keys work
                        steps = max(abs(a.pos[0] - still[0]), abs(a.pos[1] - still[1])) / STEP
                        a.late += 0.3 * (min(max(w.seen - since - (steps - 0.5) * PACE, 0.03), 0.25) - a.late)
                    still, moved, held, stood = a.pos, w.seen, None, None
                rests = heading is None and w.seen - since > (SLOW if a.pos == stood else a.late + PACE) and w.seen - moved > 2 * PACE  # he stands, and this is where
                if heading is None and not rests:
                    w.sleep(LOOK)
                    continue
                soon = self._where(area, at, w.now() + a.late)  # where he will be when a key that is pressed now works
                if math.dist(a.pos if rests else middle(soon), goal) <= NEAR * (1 + min(tries // 2, 2)):
                    if leave:
                        if self._out(area, goal, heading or 0):
                            heading, since = None, w.now()
                            continue
                        return False, f"没走到：到了以前出去的地方，可是没有出去。{told()}。"
                    if rests:
                        return True, f"走到了{long_way()}。"
                    press(None)
                    w.sleep(LOOK)
                    continue
                here = cell(a.pos)
                if rests and out:
                    for h in self._hindered(*out, here):
                        shut(here, h)
                    out = None
                if hits and math.dist(middle(here), goal) < min(math.dist(middle(c), goal) for c, _ in hits) - PAST:
                    hits.clear()
                    felt.clear()
                if hits:
                    felt.add(here)
                if (spot := (a.pos[0] // SPOT, a.pos[1] // SPOT)) not in been:
                    been.add(spot)
                    there = w.now()
                elif not leave and side and w.now() - there > TRIES and math.dist(a.pos, goal) <= BESIDE:
                    return True, f"走到了旁边：离那里还有 {math.dist(a.pos, goal):.0f} 点，再近就有东西挡着{long_way()}。"
                elif w.now() - there > AROUND:
                    return False, f"没走到：在这一带来回走了 {AROUND:g} 秒，找不到过去的路{f'，最后一次是{side.split("边")[0]}边过不去' if side else ''}。{told()}。"
                past = heading is None or w.seen - since < a.late + 2 * PACE
                if past:
                    slide = [a.pos]
                elif a.pos != slide[-1]:
                    past = not _off(slide[-1], a.pos, heading)
                    if not past:
                        slide.append(a.pos)
                slid = math.dist(slide[1], slide[-1]) if len(slide) > 2 else 0.0  # the first step may still be from the key before
                ends = w.now() - moved > TICK + LOOK  # in a corner
                if len(slide) > 1 and not past and slid < ALONG and not ends:
                    w.sleep(LOOK)  # on along the wall, if it is one: so all of it is known at once
                    continue
                if len(slide) == 1 or slid < SLID and not ends:
                    slide = [a.pos]
                else:
                    was, by = heading, slide
                    press(None)  # stands still while the way is looked up
                    dx, dy = WAYS[was]
                    known = len(area.refused) + len(area.blocked)
                    hits.append((cell(by[0]), was))
                    for c in _line(by[1:])[: None if ends else -1]:
                        area.refused.add((c, was))
                        if not (dx and dy) and (c[0] + dx, c[1] + dy) not in area.trail:
                            area.blocked[(c[0] + dx, c[1] + dy)] = w.now()
                    refused += 1
                    area.refused.add((cell(by[0]), was))
                    if known + 1 >= len(area.refused) + len(area.blocked):  # hardly anything new: a gap that he cannot hit, two points a look
                        self._close_gap(area, way)
                    way, side, out = None, f"{SIDES[was // 45]}边有斜着的墙挡着，", None
                    continue
                due = self._due(moved, w.seen)
                if sum(n for _, n in due) > STUCK:
                    was = max(due, key=lambda d: d[1])[0]
                    press(None)
                    if a.covered():
                        no_wall()
                        return False, f"停下来了：有个框盖住了画面，多半是有人说话。之前{told()}。"
                    shut(here, was)
                    out, soon = None, here
                if refused >= REFUSED:
                    return False, f"没走到：{side}试了 {refused} 次过不去。{told()}。"
                if way is None and not anew():
                    if held and w.now() - held[3] < HOLDS:
                        w.sleep(LOOK)  # is it the game that holds him? Then something comes up soon
                        continue
                    return False, f"没走到：{side}图上没有别的路。{told()}。"
                if hits and heading is not None and w.seen - since < a.late + 2 * PACE:
                    w.sleep(LOOK)  # by a wall one thing after the other: does he get on this way?
                    continue
                if hits and min(math.dist(c, soon) for c in way) > 1.5:
                    way = self._way(ground, middle(soon), goal) or way  # not back to where he should have turned
                    soon = self._where(area, at, w.now() + a.late)  # on a large map that takes up to 0.4 s
                way = way[min(range(min(len(way), AHEAD)), key=lambda i: (math.dist(way[i], soon), -i)) :]
                line = ground.straight(soon, way, heading)
                if line is None:  # beside the way, and from here it does not go on like that
                    press(None)
                    way = None
                    continue
                turned, steps, then = line
                if heading is not None and abs((turned - heading + 180) % 360 - 180) > 90:
                    press(None)  # back again: from where he stands, or he swings to and fro
                    way = None
                    continue
                if rests and not hits and (legs := ground.last(soon, way)):
                    tries, stood = tries + 1, a.pos
                    for h, n in legs:
                        press(h)
                        end = w.now() + max(n, 1.3) * PACE
                        while end - w.now() > 2 * LOOK:
                            w.sleep(LOOK)
                        w.wait(end - w.now())
                    press(None)
                    w.sleep(LOOK)
                    continue
                press(turned)
                if steps * PACE < TICK and not hits:
                    w.wait(max(steps, 1.3) * PACE)
                    press(then)
                w.sleep(LOOK)
            return False, f"没走到：已经走了 {LONGEST:g} 秒，先停一下。{told()}。"
        finally:
            self._keys()

    def _hindered(self, c: Pos, t: float, here: Pos) -> set[int]:
        """He set out from c at this time and stands here now: which ways does he not get on from here, if that can be told?"""
        ends = [*self._orders[1:], (self.win.now(), None)]
        ways = [(h, (end - begin) / PACE) for (begin, h), (end, _) in zip(self._orders, ends) if begin >= t and h is not None]
        if here == c:
            return {h for h, _ in ways}
        (h, n), done = ways[0], max(abs(here[0] - c[0]), abs(here[1] - c[1]))
        return {h} if len(ways) == 1 and done < n - 2 and here == (c[0] + done * WAYS[h][0], c[1] + done * WAYS[h][1]) else set()

    _orders: list[tuple[float, int | None]] = []  # when the keys were changed, and which way he has been told to go since

    def _likely(self, area: Area, at: tuple[Pos, float], p: Pos) -> bool:
        """Can he have come here since he was seen there? He may also have been held up on the way."""
        (x, y), (u, v), (i, j) = cell(at[0]), self._where(area, at, self.win.seen), cell(p)
        return min(x, u) - STRAY <= i <= max(x, u) + STRAY and min(y, v) - STRAY <= j <= max(y, v) + STRAY

    def _close_gap(self, area: Area, way: list[Pos]) -> None:
        if fresh := next((c for c in way[1:] if c not in area.trail), None):
            area.blocked[fresh] = self.win.now()

    def _arrives(self, area: Area, heading: int) -> bool:
        """He has gone out of this area: does another one come up? One he has never been to is known only once he has walked in it."""
        now, on = self.win.now, self.win.now() + STRANGE
        end = now() + LOADS
        while now() < end and self.atlas.area in (None, area) and not self._talking:
            if self._dark:
                on = now() + STRANGE
            elif self.atlas.area is None and now() > on:
                self._keys(KEYS[heading])
                self.win.sleep(8 * LOOK)
                self._keys()
                on = end
            self.win.sleep(LOOK)
        return self.atlas.area not in (None, area)

    def _out(self, area: Area, goal: Pos, heading: int) -> bool:
        """He stands where he once went out of this area: on from there, the way he went then, or one near it, each time from where the
        exit is. False: no way leads out. If somebody begins to talk it stops trying, and `_go` tells."""
        a, w = self.atlas, self.win
        first = area.heads.get(cell(goal), heading)
        for h in [(first + turn) % 360 for turn in (0, 45, -45, 90, -90)]:
            if h != first and a.pos and math.dist(a.pos, goal) > NEAR:  # the way before has led him along the wall
                back, _ = self._go(goal)
                if self._talking or a.area is not area:
                    return True
                if not back:
                    return False
            self._keys(KEYS[h])
            end = w.now() + OUT
            while w.now() < end and a.sure and a.area is area and not self._talking:
                w.sleep(LOOK)
            self._keys()
            if self._talking:
                return True
            if (not a.sure or a.area is not area) and self._arrives(area, h):
                return True
        return False

    def _place(self, x: float, y: float) -> tuple[Area, Pos] | None:
        """What a point of the map shown last stands for."""
        if not self._shown:
            return None
        area, (x0, y0), by = self._shown
        return area, (round(x / by) + x0, round(y / by) + y0)

    def _walk_on_map(self, a: dict) -> Report:
        found = self._place(a["x"], a["y"])
        if not found:
            return Report("没有走：请先用 view_map 看大地图。", ok=False)
        area, p = found
        if area is not self.atlas.area:
            return Report(f"没有走：上一次看的是 {area.label} 的大地图，人不在那里。", ok=False)
        return self._told_walk(*self._go(p))

    def _told_walk(self, ok: bool, text: str) -> Report:
        self.settle()
        return Report(text, ok=ok)

    def _next(self, goal: int, tried: set[tuple[int, Pos]]) -> tuple[Pos, int, int] | None:
        """The exit to take next on the way to this area, where it leads, and how many exits there are on that way. One he has gone through before one where he only came
        in, and a near one before a far one."""
        at, first = self.atlas, {}
        line, seen = [at.area.id], {at.area.id}
        for i in line:
            here = i == at.area.id
            exits = self.atlas.areas[i].exits.items()
            for c, (to, _) in sorted(exits, key=lambda e: (e[0] in at.areas[i].back, math.dist(middle(e[0]), at.pos) if here else 0)):  # noqa: B023
                if to in seen or to not in at.areas or (i, c) in tried:
                    continue
                seen.add(to)
                line.append(to)
                first[to] = (c, to, 1) if here else (*first[i][:2], first[i][2] + 1)
        return first.get(goal)

    def _travel(self, a: dict) -> Report:
        at, name = self.atlas, a["place"].strip()
        self.win.capture()
        if not (at.sure and at.pos):
            return Report("没有走：程序不知道人在哪里。", ok=False)
        goal: Pos | None = None
        area = self._find(name)
        if area is None:
            of = [x for x in at.areas.values() if name in x.marks]
            area = at.area if at.area in of else of[0] if of else None
            goal = area.marks[name] if area else None
        if area is None:
            return Report(f"没有走：没有叫“{name}”的标记或地方。", ok=False)
        said, tried = "", set()
        shut: tuple[str, int] | None = None  # the place he has not got to from here, and how many exits the way through it had
        while at.area is not area:
            here, hop = at.area, self._next(area.id, tried)
            if hop is None:
                return self._told_walk(False, f"{said}没走到：别的出口也不知道了。" if said else f"没有走：还不知道从 {here.label} 怎么去 {area.label}。")
            c, to, exits = hop
            if shut and exits > shut[1]:  # the player would find him in places he never asked for: from one beside it he went two back
                return self._told_walk(False, f"{said}停在 {here.label}：去 {shut[0]} 的出口没走通，别的路要多绕几个地方，没有去绕。")
            ok, text = self._go(middle(c), leave=True)
            there = at.area is area
            said += text
            if at.sure and at.area is not here and not at.pos and not self._talking:  # a step or two on, then he is known
                self._keys(KEYS[here.heads.get(c, 0)])
                self.win.sleep(5 * LOOK)
                self._keys()
            self.settle()
            if not (at.sure and at.pos and at.area) or self._talking or len(tried) >= DOORS:
                if there or at.sure and at.area is area:  # a story may begin at the door
                    if goal and not (at.sure and at.pos):
                        return self._told_walk(False, said + "停下来了：到了那里，还没走到标记。")
                    break
                why = "停下来了：对话框打开了。" if self._talking else "没走到。" if at.sure else "停下来了：认不出画面，可能开始了剧情或战斗。"
                return self._told_walk(False, said + ("" if "停下来了" in said or "没" in said else why))
            if at.area is here:  # not through this one
                tried.add((here.id, c))
                shut = at.areas[to].label, exits
                if "没有出去" in text and any(i == to and q != c for q, (i, _) in here.exits.items()):
                    here.shut(c)
                    at._touch(here)
            else:
                shut = None
                if at.area.id != to:
                    tried.add((here.id, c))
        if goal:
            ok, text = self._go(goal)
            return self._told_walk(ok, said + text)
        return self._told_walk(True, said or f"已经在 {area.label}。")

    def _mark(self, a: dict) -> Report:
        at = self.atlas
        if not at.sure or not at.pos and "x" not in a:
            return Report("没有记下：程序不知道人在哪里。", ok=False)
        at.area.marks[a["name"]] = (round(a["x"]) + at.view[0], round(a["y"]) + at.view[1]) if "x" in a and "y" in a else at.pos
        at._touch(at.area)
        return Report(f"已在 {at.area.label} 标记“{a['name']}”。")

    def _name(self, a: dict) -> Report:
        if not self.atlas.area:
            return Report("没有记下：现在这个画面不在大地图上。", ok=False)
        self.atlas.area.name = a["name"]
        self.atlas._touch(self.atlas.area)
        return Report(f"这里命名为“{a['name']}”。")

    def _other(self, a: dict) -> Report:
        at, name = self.atlas, a["place"].strip()
        if not at.sure or not at.area or not name:
            return Report("没有记下：" + ("要写这一处的名字。" if at.sure and at.area else "现在这个画面不在大地图上。"), ok=False)
        here, there = at.area, self._find(name)
        if there is here:
            return Report(f"没有记下：现在就认作 {here.label}。", ok=False)
        if there and not any(x is there for x in at.twins(here)):
            return Report(f"没有记下：{there.label} 是另一幅画面，和这里不一样。", ok=False)
        doors = [(x, self._find(x)) for x in a.get("exits", []) if x.strip()]
        for x, d in doors:
            if d is None or not any(i == d.id for i, _ in here.exits.values()):
                return Report(f"没有记下：{here.label} 的图上没有通到“{x}”的出口。", ok=False)
        now = at.apart(name, there, [d for _, d in doors])
        to = "、".join(dict.fromkeys(at.areas[i].label for i, _ in now.exits.values() if i in at.areas))
        return Report(f"这里{'改认作' if there else '另开了一张大地图：'} {now.label}，和 {here.label} 分开。" + (f"它的出口通到：{to}。" if to else "它还没有出口。"))

    def tools(self) -> list[Tool]:
        spot = {"x": NUM, "y": NUM}
        return [
            *super().tools(),
            Tool("read_dialogue", "读对话", f"把开着的对话一句句读完：每句等字出齐、黄色小花出现，留下画面，再按一次空格。各句和中途出现的橙色提示（如“得到……”）按顺序给你看。对话框消失 wait 秒没有再出现（不填是 {AWAIT:g}，最多 {LONGEST_WAIT:g}）就停。"
                 f"字不再增加后 {TYPED:g} 秒还没有小花、提示 {TYPED:g} 秒不消失、按了空格翻不过去，或翻满 most 句（不填是 {MOST}，也是上限），也会停下来说明是哪一种。没有小花就不按键。它不会去搭话：开始时没有对话框，等 wait 秒，等不到就不按键。",
                 {"wait": NUM, "most": INT}, self._read_dialogue, [], move=True),
            Tool("view_map", "看地图", "看走过的地方拼成的大地图，和画面上看到的一样，只是缩小了。绿点是走过的地方，红点是走不过去的地方，黄点是现在的位置，蓝点是出口。不填 area 就看现在这里的，也可以写别处的名字或编号。",
                 {"area": STR}, self._view, [], picture=lambda: self._large),
            Tool("walk_on_map", "按地图走", "走到上一张 view_map 大地图上的某个位置。优先沿走过的地方走，没走过的地方直接朝那边走，被挡住会绕，挡得越多越只走走过的地方，绕不过去，或者来回走了一阵都没走到新的地方，就停下来，说明哪一边过不去。对话框打开、看不出人在哪里、认不出画面（如进了战斗）或换了地方也会停，并说明是哪一种；被对话框或认不出的画面打断时，人停住那一阵记下的红点会撤掉。对话框开着时不走。", spot, self._walk_on_map, move=True),
            Tool("travel_to", "前往", "前往一个标记，或者一个已经起了名字的地方，沿走过的路和出口走，可以隔着好几个地方。一个出口走不通时，只换不用多绕地方的出口；没有就停在那里，说明是去哪里的出口没走通。中途停下的情形和 walk_on_map 一样。", {"place": STR}, self._travel, move=True),
            Tool("mark_place", "做标记", "给大地图上的一个位置起名记住：人所在的地方，或当前画面里的 (x, y)。", {"name": STR, **spot}, self._mark, ["name"], picture=False),
            Tool("name_area", "给地方命名", "给现在这张大地图起名。", {"name": STR}, self._name, picture=False),
            Tool("other_place", "另一处", "告诉程序：人现在所在的地方不是它报的那一处，只是画面一样。place 写这一处的名字：已经有一处画面一样的叫这个名字（或编号），就改认作它；没有就另开一张大地图，绿点和红点照抄，标记不抄。刚才走进来的那个出口改成通到这一处。"
                 "exits 写原来那张图上还有哪些出口其实属于这一处，填它们通到的地方的名字或编号，会移过来，对面回来的出口也跟着改；不填就不移。",
                 {"place": STR, "exits": {"type": "array", "items": STR}}, self._other, ["place"], picture=False),
        ]  # fmt: skip
