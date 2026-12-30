"""What the program can do in 《仙剑奇侠传三》: put the small map of the game together to large ones, walk by them, and read talks."""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from pal_llm import kit
from pal_llm.kit import INT, NUM, STR, Report, Tool
from pal_llm.pictures import changed, font, rulers, strips

from .atlas import FLOOR, HERO, ROOM, SAME_EXIT, SIZE, SOLID, WALL, Area, Atlas, Link, Pieces, Pos, acted, asks, heading, is_open, pointed_at, sign, talks, turn, walks

COLOURS = np.array([[0, 0, 0], [44, 66, 104], [205, 122, 44], [12, 92, 98]], np.uint8)  # of the codes UNSEEN, FLOOR, WALL, SOLID on our maps
GREEN, YELLOW, PINK, BLUE, WHITE, VIOLET = (96, 214, 110), (255, 225, 0), (255, 110, 210), (130, 214, 255), (255, 255, 255), (190, 120, 255)
CHART, ZOOM = (480, 320), 2  # of the map around the hero in the recording: px of the small map, and how much it is enlarged
LARGEST = (1240, 860)  # of the map for the player
ARROWS = {"up", "down", "left", "right"}
KEYS = {0: ("up",), 45: ("up", "right"), 90: ("right",), 135: ("down", "right"), 180: ("down",), 225: ("down", "left"), 270: ("left",), 315: ("up", "left")}
NOWHERE = 500, 470  # where the cursor is in nobody's way
LOOK = 0.06  # s between two looks while he walks
THERE = 4  # px from the goal at which he has arrived
AHEAD = 14  # px along the way to steer for
APPEAR = 6.0  # s until the small map is there again after he has gone to another place: 2 to 4 as a rule
STUCK = 0.7  # s without getting on
BESIDE, PAST = 0.4, 8  # s for each of the two ways beside the one that does not get him on: he takes a step of 5 px every 0.12 s; and px from there after which the nearest one is taken again. Without them he pushed against an edge for 24 s in the cave of 璧山, with the way free 45 degrees beside it
BEFORE = 6  # px before him in which a wall on the map stops him: a step of 5, and half of him
OFF_WAY = 5  # px beside the way: then it is looked up anew from where he is. At the pier of 渝州北部 he was 6 and 7 off, with its rail in between. On 12 walks that went well 5 at most in nine of ten looks, 6 at the very most, and there it costs no more than another look at the map
FORGET = 1200.0  # s after which he may try again where a way that was free on the map did not let him through
AROUND, CIRCLING = 8, 6.0  # px, s: moving, but so long no farther from one place, he only goes to and fro. 5.8 at most on walks that went well, 11.8 to 38.8 on six that got nowhere
TRIES = 5  # places on the way that refuse him before he gives up
NO_NEARER = 2  # other ways in a row that end no nearer to the goal than one before them: then no more are tried. One such way was needed in the cave of 璧山, where the ends were 134, 15, 9 and 35 px off before he got there; 35, 66, 87, 119, 141, 165 led nowhere
LONGEST = 40.0  # s of walking in one action
FARTHEST = 75.0  # s of finding the way in one action
SAME_END, MOVED = 14, 45  # px between two places where it goes on that are the same one; if it is nearer to that than to where he was going
IN_VIEW = 125  # px to the corner of what he sees
EVERY, PAGES = 3.0, 6  # a picture from the way every so many s, and how many of them the player gets at most
JUMPS = 3  # tries at a place where he has jumped before; 1.6 s are enough for each
LEAN, BACK, JUMP, SETTLE = 0.7, 0.4, 2.0, 0.3  # s: without getting on, so he stands at the edge and faces the other side (with 0.3 he let go some steps before it and jumped on the spot); a step back; to wait for him to be there; to land
PASSING, APART = 100, 5000  # px that going through an exit counts for, as the next place has to be loaded, 2 to 4 s; and a stretch that cannot be walked on the map: farther than any place is wide
CROSS = 3.0  # s at most to walk to the edge, or over a place that looks like a wall on the map but is none
PATH = 60  # looks that are kept to learn from where he has crossed over
AWAY = 10  # looks without the small map: it was more than a flicker
GONE = 6  # looks in a row without the small map: something else is on the screen
# --- reading talks
ASIDE = 400, 420  # where the cursor hides neither words, nor the sign ▼, nor choices
BOX = 109, 151  # rows of a page for the player: from so many above the sign, and how many. The box is 141 high
MOST = 20  # presses in one action
AWAIT, LONGEST_WAIT = 6.0, 20.0  # s without a box until the talk is taken for over: 5.7 at most between two pages where he could not be moved, in all but 5 of 135 cases
FADING = 0.15  # s to let the portrait come out; the words are complete at once
FREE = 1.0  # s with the portrait of the hero in the corner: he can be moved. It may flash up for 0.3 s between two pages
LOST = 1.5  # s after a press with the page still there: the key was lost. Otherwise the box closes at once, for 0.3 s at least
# --- orders in a fight
LATE = 0.3  # s more to look for one that is only now being followed: he left the bar 0.15 to 0.38 s after the click, and a picture that is still for 0.25 s ends the step
# --- walking by a click on the ground
GLANCE = 0.12  # s between two pictures that are compared
RESTS = 0.6  # share of the tiles of the view that stay as they are while he stands: 0.72 and more, on a pier with water all around; as he walks 0.25 at most, but 0.55 along a hall of dark boards
SETS_OFF = 1.5  # s for the view to begin to follow him: 0.1 to 0.4 as a rule, 1.0 where he first crossed half a room before it did
RESTED = 0.5  # s without the view following him: he has stopped
WALKS, LONGEST_WALK = 10.0, 20.0  # s until it is told that he has not stopped
OTHER = 0.33  # of the picture above the box: 0.18 at most between pages while the view stays, 0.48 and more when it moves or the place changes


# --- the picture in a window twice as large (see adapter/README.md)
# There the game enlarges its boxes, portraits and small map from pictures made for 800 x 600: of every point an eighth goes to
# either side once it is halved again. This takes it back. The mean difference from the old picture falls from 17 to 4 at the
# sign of a box and from 26 to 6 at a portrait; before that no box was recognised at all, and thin walls were gone from the small map.
UNBLUR = ImageFilter.Kernel((3, 3), (np.outer((-0.2, 1.4, -0.2), (-0.2, 1.4, -0.2))).ravel().tolist(), 1)


HOW = {"jump": "跳", "click": "点着过去", "door": "穿过屋子", "walk": "走"}  # of Link.how
SIDES = ("上", "右上", "右", "右下", "下", "左下", "左", "左上")


class _Watched:
    """The game window; every picture that is taken of it goes to the maps as well, also those in between while time goes by."""

    def __init__(self, win, see):
        self._win, self._see = win, see
        self.at: tuple[float, float] | None = None  # the cursor, as far as we know
        self.how = "walk"  # what moves him just now, see Link.how
        self.held: set[str] = set()  # the keys that are down
        self.steady = False  # none has gone down or up since the last picture

    def __getattr__(self, name):
        return getattr(self._win, name)

    def capture(self) -> np.ndarray:
        f = self._win.capture()
        self._see(f)
        self.steady = True
        return f

    def click(self, x: float, y: float, button: str = "left", *a, **k) -> None:
        self.at, self.how = (x, y), "jump" if button == "right" else "click"
        self._win.click(x, y, button, *a, **k)

    def key_down(self, key: str) -> None:
        self.how, self.steady = "walk", self.steady and key in self.held
        self.held.add(key)
        self._win.key_down(key)

    def key_up(self, key: str) -> None:
        self.steady &= key not in self.held
        self.held.discard(key)
        self._win.key_up(key)

    def point(self, x: float, y: float, *a, **k) -> np.ndarray:
        self.at = x, y
        return self._win.point(x, y, *a, **k)

    def drag(self, a, b, *r, **k) -> None:
        self.at = tuple(b)
        self._win.drag(a, b, *r, **k)

    def sleep(self, seconds: float) -> None:
        end = self._win.now() + seconds
        while (left := end - self._win.now()) > 0:
            self._win.sleep(min(LOOK, left))
            if end - self._win.now() > LOOK / 2:
                self.capture()


class Kit(kit.Kit):
    facts = {
        "map": "左下角有没有一张带边框的方形小地图（中间有黄色箭头），而且没有被别的东西盖住？",
        "talk": "画面底部有没有一个横贯画面的深色对话框？",
        "choice": "画面正中有没有一个蓝边的深色方框，里面列着带编号的选项？",
    }
    failed = ("没有走", "没走到", "没有记下")
    film = direct = True

    @classmethod
    def native(cls, img: Image.Image) -> np.ndarray:
        """Always 800 x 600, whatever multiple of it the window is."""
        if (by := img.width // 800) < 2:
            return super().native(img)
        f = np.asarray(img.convert("RGB").reduce(by).filter(UNBLUR))
        return np.concatenate((f[:, :1], f[:, :-1]), axis=1)  # the boxes lie one point further to the right in the window of 800 x 600

    def __init__(self, win, info=None, state_dir: Path | None = None):
        self.atlas = Atlas(state_dir / "maps" if state_dir else None)
        self._path: list[tuple[Pos, str]] = []  # where he has just been in this area, look by look, and what moved him
        self._lost = 0  # looks without knowing where he is
        self._looked = 0.0  # when the last one was
        super().__init__(_Watched(win, self._look), info, state_dir)
        self._shown: tuple[Area, tuple[float, float], float] | None = None  # the map the player has seen last: which, where its corner lies, how much enlarged
        self._saved = 0

    # --- shortcuts --------------------------------------------------------------------------------------------------------------
    _emptied: np.ndarray | None = None  # the first picture since the last mark on which nobody waits for an order in a fight
    _between: np.ndarray | None = None  # the same between the last two marks

    def mark(self) -> np.ndarray:
        f = super().mark()
        self._between, self._emptied = self._emptied, None
        return f

    def same(self, a, b) -> bool:
        """An order in a fight did something, though he runs off, strikes and is back within the second in which it is watched what moves by
        itself: so it was with 45 of 75 last steps. The next one may be waiting by the end, so the pictures in between tell."""
        given = lambda seen: seen is not None and acted(a, seen)  # noqa: E731
        if given(self._between) or not super().same(a, b):
            return False
        if turn(a):
            self.win.sleep(LATE)
        return not given(self._emptied)

    def _look(self, frame: np.ndarray) -> None:
        if self._emptied is None and turn(frame) is False:
            self._emptied = frame
        a = self.atlas
        area, rooms, loaded = a.area, a._indoors, a._loads
        now = self.win.now()
        since, self._looked = now - self._looked, now
        if not a.look(frame, since, self.win.steady and not self.win.held.isdisjoint(ARROWS)):
            self._lost += 1
            return
        house = self._lost >= AWAY and rooms >= ROOM and not loaded
        carried = self._path and not house and (self._lost >= AWAY or math.dist(self._path[-1][0], a.pos) > 25)
        if a.area is not area or carried or loaded:
            self._path = []
        self._lost = 0
        if a.area.blocked:
            a.area.blocked = {p: t for p, t in a.area.blocked.items() if math.dist(p, a.pos) > 2}  # so it is free after all
        self._path = [*self._path[-PATH:], (a.pos, "door" if house else self.win.how if self._path else "walk")]

    # --- seeing ---------------------------------------------------------------------------------------------------------------
    @classmethod
    def see(cls, frame: np.ndarray) -> dict:
        return {"map": is_open(frame), "talk": talks(frame) if frame.shape[:2] == (600, 800) else False, "choice": asks(frame)}

    def sheet(self, pages: list[np.ndarray]) -> Image.Image:
        """Pages of a talk in full: what stays the same on them, such as the name, matters too."""
        return strips(pages, whole={p.shape for p in pages if len(p) == BOX[1]})

    def describe(self) -> str:
        a = self.atlas
        if not a.sure:
            f = self.win.capture()
            if is_open(f):
                return ""
            shut = heading(f) is not None and walks(f) and not talks(f)  # the compass is there, but no map
            return "（小地图没有开着，大地图不更新。点左下角的司南能打开它。）" if shut else "（画面上没有小地图，大地图这会儿不更新。）"
        near = [(math.dist(p, a.pos), f"标记“{n}”") for n, p in a.area.marks.items()]
        beside = min(near, default=(99, ""))
        return f"大地图：{a.area.label}，位置 {a.pos}" + (f"，就在{beside[1]}旁边" if beside[0] <= 12 else "") + "。"

    def opening(self) -> str:
        a = self.atlas
        a.look(self.win.capture())
        known = [f"{x.label}" + (f"（标记：{'、'.join(x.marks)}）" if x.marks else "") for x in a.areas.values()]
        return "\n".join(filter(None, [self.describe(), "已有的大地图：" + "；".join(known) if known else ""]))

    def fresh(self) -> bool:
        return not self.atlas.areas

    # --- the game is held -----------------------------------------------------------------------------------------------------
    def idle(self) -> None:
        if self._path and self.atlas.area and self.atlas.area.learn(self._path):
            self.atlas.changed += 1
            self._path = self._path[-1:]
        self.atlas.settle()
        self.remember()

    def remember(self) -> None:
        if self.atlas.changed != self._saved:
            self._saved = self.atlas.changed
            self.atlas.save()

    # --- for the recording ------------------------------------------------------------------------------------------------------
    def here(self):
        return (self.atlas.area.id, self.atlas.pos) if self.atlas.area else None

    def chart(self):
        area, pos = self.atlas.area, self.atlas.pos
        if not area:
            return None

        def draw() -> tuple[np.ndarray, dict]:
            w, h = CHART
            codes, (cx, cy) = area.codes, area.origin
            x0, y0 = pos[0] + cx - w // 2, pos[1] + cy - h // 2
            crop = np.pad(codes, ((h, h), (w, w)))[y0 + h : y0 + 2 * h, x0 + w : x0 + 2 * w]
            at = lambda p: [(p[0] - pos[0] + w // 2) * ZOOM, (p[1] - pos[1] + h // 2) * ZOOM]  # noqa: E731
            inside = lambda ps: [at(p) for p in tuple(ps) if abs(p[0] - pos[0]) < w // 2 and abs(p[1] - pos[1]) < h // 2]  # noqa: E731
            names = {i: x.name or x.label for i, x in list(self.atlas.areas.items())}
            info = {
                "walked": inside(area.trail),
                "blocked": [],
                "marks": [[at(p), n] for n, p in tuple(area.marks.items())],
                "exits": [[at(p), i] for p, (i, _) in tuple(area.exits.items())],
            }
            return np.repeat(np.repeat(COLOURS[crop], ZOOM, 0), ZOOM, 1), {"area": area.id, "label": area.name, "pos": pos, "names": names, **info}

        return (area.id, pos, len(area.marks), len(area.exits), area.name, self.atlas.changed), draw

    # --- the large map --------------------------------------------------------------------------------------------------------------
    def _draw(self, area: Area) -> tuple[Image.Image, str]:
        """The whole map of this place, and in words what is marked on it."""
        ys, xs = np.nonzero(area.codes)
        x0, x1, y0, y1 = xs.min() - 6, xs.max() + 7, ys.min() - 6, ys.max() + 7
        by = max(1.0, min(4.0, LARGEST[0] / (x1 - x0), LARGEST[1] / (y1 - y0)))
        picture = COLOURS[np.pad(area.codes, 8)[y0 + 8 : y1 + 8, x0 + 8 : x1 + 8]]
        im = Image.fromarray(picture).resize((round((x1 - x0) * by), round((y1 - y0) * by)), Image.Resampling.NEAREST)
        self._shown = area, (x0 - area.origin[0], y0 - area.origin[1]), by
        d, f = ImageDraw.Draw(im), font(15)
        on = lambda p: ((p[0] - self._shown[1][0] + 0.5) * by, (p[1] - self._shown[1][1] + 0.5) * by)  # noqa: E731
        name = lambda p: "({:.0f}, {:.0f})".format(*on(p))  # noqa: E731

        def spot(p: Pos, colour, r: float, text: str = "") -> None:
            x, y = on(p)
            d.ellipse((x - r, y - r, x + r, y + r), fill=colour, outline=(0, 0, 0))
            if text:
                d.text((x + r + 2, y - 10), text, font=f, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))

        for p in area.trail:
            x, y = on(p)
            d.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=GREEN)
        lines, here = [], area is self.atlas.area
        ends = area.all_ends(self.atlas.pos if here else area.trail[-1])
        for p in ends:
            spot(p, YELLOW, 4)
        for p in area.doors:
            spot(p, PINK, 5)
        for x in area.links:
            d.line((*on(x.start), *on(x.end)), fill=VIOLET, width=4)
        for p, (i, _) in area.exits.items():
            spot(p, BLUE, 5, "→" + self.atlas.areas[i].label)
        for n, p in area.marks.items():
            spot(p, WHITE, 5, n)
        if here:
            x, y = on(self.atlas.pos)
            d.polygon([(x, y - 10), (x + 8, y + 8), (x, y + 3), (x - 8, y + 8)], fill=(255, 60, 60), outline=WHITE)
            lines.append(f"你在 {name(self.atlas.pos)}" + ("" if self.atlas.sure else "（小地图不在画面上，这是最后知道的位置）"))
        lines += [f"标记“{n}” {name(p)}" for n, p in area.marks.items()]
        lines += [f"出口 {name(p)} → {self.atlas.areas[i].label}" for p, (i, _) in area.exits.items()]
        if area.doors:
            lines.append("进出过的房门 " + "、".join(map(name, area.doors)))
        if area.links:
            lines.append("去过的跨层处 " + "、".join(f"{name(x.start)}→{name(x.end)} {HOW[x.how]}" for x in area.links))
        if ends:
            lines.append("还没看完的方向 " + "、".join(map(name, ends[:14])))
        return rulers(im), f"{area.label} 的大地图。" + "；".join(lines) + "。"

    def _view(self, a: dict) -> Report:
        area = self.atlas.area
        if which := str(a.get("area", "")).strip().strip("#"):
            area = next((x for x in self.atlas.areas.values() if which in (str(x.id), x.name, x.label.strip("#"))), None)
        if area is None:
            self._large = None
            return Report("还没有这张大地图。" if which else "还没有大地图：小地图要开在画面上，程序才拼得出来。", ok=False)
        self._large, text = self._draw(area)
        return Report(text)

    _large: Image.Image | None = None

    def _place(self, x: float, y: float) -> tuple[Area, Pos] | None:
        """What a point of the map shown last stands for."""
        if not self._shown:
            return None
        area, (x0, y0), by = self._shown
        return area, (round(x / by - 0.5 + x0), round(y / by - 0.5 + y0))

    def _off(self) -> None:
        """Take the cursor off the compass, the small map and the portrait: while it rests on them he does not listen to the keys, and on
        the small map it hides a part. After a fight it may lie there, at (88, 405), wherever we have sent it last: so look as well."""
        x, y = self.win.at or (0, 600)
        if (x < 225 and y > 380) or (x > 720 and y < 105) or pointed_at(self.win.capture()):
            self.win.point(*NOWHERE, 0.1)

    def hold(self, keys: list[str], seconds: float, pictures: int = 0) -> Report:
        if not ARROWS.isdisjoint(keys):
            self._off()
        return super().hold(keys, seconds, pictures)

    # --- walking by it ----------------------------------------------------------------------------------------------------------------
    def _keys(self, keys: tuple[str, ...] = ()) -> None:
        """Hold just these arrow keys down from now on."""
        for k in self._down:
            if k not in keys:
                self.win.key_up(k)
        for k in keys:
            if k not in self._down:
                self.win.key_down(k)
        self._down = keys

    _down: tuple[str, ...] = ()
    _turned = 0.0  # which way the view looked last

    def _head(self, angle: float, frame: np.ndarray) -> None:
        """Hold the keys that take him this way, in degrees from north to the east, however the view is turned."""
        north = heading(frame)
        self._turned = self._turned if north is None else north
        self._keys(KEYS[round((angle - self._turned) % 360 / 45) % 8 * 45])

    def _sides(self, angle: float) -> list[float]:
        """The keys know eight ways only. The two beside the one that `_head` takes for this angle, the nearer one first."""
        way = (angle - self._turned) % 360 / 45
        side = 1 if way > round(way) else -1
        return [(self._turned + 45 * (round(way) + n)) % 360 for n in (side, -side)]

    def _clear_of(self, area: Area, p: Pos, angle: float) -> float:
        """The way to head for so that the keys do not push him against a wall right before him: this one, or the nearer one beside it if
        only that is free. In the cave of 璧山 an edge pushed him back by 5 px whenever he came up along it, for 50 s."""
        def free(way: float) -> bool:
            x, y, a = p[0] + area.origin[0], p[1] + area.origin[1], math.radians(way)
            band = [(d, s) for d in range(2, BEFORE + 1) for s in (-2, 0, 2)]  # he is some 4 px wide, and the small map slides by 5 px
            return all(area.codes[round(y - d * math.cos(a) + s * math.sin(a)), round(x + d * math.sin(a) + s * math.cos(a))] <= FLOOR for d, s in band)

        nearest = self._turned + 45 * round((angle - self._turned) % 360 / 45)
        side = self._sides(angle)[0]
        return side if not free(nearest) and free(side) else angle

    _start: Pos | None = None  # where the action began, if `_go` is only a part of it: how far he has gone is told from there

    def _go(self, goal: Pos) -> tuple[bool, str]:
        """Walk to a place in this area, also on another level if he has been across before. Returns (are we there?, what happened)."""
        a, w = self.atlas, self.win
        w.capture()
        begin, said, start = w.now(), "", self._start or a.pos
        nearest, worse = math.inf, 0  # how far from the goal the ways so far have ended, and how many since then were no better
        while True:
            area, blocked = a.area, len(a.area.blocked) if a.area else 0
            for link in area.route(a.pos, goal) if a.sure else ():
                if w.now() - begin > FARTHEST:
                    return False, f"{said}没走到：已经走了很久，先停一下，再走一次就接着走。"
                ok, text = self._on_foot(link.start, start)
                if ok:
                    ok, text = self._cross(link)
                    said += text
                if not ok:
                    break
            else:
                ok, text = self._on_foot(goal, start)
                said += text
            if ok:
                return True, said
            said += "" if text in said else text
            # Something in the way that the map does not show: is there another way, now that we know of it?
            if not (a.sure and a.area is area and len(area.blocked) > blocked and w.now() - begin < FARTHEST and (area.route(a.pos, goal) or area.way(a.pos, goal)[1])):
                return False, said
            left = math.dist(a.pos, goal)
            nearest, worse = (left, 0) if left < nearest - 2 else (nearest, worse + 1)
            if worse >= NO_NEARER:
                return False, f"{said}图上还有别的路，可是连换 {NO_NEARER} 条都没有更近，不再试了；停得最近的一次离目标 {nearest:.0f} 格。"
            said += "换一条路。"

    def _cross(self, link: Link) -> tuple[bool, str]:
        """From one level to the other, as he has done before. He stands at its start."""
        a, w, area = self.atlas, self.win, self.atlas.area
        way = math.degrees(math.atan2(link.end[0] - link.start[0], link.start[1] - link.end[1]))
        if link.how in ("click", "door"):
            side = SIDES[round((way - (heading(w.capture()) or 0)) % 360 / 45) % 8]
            what = "点一下东西才能过去的地方（比如木柱、梯子），东西在他的" if link.how == "click" else "要穿过屋子的地方，门就在旁边，对面在他的"
            return False, f"停下来了：到了{what}{side}方。你自己过去，到了对面再接着走。"

        def across() -> bool:
            return a.sure and a.area is area and math.dist(a.pos, link.end) < math.dist(a.pos, link.start) and math.dist(a.pos, link.start) > 4

        def push(angle: float, seconds: float) -> None:
            begin = moved = w.now()
            still = a.pos
            try:
                while w.now() - begin < seconds and w.now() - moved < LEAN and not across():
                    self._head(angle, w.capture())
                    w.sleep(LOOK)
                    if math.dist(a.pos, still) >= 2:
                        still, moved = a.pos, w.now()
            finally:
                self._keys()

        for _ in range(JUMPS):
            push(way, CROSS)
            if link.how == "jump" and not across():
                turned = math.radians(way - self._turned)
                w.click(400 + 130 * math.sin(turned), 300 - 110 * math.cos(turned), "right")
                begin = w.now()
                while w.now() - begin < JUMP and not across():
                    w.sleep(LOOK)
            w.sleep(SETTLE)
            if across():
                return True, "跳过去了。" if link.how == "jump" else "过了一道坎。"
            if not a.sure or a.area is not area:
                return False, "停下来了：小地图不见了，可能进了门、开了战斗或者有剧情。"
            push(way + 180, BACK)  # and once more
            if not self._on_foot(link.start)[0]:
                break
        if not link.sure:
            area.refused.append(link)
            return False, "没走到：到了跨层的地方。以前只从对面过来过，从这边过不去，要另找上去的路。"
        return False, f"没走到：到了以前{HOW[link.how]}过去的地方，试了 {JUMPS} 次没过去。换个人领头也许行：同一道坎，有的人跳不过。"

    def _on_foot(self, goal: Pos, start: Pos | None = None) -> tuple[bool, str]:
        """Walk to a place on this level by the arrow keys, looking all the time where we are. Returns (are we there?, what happened).
        `start`: how far he has gone is told from there, if not from here."""
        a, w = self.atlas, self.win
        w.capture()
        if not a.sure:
            return False, "没有走：小地图不在画面上，程序不知道人在哪里。"
        area, start = a.area, start or a.pos
        area.blocked = {p: t for p, t in area.blocked.items() if w.now() - t < FORGET}
        shut: list[Pos] = []  # what has refused us just now
        line, whole = area.way(a.pos, goal)
        if not line:
            return False, "没有走：找不到路。"
        self._off()
        begin = moved = w.now()
        still, gone, strayed = a.pos, 0, begin
        around, since, circled = a.pos, begin, 0  # where he has been near, since when, and how often he only went to and fro
        angle, sides, held = 0.0, [], []  # where he heads for; the ways beside that which are left to try, and where they had to be
        self._passed =[p for p in self._passed if begin - p[0] < FARTHEST]

        def far() -> str:
            return f"走了 {math.dist(start, a.pos):.0f} 格远，现在离目标 {math.dist(a.pos, goal):.0f} 格"

        def keep() -> None:
            """Where he has walked before it was somebody who stood in the way; the rest is kept in mind."""
            area.blocked |= {p: w.now() for p in shut if all(math.dist(p, q) > 3 for q in area.trail)}

        try:
            while w.now() - begin < LONGEST:
                f = w.capture()
                if a.area is not area:
                    return False, f"没走到：途中换了地方，现在在 {a.area.label}。"
                if not self._passed or w.now() - self._passed[-1][0] >= EVERY:
                    self._passed.append((w.now(), f))
                gone = 0 if a.sure else gone + 1
                if gone >= GONE:
                    return False, f"停下来了：{'出现了对话' if talks(f) else '小地图不见了，可能进了门、开了战斗或者有剧情'}。之前{far()}。"
                if gone:
                    self._keys()  # he may have come to another place, see `_leave`
                    w.sleep(LOOK)
                    continue
                if math.dist(a.pos, still) >= 2:
                    still, moved = a.pos, w.now()
                if math.dist(a.pos, around) > AROUND:
                    around, since = a.pos, w.now()
                if sides and math.dist(a.pos, held[-1]) >= PAST:
                    sides = []
                last = line[-1]
                if math.dist(a.pos, last) <= THERE:
                    self._keys()
                    if whole:
                        return True, f"走到了，{'离目标不到 15 格' if math.dist(a.pos, goal) > THERE else '就在目标上'}。"
                    more, whole = area.way(a.pos, goal, shut=shut)  # more has come into view on the way here
                    if not more or math.dist(more[-1], goal) > math.dist(last, goal) - 2:
                        if shut:
                            keep()
                            return False, f"没走到：图上有路，可是有东西挡着，别处也过不去，停在最近的地方。{far()}。"
                        return False, f"没走到：看过的地图上没有路通到那里，停在最近的地方。{far()}。"
                    line, moved = more, w.now()
                elif w.now() - moved > (BESIDE if sides else STUCK) or w.now() - since > CIRCLING:
                    circled += w.now() - moved <= (BESIDE if sides else STUCK)
                    if len(sides) > 1 or not sides and circled < 2 and all(math.dist(a.pos, q) >= PAST for q in held):
                        # The keys push him against an edge, or a stone that is not on the map, while the way may lead past it.
                        if not sides:
                            held.append(a.pos)
                        sides = sides[1:] or self._sides(angle)
                        moved = since = w.now()
                        continue
                    sides = []
                    shut.append(self._before(area, a.pos, line))
                    if len(shut) > TRIES or circled > 1:
                        keep()
                        return False, f"没走到：有东西挡着，{'只在原地来回挪' if circled > 1 else f'换了 {TRIES} 次路还是过不去'}。{far()}。"
                    line, whole = area.way(a.pos, goal, shut=shut)
                    if not line:
                        keep()
                        return False, f"没走到：被挡住了，也没有别的路。{far()}。"
                    moved = since = w.now()
                to =self._next(a.pos, line)
                if math.dist(a.pos, line[0]) > OFF_WAY and w.now() - strayed > STUCK:
                    # He slid along something and off the way, maybe behind a wall. Nothing on the way has refused him, so it is not shut.
                    strayed = w.now()
                    line, whole = area.way(a.pos, goal, shut=shut)
                    if not line:
                        return False, f"没走到：被挡住了，也没有别的路。{far()}。"
                    to = self._next(a.pos, line)
                angle = math.degrees(math.atan2(to[0] - a.pos[0], a.pos[1] - to[1]))
                self._head(sides[0] if sides else self._clear_of(area, a.pos, angle), f)
                w.sleep(LOOK)
            return False, f"没走到：已经走了 {LONGEST:g} 秒，先停一下。{far()}。"
        finally:
            self._keys()

    _passed: list[tuple[float, np.ndarray]] = []  # when, and what was to be seen on the way

    def _pages(self) -> list[np.ndarray]:
        """Some pictures from the way, evenly spread: there may have been something to take beside it."""
        got = [f for _, f in self._passed[1:]]
        return [got[round(i * (len(got) - 1) / (PAGES - 1))] for i in range(PAGES)] if len(got) > PAGES else got

    def _explore(self, a: dict) -> Report:
        """Go where it goes on, and on from there, as long as there is only one way."""
        at, begin = self.atlas, self.win.now()
        self.win.capture()
        if not at.sure:
            return Report("没有走：小地图不在画面上，程序不知道人在哪里。", ok=False)
        area, start = at.area, at.pos
        ends = area.all_ends(at.pos) if "x" in a else area.open_ends(at.pos) or area.all_ends(at.pos)
        if not ends:
            return Report("没有走：这一层和去过的其他层都没有还没看完的方向了。去别处要走门、出口、机关，或者找没跳过的坎。", ok=False)
        goal = at.pos
        if "x" in a and "y" in a:
            place = self._place(a["x"], a["y"])
            if not place or place[0] is not area:
                return Report("没有走：x、y 要是这里的 view_map 大地图上的点。", ok=False)
            goal = place[1]
        out = lambda p: any(math.dist(p, q) <= SAME_EXIT for q in area.exits)  # noqa: E731
        if not out(goal) or "x" not in a:  # not back through an exit he knows, unless that is what the player points at
            ends = [p for p in ends if not out(p)]
            if not ends:
                return Report("没有走：图上只剩已知的出口旁边还能往前走，那里的黄点要在 view_map 上看好、填了 x、y 才去。要去别处就用 travel_to，或者看看画面上有没有图上看不出的路、门和机关。", ok=False)
        wanted, goal = goal, min(ends, key=lambda p: math.dist(p, goal))
        if "x" in a and math.dist(goal, wanted) > math.dist(at.pos, wanted):  # it would only take him away from there
            (x0, y0), by = self._shown[1:]
            spot = "({:.0f}, {:.0f})".format(*((v - o + 0.5) * by for v, o in zip(goal, (x0, y0))))
            return Report(f"没有走：离 ({a['x']:g}, {a['y']:g}) 最近的黄点在 {spot}，比你现在离那里还远，那个方向没有黄点。", ok=False)
        others = [p for p in area.open_ends(at.pos) if p != goal]
        self._passed, ok, why = [], True, ""
        while not why:
            before = at.pos
            self._start = start
            try:
                ok, text = self._go(goal)
            finally:
                self._start = None
            if at.area is not area or not at.sure:
                return Report(text, self._pages(), ok=False)
            ends = area.open_ends(at.pos)
            # The others may have moved a bit as more came into view, and what is far from here has nothing to do with this way.
            same = lambda p: any(math.dist(p, q) <= (MOVED if math.dist(p, q) < math.dist(p, goal) else SAME_END) for q in others)  # noqa: E731, B023
            new = [p for p in ends if math.dist(p, at.pos) < IN_VIEW and not same(p)]
            leads = [p for p in new if p == goal or not out(p)]  # nor out through an exit he knows on the way
            if new and not leads:
                why = "这个方向只剩已知的出口旁边还能往前走"
            new = leads
            if why:
                break
            if not new:
                why = "这个方向走到头了，图上看不出还能往前走"
            elif len(new) > 1:
                why = f"到了岔路，前面有 {len(new)} 个方向"
            elif math.dist(new[0], goal) < SAME_END and math.dist(at.pos, before) < 3:
                ok, why = False, "图上看着前面还能走，可是过不去" if ok else text.removesuffix("。")
            elif self.win.now() - begin > FARTHEST:
                why = "走了很久了，先停一下，前面还能走"
            else:
                goal = new[0]
        where = f"现在在 {at.pos}，离出发的地方 {math.dist(start, at.pos):.0f} 格。" + (f"这张图上另外还有 {len(others)} 个没看完的方向。" if others else "")
        return Report(f"{why}。{where}", self._pages(), ok=ok or len(new) != 1)

    def _leave(self, exit: Pos) -> tuple[bool, str]:
        """Walk to an exit and on through it, trying all sides: often we know only where he stood when he came in.
        The next place may be there within one look, with the small map open all the time. There he stands right before the way back, and
        with the keys still down he was in it again after 0.3 to 0.8 s, four times in the recordings. So they go up at the first look that
        does not know where he is; in 3 minutes of walking about in two places there were three stretches of such looks."""
        a, w = self.atlas, self.win
        area, out = a.area, a.area.outward(exit)
        for turn in (0, 90, -90, 180):
            ok, text = self._go(exit)
            if not ok and a.sure and a.area is area:
                return False, text
            begin, gone = w.now(), 0
            try:
                while a.area is area and gone < GONE and w.now() - begin < 2 and math.dist(a.pos, exit) < SAME_EXIT:
                    f = w.capture()
                    gone = 0 if a.sure else gone + 1
                    if gone:
                        self._keys()
                    else:
                        self._head(out + turn, f)
                    w.sleep(LOOK)
            finally:
                self._keys()
            if a.area is not area or gone:
                break
        self._found()  # the next place has to be loaded first
        if a.area is not area:
            return True, f"走出去了，现在在 {a.area.label}。"
        if a.sure and gone:
            return False, f"没走到别处：到了出口，有一会儿认不出人在哪里，后来看到人还在 {area.label}，可能出去又回来了。"
        return False, "没走到别处：到了出口，往四面走都没有换地方。" if a.sure else "停下来了：小地图不见了，换了画面，程序不知道现在在哪里。"

    def _found(self) -> bool:
        """Wait until we know again where he is. Until then the maps hold the place where he was seen last."""
        end = self.win.now() + APPEAR
        while not talks(self.win.capture()) and not self.atlas.sure and self.win.now() < end:
            self.win.sleep(0.1)
        return self.atlas.sure

    def _walk_to(self, a: dict) -> Report:
        """Click on the ground and wait until he has stopped. The view follows him, so as long as he walks all of it moves."""
        w, x, y = self.win, a["x"], a["y"]
        start = last = w.capture()
        if not self._inside(start, x, y):
            return Report(f"没有点：({x:g}, {y:g}) 在画面外。", ok=False)
        if sign(start) or asks(start):  # the click would go to the box
            return Report(f"没有点：{'对话框' if sign(start) else '选项框'}还开着。", ok=False)
        most = max(1.0, min(LONGEST_WALK, a.get("seconds", WALKS)))
        said, black = f"点了 ({x:g}, {y:g})。", False
        w.click(x, y)
        begin, first, moved = w.now(), None, None  # first, moved: when the view was seen to move, the first time and the last

        def more() -> str:
            gone = walks(start) and not walks(last)
            return ("途中画面黑过。" if black else "") + ("右上角的头像没了，现在可能是战斗、菜单或剧情。" if gone else "")

        while (now := w.now()) - begin < most:
            w.sleep(GLANCE)
            before, last = last, w.capture()
            if sign(last) or asks(last):  # not `talks`: a box that is still opening has no words yet
                return Report(f"{said}{w.now() - begin:.1f} 秒后出现了{'对话' if sign(last) else '选项'}，没有再等。", acted=True)
            dark = last.mean() < 3
            black |= dark
            if dark or not _stays(before, last):
                first, moved = now if first is None else first, w.now()
            elif moved is None and w.now() - begin >= SETS_OFF:
                return Report(f"{said}镜头没有动：人没有走，或者只挪了一小步。{self._told(start, last)}{more()}")
            elif moved is not None and w.now() - moved >= RESTED:
                return Report(f"{said}镜头动了 {moved - first:.1f} 秒，已经停下。{more()}", acted=True)
        if moved is None:
            return Report(f"{said}等了 {most:g} 秒，镜头没有动。{more()}")
        return Report(f"{said}等了 {most:g} 秒，画面还在动，人可能还没有停下。{more()}", ok=False, acted=True)

    @staticmethod
    def _next(p: Pos, line: list[Pos]) -> Pos:
        """The place on the way to steer for: a bit further on than the one we are at. What lies behind us is dropped."""
        i = min(range(min(len(line), 40)), key=lambda k: math.dist(line[k], p))
        del line[:i]
        k, gone = 0, 0.0
        while k + 1 < len(line) and gone < AHEAD:
            gone += math.dist(line[k], line[k + 1])
            k += 1
            if gone > 4 and k > 1 and _bent(line[0], line[k // 2], line[k]):  # do not cut a corner
                break
        return line[k]

    @staticmethod
    def _before(area: Area, p: Pos, line: list[Pos]) -> Pos:
        """The place right before us on the way."""
        return next((q for q in line if math.dist(q, p) >= 5), line[-1])

    def _walk_on_map(self, a: dict) -> Report:
        place = self._place(a["x"], a["y"])
        if not place:
            return Report("没有走：请先用 view_map 看大地图。", ok=False)
        if place[0] is not self.atlas.area:
            return Report(f"没有走：上一张大地图是 {place[0].label}，你现在不在那里。", ok=False)
        self._passed = []
        ok, text = self._go(place[1])
        return Report(text, self._pages(), ok=ok)

    def _travel(self, a: dict) -> Report:
        at, want = self.atlas, a["place"].strip()
        if not at.area:
            return Report("没有走：还没有大地图。", ok=False)
        found = [(x, x.marks[want]) for x in at.areas.values() if want in x.marks] or [(x, None) for x in at.areas.values() if want.strip("#") in (str(x.id), x.name, x.label.strip("#"))]
        if not found:
            return Report(f"没有走：没有叫“{want}”的标记或地方。现有的标记：{'、'.join(n for x in at.areas.values() for n in x.marks) or '无'}。", ok=False)
        said = []
        if not self._found():
            return Report(f"没有走：{'对话框开着' if talks(self.win.capture()) else '等了一会儿，小地图还是不在画面上，或者认不出来'}，程序不知道人现在在哪里。", ok=False)
        found.sort(key=lambda t: t[0] is not at.area)
        area, goal = found[0]
        for _ in range(8):
            if at.area is area:
                break
            if (step := self._out(at.area, area, goal)) is None:
                return Report("".join(said) + f"没有走：不知道从 {at.area.label} 怎么去 {area.label}，要有走过的出口才行。", ok=False)
            ok, text = self._leave(step)
            said.append(text)
            if not ok:
                return Report("".join(said), ok=False)
        if goal is None:
            return Report("".join(said) + f"到了 {area.label}。")
        ok, text = self._go(goal)
        return Report("".join(said) + text, ok=ok)

    def _out(self, start: Area, end: Area, goal: Pos | None = None) -> Pos | None:
        """The exit of `start` that begins the shortest way from where he is to `end`, and to `goal` there, by exits we have taken. As the
        crow flies, but what he cannot walk to on the map from where he comes in counts as far off: an island in 璧山 has an exit as well."""
        areas, pieces = self.atlas.areas, {}

        def leg(area: Area, a: Pos, b: Pos) -> float:
            if area.id not in pieces:
                pieces[area.id] = Pieces(area)
            apart = pieces[area.id].of(a) != pieces[area.id].of(b) and not area.route(a, b)
            return math.dist(a, b) + APART * apart

        heap, seen, n = [(0.0, 0, start.id, self.atlas.pos, None)], set(), 0
        while heap:
            cost, _, i, p, first = heapq.heappop(heap)
            if i == end.id and (goal is None or p == goal):
                return first
            if (i, p) in seen:
                continue
            seen.add((i, p))
            on = [(goal, i, goal)] if i == end.id else [(q, to, at) for q, (to, at) in areas[i].exits.items() if to in areas]
            for q, to, at in on:
                n += 1
                heapq.heappush(heap, (cost + leg(areas[i], p, q) + PASSING * (to != i), n, to, at, first or q))
        return None

    # --- talks --------------------------------------------------------------------------------------------------------------------------
    def _page(self, wait: float, old: np.ndarray | None = None) -> tuple[np.ndarray | None, str]:
        """(the next page of the talk as soon as it is complete, "") or (None, why there is none). `old`: the page the key was pressed
        on. It is over once the sign ▼ has gone; if it stays, None and "" are returned."""
        start = seen = self.win.now()
        gone, free = old is None, None  # free: since when he can be moved
        while True:
            f, now = self.win.capture(), self.win.now()
            if sign(f):
                if gone:
                    self.win.sleep(FADING)
                    later = self.win.capture()
                    return (later if sign(later) else f), ""
                if now - start >= LOST:
                    return None, ""
                seen = now
            else:
                gone = True
                if asks(f):
                    return None, "出现了选项，没有去选"
                free = None if not walks(f) else now if free is None else free
                if old is not None and free is not None and now - free >= FREE:
                    return None, "对话框没了，右上角的头像出来了"
                if now - seen >= wait:
                    return None, self._without(f, old, wait)
            self.win.sleep(LOOK)

    @staticmethod
    def _without(f: np.ndarray, old: np.ndarray | None, wait: float) -> str:
        """What is on the screen after waiting for a page in vain, in words."""
        if talks(f):
            return f"对话框开着，但等了 {wait:g} 秒也没有出现翻页的 ▼"
        if f.mean() < 3:
            return f"对话框没了，画面黑了，等了 {wait:g} 秒"
        if old is None:
            return f"等了 {wait:g} 秒，没有看到带 ▼ 的对话框"
        share = changed(old[160:440], f[160:440])  # between the places of the box
        return f"对话框没了，等了 {wait:g} 秒没有再出现，" + (f"画面换了（对话框以外变了 {share:.0%}）" if share > OTHER else "画面没有换")

    def _read_dialogue(self, a: dict) -> Report:
        most, wait = max(1, min(MOST, int(a["pages"]))), max(1.0, min(LONGEST_WAIT, a.get("wait", AWAIT)))
        if self.win.at != ASIDE:
            self.win.point(*ASIDE, 0.1)
        page, why = self._page(wait)
        if page is None:
            return Report(f"没有按键：{why}。", ok=False)
        pages, turned, stuck = [page], 0, False
        while turned < most:
            for _ in range(2):  # a key may get lost
                self.win.tap("space")
                following, why = self._page(wait, page)
                if following is not None or why:
                    break
            else:
                stuck, why = True, "最后一页按了两次空格都没有翻过去，▼ 还在"
                break
            turned += 1
            if following is None:
                break
            page = following
            pages.append(page)
        else:
            why = "翻够了，最后一页还开着，没有翻"
        return Report(f"翻了 {turned} 页，留下 {len(pages)} 页。{why}。", [self._box(p) for p in pages], ok=not stuck, acted=turned > 0)

    @staticmethod
    def _box(page: np.ndarray) -> np.ndarray:
        """The part of the picture with the box, wherever it is."""
        top = max(0, min(len(page) - BOX[1], sign(page)[1] - BOX[0]))
        return page[top : top + BOX[1]]

    # --- names --------------------------------------------------------------------------------------------------------------------------
    def _mark(self, a: dict) -> Report:
        name = a["name"].strip()
        if "x" in a and "y" in a:
            place = self._place(a["x"], a["y"])
        else:
            place = (self.atlas.area, self.atlas.pos) if self.atlas.area else None
        if not place or not name:
            return Report("没有记下：先用 view_map 看大地图。" if name else "没有记下：要起个名字。", ok=False)
        for area in self.atlas.areas.values():
            area.marks.pop(name, None)
        place[0].marks[name] = place[1]
        self.atlas.changed += 1
        return Report(f"在 {place[0].label} 的 {place[1]} 做了标记“{name}”。")

    def _name_area(self, a: dict) -> Report:
        if not self.atlas.area:
            return Report("没有记下：还没有大地图。", ok=False)
        self.atlas.area.name = a["name"].strip()
        self.atlas.changed += 1
        return Report(f"这里现在叫 {self.atlas.area.label}。")

    # --- tools ----------------------------------------------------------------------------------------------------------------------------
    def tools(self) -> list[Tool]:
        return [
            *super().tools(),
            Tool(
                "read_dialogue",
                "翻对话",
                f"用空格翻对话，翻 pages 页（最多 {MOST}）。每一页都等字出完、翻页的 ▼ 出现，留下画面，再按一次空格；对话框中途消失又出来，会接着翻。留下的各页按顺序给你看。"
                f"出现选项（不会去选）、右上角的头像出来了、对话框消失 wait 秒没有再出现（不填是 {AWAIT:g}，最多 {LONGEST_WAIT:g}），就停下来说明是哪一种，画面换没换也会说。翻够了页数，最后一页留着不翻。开始时没有对话框，也会等 wait 秒，等不到就不按键。",
                {"pages": INT, "wait": NUM},
                self._read_dialogue,
                ["pages"],
                move=True,
            ),
            Tool(
                "walk_to",
                "走过去",
                "用左键点一下画面上 (x, y) 的地面，等人停下来再把画面给你看，不用另外 wait。它靠镜头跟着人动来判断，会报告镜头动了几秒；镜头没动、画面黑过、头像没了、出现对话或选项也会说明。"
                f"seconds 是最多等几秒（不填是 {WALKS:g}，最多 {LONGEST_WALK:g}），到时还在动就照实说。对话框或选项框开着时不点。它不找路，也不知道人是走到了还是被挡住了。",
                {"x": NUM, "y": NUM, "seconds": NUM},
                self._walk_to,
                ["x", "y"],
                move=True,
            ),
            Tool(
                "view_map",
                "看地图",
                "看这个地方的大地图：左下角的小地图只要开着，你走到哪里，程序就把它拼到哪里，上北下南。橙线是墙，青色走不进去，深蓝能走，黑色还没看过。有的山洞小地图把能走的地面画成整片橙色，大地图上照样画成深蓝。"
                "绿点是走过的路，红箭头是你，黄点是能走却还没看完的方向，粉点是进出过的房门，蓝点是通到别的大地图的出口，白点是你做的标记，紫线是你跳过、爬过或穿过屋子换了层的地方。area 填另一个地方的编号或名字就看那里的，不填就看这里。"
                "地图是平的，看不出高低；桥、机关和换了层的地方以画面为准。",
                {"area": STR},
                self._view,
                [],
                picture=lambda: self._large,
            ),
            Tool(
                "walk_on_map",
                "按地图走",
                f"走到上一张 view_map 大地图上的 (x, y)，自己找路、绕开墙。你跳过去过的坎它会自己再跳；要点木柱、梯子或穿过屋子才能过去的，它走到跟前停下来告诉你在哪一边。被挡住会先往两边偏一点试，再换条路，连换 {NO_NEARER} 条都没有更近，或只在原地来回挪，就停下来说明；出现对话、战斗或换了地方就停下来说明。一次最多走 {LONGEST:g} 秒。",
                {"x": NUM, "y": NUM},
                self._walk_on_map,
                move=True,
            ),
            Tool(
                "explore",
                "探路",
                "朝还没看完的方向走：只有一条路就一直走下去，到了岔路、走到头、出现对话或战斗就停下来说明，并给你看路上的几张画面，好发现路边的东西。"
                f"不填 x、y 就去最近的黄点；填上一张 view_map 上的一点，就去离它最近的黄点，要是那个黄点比你现在离那一点还远，就不走，告诉你它在哪里。已知出口旁边的黄点不去，除非你填的点就在出口旁边。没走过的出口图上看不出来，走进去就换了地方，会停下来说明。一次最多走 {FARTHEST:g} 秒左右。",
                {"x": NUM, "y": NUM},
                self._explore,
                [],
                move=True,
            ),
            Tool("travel_to", "前往", "走到一个标记，或者已经去过、有大地图的另一个地方。去别处时走以前走过的出口，有几个就按整段路的远近挑。刚换了地方，会先等小地图出来、认清人在哪里；认不出就不走，照实说明。", {"place": STR}, self._travel, move=True),
            Tool("mark_place", "做标记", "给脚下的位置起名记住；填了 x、y 就是上一张 view_map 大地图上的那一点。重名就是挪过去。", {"name": STR, "x": NUM, "y": NUM}, self._mark, ["name"], picture=False),
            Tool("name_area", "给地方命名", "给现在这张大地图起名。", {"name": STR}, self._name_area, picture=False),
        ]


def _stays(a: np.ndarray, b: np.ndarray) -> bool:
    """Does the view stand still from one picture to the next, whatever moves in it? By tiles: people, light and water move in some of
    them, but as the view follows him all of them do. Only those with outlines that run both ways can tell: boards look the same as
    they go by lengthwise, and so does a bare floor."""
    a, b = (np.asarray(Image.fromarray(f).convert("L").resize((400, 300), Image.Resampling.BOX), np.int16)[50:225, 50:350] for f in (a, b))
    x, y = np.zeros(a.shape, np.int16), np.zeros(a.shape, np.int16)
    x[1:-1, 1:-1], y[1:-1, 1:-1] = np.abs(a[1:-1, 2:] - a[1:-1, :-2]), np.abs(a[2:, 1:-1] - a[:-2, 1:-1])
    lines = x + y > 16
    of, off, up, flat = (m.reshape(7, 25, 12, 25).sum((1, 3)) for m in (lines, lines & (np.abs(b - a) > 10), lines & (x > y), lines & (y > x)))
    tell = (up >= 25) & (flat >= 25)
    return not tell.any() or bool((off[tell] < 0.15 * of[tell]).mean() > RESTS)


def _bent(a: Pos, b: Pos, c: Pos) -> bool:
    """Does the way from a to c over b turn by more than some 30 degrees?"""
    one, two = math.atan2(b[1] - a[1], b[0] - a[0]), math.atan2(c[1] - b[1], c[0] - b[0])
    return abs(math.remainder(one - two, 2 * math.pi)) > 0.55
