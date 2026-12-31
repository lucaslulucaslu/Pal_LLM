"""What the program can do in 《仙剑奇侠传三》: put the small map of the game together to large ones, walk by them, and read talks."""

from __future__ import annotations

import contextlib
import heapq
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from pal_llm import kit
from pal_llm.kit import INT, NUM, STR, Report, Tool
from pal_llm.pictures import changed, font, rulers, strips

from .atlas import FLOOR, HERO, HOLE, ROOM, SAME_END, SAME_EXIT, SIZE, SOLID, WALL, Area, Atlas, Link, Pieces, Pos, acted, asks, gets, heading, in_menu, is_open, pointed_at, sign, talks, turn, used, walks, way_out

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
ASIDE_BY = 2  # px he has got on at right angles to the way, on the narrow way that there is: enough to try it again. On the pier of 渝州北部, 3 to 4 px wide for him, he stood at its edge for 9 s, where only the way across was free
AGAIN = 5  # times he tries at one place of the only way there is: beside it and across it in turn, some 2 s each
ROW, FRONT = 2, 25  # so many times less for each other place within so many px that has refused him on this walk. The rows of stumps in 九龙坡 close passages 10 and 20 px wide, the mouth of a pier is one place
ONWARD = 4  # px from there: another place. On such a way he gets on by 3 to 6 px at a time
LEAP = 3  # px farther from him than before at which the way may begin once a place is shut: beyond that it begins behind that place, or on the other side of a wall
FORGET = 1200.0  # s after which he may try again where a way that was free on the map did not let him through; at once if no other leads to where he is sent
AROUND, CIRCLING = 8, 6.0  # px, s: moving, but so long no farther from one place, he only goes to and fro. 5.8 at most on walks that went well, 11.8 to 38.8 on six that got nowhere
TRIES = 5  # places on the way that refuse him before he gives up
NO_NEARER = 2  # other ways in a row that end no nearer to the goal than one before them: then no more are tried. One such way was needed in the cave of 璧山, where the ends were 134, 15, 9 and 35 px off before he got there; 35, 66, 87, 119, 141, 165 led nowhere
HELD_UP = "挡", "挪不动"  # in what `_go` says at the end: something in the way that the map does not show, and not that the time was up
LONGEST = 40.0  # s of walking in one action
# Where no way leads to the goal he goes to the place nearest to it. But three such walks in 德阳 (20261230-091125) would have taken him 121, 153 and 125
# px to get 4, 6 and 11 px nearer than he was; on the first he was sent all around the town. The third led to somebody the player was looking for, and
# that is left as it is. The walks that got him less than 11 px nearer in other places were 34 px long at most.
IN_VAIN = 75, 8  # px that such a way is long at least, and by how much nearer it gets him at most: then he does not go, and it is told where that place is
FARTHEST = 75.0  # s of finding the way in one action
MOVED = 45  # px, as SAME_END, if it is nearer to that than to where he was going
BACKWARDS, ALONG = 45, 8  # px that `explore` goes back at most the way it has just come, to get to where it goes on; and px beside his steps that still are that way. Of 648 times he turned back 42 times: up to 40 px out of
# a nook, and 51 to 116 px when he went off somewhere else. Only if the player has pointed at where to go: otherwise any end will do. On the ramps of 蜀山故道贰层, 20261231-001946, t=1984, the end that he was sent to had been reached, and the only other one in view was on the ramp above, by way of the fork
IN_VIEW = 125  # px to the corner of what he sees
EVERY, PAGES = 3.0, 6  # a picture from the way every so many s, and how many of them the player gets at most
LEAN, BACK, JUMP, SETTLE = 0.7, 0.4, 1.4, 0.3  # s: without getting on, so he stands at the edge (with 0.3 he let go some steps before it and jumped on the spot); a step back; to wait for him to be there, he is down again after 1.0; to land
PASSING, APART = 100, 5000  # px that going through an exit counts for, as the next place has to be loaded, 2 to 4 s; and a stretch that cannot be walked on the map: farther than any place is wide
CROSS = 3.0  # s at most to walk to the edge, or over a place that looks like a wall on the map but is none
# The right button makes him jump towards the ground that lies under the cursor, whichever way he faces: in 58 of 60 jumps, 3 degrees beside it on
# average. With a hill or a tree there he turns somewhere else and hops on the spot. What lies up the screen from him is in sight nearly always:
# He always leaps equally far, some 13 px in 九龙坡, from wherever he stands. If that is not ground he only hops: a step too far from the edge, or
# across it at a slant, and he does not get over. So each time it is tried in several ways, those first that end on the other side on our map.
FAN, FARS = (0, 20, -20, 40, -40), (1.1, 1.3, 1.5)  # degrees beside the way; how far he leaps, by the length of the link: that is measured from the last look before to the first one after
FEET, REACH, FLAT = (400, 310), 260, 2.0  # where he stands on the screen; px to the side at which it clicks, and by how much less up and down
NOTCH = 8.2  # degrees the view turns by one notch of the wheel
VIEWS = 0, 180, 90  # degrees beside the way that the view looks, for each try. On the way back over a ditch in 九龙坡 (20261229-230859, t=1829) a hill stood between him and the camera: the clicks went to its slope and
# he leapt away from the ditch, three times; the player turned the view half around and was over at once
ENOUGH = 45  # degrees: so far off it may be left
LOWER = 200  # REACH down the screen, so that no click falls on the small map
PATH = 60  # looks that are kept to learn from where he has crossed over …
STOOD = 3  # … but only so many in a row from the same place, as many as `learn` needs to see that he has come over. He stood at the end of a bridge in 大渡口 for longer than PATH, and where he had come from was forgotten: the way over it was not learned, on either of two walks
CLIMBS = 2.5  # s he has stood after a click before he goes on by himself: he has climbed a pole or a ladder. 2.87 to 3.47 in 13 climbs, on the map he stays where he is meanwhile; where he only walked 2.2 at most, on the way out through a door
HELD = 0.5  # s between two looks that count for that, at most: more than that the game was held in between. It is looked every 0.1 s or so
AWAY = 10  # looks without the small map: it was more than a flicker
TO_ARROW, ON_ARROW = 6.0, 1.5  # s at most to walk to an arrow in sight, and on from there
GONE = 6  # looks in a row without the small map: something else is on the screen
# --- reading talks
ASIDE = 400, 420  # where the cursor hides neither words, nor the sign ▼, nor choices
BOX = 109, 151  # rows of a page for the player: from so many above the sign, and how many. The box is 141 high
MOST = 20  # presses in one action
AWAIT, LONGEST_WAIT = 6.0, 20.0  # s without a box until the talk is taken for over: 5.7 at most between two pages where he could not be moved, in all but 5 of 135 cases
FADING = 0.15  # s to let the portrait come out; the words are complete at once
FREE = 1.0  # s with the portrait of the hero in the corner: he can be moved. It may flash up for 0.3 s between two pages
# But there are scenes in which it is out all the while. In 20261230-060621 it was so for 1 to 6.1 s before the next box, some 40 times, and
# nothing in the picture tells that from the end of a talk, which it was nearly always in the four recordings before with many talks. So the player says how long to `stay`
LOST = 1.5  # s after a press with the page still there: the key was lost. Otherwise the box closes at once, for 0.3 s at least
# --- orders in a fight
LATE = 0.3  # s more to look for one that is only now being followed: he left the bar 0.15 to 0.38 s after the click, and a picture that is still for 0.25 s ends the step
# --- the menu
PORTRAIT, ROUND = (768, 50), 40  # its middle and how far it goes, px: a left click on it opens the menu …
OPENS = 2.0  # s, but late: 0.90 to 1.15 after the click in 86 of 93 cases, 1.57 in one. A click ends after 0.6 when nothing changes, so the menu came up during the next one, and that was taken for what had opened it
# --- a double click
# With a real mouse Windows sends another message for the second press of a double click, to windows that have asked for that. A message that is
# posted stays as it is, so the game got two single clicks. In no recording has a double click done anything that a single one does not: in three
# that opened a page (20261230-082526 and -091125) the page changed 0.30 to 0.33 s after the call, as after six single clicks (0.27 to 0.38), and
# the second press comes 0.24 s after the first at the earliest. Whether this window has asked for it is not known: the adapter takes the message
# for a press like any other, so the game gets both in any case
DOUBLE = {"left": (0x203, 1), "right": (0x206, 2)}  # the message and its flag. The adapter does not know that of the middle button
WITHIN = 0.5  # s between two presses that Windows takes for a double click, unless the user has set it otherwise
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


HOW = {"jump": "跳", "click": "点着过去", "door": "穿过屋子", "gate": "被送过去", "walk": "走", "sent": "点地面走"}  # of Link.how
SIDES = ("上", "右上", "右", "右下", "下", "左下", "左", "左上")


class _Watched:
    """The game window; every picture that is taken of it goes to the maps as well, also those in between while time goes by."""

    def __init__(self, win, see):
        self._win, self._see = win, see
        self.at: tuple[float, float] | None = None  # the cursor, as far as we know
        self.how = "walk"  # what moves him just now, see Area.learn
        self.stood = 0.0  # s he has stood in one place since the last click or key
        self.held: set[str] = set()  # the keys that are down
        self.steady = False  # none has gone down or up since the last picture
        self.left = 0  # clicks of a double click that are still to come
        self.doubled = False  # the last click was sent as the second of a double click
        self._pressed = 0.0  # when the last click began

    def __getattr__(self, name):
        return getattr(self._win, name)

    def capture(self) -> np.ndarray:
        f = self._win.capture()
        self._see(f)
        self.steady = True
        return f

    def click(self, x: float, y: float, button: str = "left", *a, **k) -> None:
        self.at, self.how, self.stood = (x, y), "jump" if button == "right" else "click", 0.0
        since, self._pressed = self.now() - self._pressed, self.now()
        self.doubled = self.left == 1 and button in DOUBLE and since < WITHIN and hasattr(self._win, "hands")  # the windows of the tests have none
        self.left = max(0, self.left - 1)
        (self._again if self.doubled else self._win.click)(x, y, button, *a, **k)

    def _again(self, x: float, y: float, button: str, seconds: float = 0) -> None:
        """The second click of a double click: like GameWindow.click, but for the message."""
        win, hands, (message, flag) = self._win, self._win.hands, DOUBLE[button]
        win._ready()
        p = win._own(x, y)
        was = hands.reach(*p)
        win.sleep(hands.settle)
        hands._send(message, flag, hands._at(*p))
        win.sleep(seconds or hands.brief)
        hands.button(button, *p, False)
        win.sleep(hands.brief)
        hands.back(was)

    def tap(self, key: str, *a, **k) -> None:
        if key in ARROWS:
            self.how, self.stood = "walk", 0.0
        self._win.tap(key, *a, **k)

    def key_down(self, key: str) -> None:
        self.how, self.stood, self.steady = "walk", 0.0, self.steady and key in self.held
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
        self._walked: list[Pos] = []  # his places since `explore` began, or since he came to this area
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
        itself: so it was with 45 of 75 last steps. The next one may be waiting by the end, so the pictures in between tell. And in the menu
        a herb was eaten, but the number and the arrow that show it lie among so much that moves that two of four times it went unnoticed.
        After a fight there is a box for each thing they get, and two of the same in a row say the same: after three crabs 还魂香 came up three
        times, a key for each, and nothing was to be seen of that. So while such a box is open there is no telling that a step did nothing."""
        if gets(a) and gets(b):
            return False
        given = lambda seen: seen is not None and acted(a, seen)  # noqa: E731
        if given(self._between) or used(a, b) or not super().same(a, b) or used(a, self.win.capture()):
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
        self.win.stood += min(since, HELD)
        if not a.look(frame, since, self.win.steady and not self.win.held.isdisjoint(ARROWS)):
            self._lost += 1
            return
        if self.win.how == "climb" and self.win.stood >= RESTED:
            a.come_up()
        house = self._lost >= AWAY and rooms >= ROOM and not loaded
        carried = self._path and not house and (self._lost >= AWAY or math.dist(self._path[-1][0], a.pos) > 25)
        if a.area is not area or carried or loaded:
            self._path, self._walked = [], []
        self._lost = 0
        if a.area.blocked:
            a.area.blocked = {p: t for p, t in a.area.blocked.items() if math.dist(p, a.pos) > 2}  # so it is free after all
        if not self._path or a.pos != self._path[-1][0]:
            if self._path and self.win.how == "click" and self.win.stood >= CLIMBS:
                self._climbed()
            self.win.stood = 0.0
        if a.pos not in self._walked[-1:]:
            self._walked.append(a.pos)
        step = a.pos, "door" if house else self.win.how if self._path else "walk"
        if self._path[-STOOD:] != [step] * STOOD:
            self._path = [*self._path[-PATH:], step]

    def _climbed(self) -> None:
        """What he clicked was no ground but something to climb: so was all of the way since then."""
        self.win.how, n = "climb", len(self._path)
        while n and self._path[n - 1][1] == "click":
            n -= 1
        self._path = self._path[:n] + [(p, "climb") for p, _ in self._path[n:]]
        self.atlas.area.climbed(self.atlas.pos)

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
        known = [f"{x.label}" + (f"（标记：{'、'.join(x.marks)}）" if x.marks else "") for x in a.areas.values() if x.trail]
        return "\n".join(filter(None, [self.describe(), "已有的大地图：" + "；".join(known) if known else ""]))

    def fresh(self) -> bool:
        return not self.atlas.areas

    # --- the game is held -----------------------------------------------------------------------------------------------------
    def idle(self) -> None:
        if self._path and self.atlas.area and self.atlas.area.learn(self._path):
            self.atlas.changed += 1
            self._path = self._path[-1:]
        self.atlas.settle()
        with contextlib.suppress(PermissionError):  # it is still to be saved then, and that is tried again after the next action. Raised here, it came out in the next action, and that was not done
            self.remember()

    def remember(self) -> None:
        if (changed := self.atlas.changed) != self._saved:
            self.atlas.save()
            self._saved = changed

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
        at = self.atlas.pos if here else area.trail[-1]
        ends, barred = area.all_ends(at), area.barred_ends(at)
        for p in (*ends, *barred):
            spot(p, YELLOW, 4)
        for p in area.doors:
            spot(p, PINK, 5)
        for x in area.links:
            d.line([on(p) for p in x.via or (x.start, x.end)], fill=VIOLET, width=4)
        for p, (i, _) in area.exits.items():
            spot(p, BLUE, 5, "→" + self.atlas.areas[i].label)
        for n, p in area.marks.items():
            spot(p, WHITE, 5, n)
        if here:
            x, y = on(self.atlas.pos)
            d.polygon([(x, y - 10), (x + 8, y + 8), (x, y + 3), (x - 8, y + 8)], fill=(255, 60, 60), outline=WHITE)
            lines.append(f"你在 {name(self.atlas.pos)}" + ("" if self.atlas.sure else "（小地图不在画面上，这是最后知道的位置）"))
        lines += [f"标记“{n}” {name(p)}" for n, p in area.marks.items()]
        lines += [f"出口 {name(p)} → {self.atlas.areas[i].label}" + ("（上次经过选项）" if area.by_choice(p) else "") for p, (i, _) in area.exits.items()]
        if area.doors:
            lines.append("进出过的房门 " + "、".join(map(name, area.doors)))
        if area.links:
            lines.append("去过的跨层处 " + "、".join(f"{name(x.start)}→{name(x.end)} {HOW[x.how]}" for x in area.links))
        if ends:
            lines.append("还没看完的方向 " + "、".join(map(name, ends[:14])))
        if barred:
            lines.append("还没看完、去的路上被图上没有的东西挡住过的方向 " + "、".join(map(name, barred[:14])))
        both = f"它和 {self.atlas.areas[area.other].label} 是同一个地方的{'下层和上层' if area.over else '上层和下层'}，叠在一起，这张只画这一层。" if area.other and self.atlas.areas[area.other].trail else ""
        return rulers(im), f"{area.label} 的大地图。{both}" + "；".join(lines) + "。"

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

    def _spot(self, p: Pos) -> str:
        """Where this place is on the map shown last."""
        (x0, y0), by = self._shown[1:]
        return "({:.0f}, {:.0f})".format(*((v - o + 0.5) * by for v, o in zip(p, (x0, y0))))

    def _in_vain(self, goal: Pos) -> str:
        """Why he had better not set out for there, "" if he may, see IN_VAIN. In a place that is drawn only as he goes on, a way may still come up."""
        a = self.atlas
        self.win.capture()
        if not a.sure or a.area.dark or a.area.grows:
            return ""
        area = a.area.unblocked()
        line, whole = area.way(a.pos, goal)
        if whole or not line or area.route(a.pos, goal):
            return ""
        long, now, then = sum(map(math.dist, line, line[1:])), math.dist(a.pos, goal), math.dist(line[-1], goal)
        if long < IN_VAIN[0] or now - then > IN_VAIN[1]:
            return ""
        return f"没有走：看过的地图上没有路通到那里。走得到的地方里，离它最近的在 {self._spot(line[-1])}，要走 {long:.0f} 格，到了离它还有 {then:.0f} 格；你现在离它 {now:.0f} 格。"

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

    def click(self, x: float, y: float, button: str = "left", double: bool = False, seconds: float = 0) -> Report:
        """On the portrait it waits for the menu, which comes up only after a while. Of a double click it says how the second one was sent."""
        w = self.win
        before = w.capture()
        w.left = 2 if double else 0
        rep = super().click(x, y, button, double, seconds)
        if double and rep.ok:
            rep.text += "第二下是当作双击发给游戏的。" if w.doubled else "第二下是当作又一次单击发给游戏的。"
        if button != "left" or not walks(before) or math.dist((x, y), PORTRAIT) > ROUND:
            return rep
        end = w.now() + OPENS
        while not (there := in_menu(f := w.capture())) and turn(f) is None and w.now() < end:  # it may have come to a fight
            w.sleep(LOOK)
        if not there:
            return Report(f"点了 ({x:g}, {y:g})。菜单没有打开。{self._told(before, f)}")
        self.settle()
        return Report(f"点了 ({x:g}, {y:g})。菜单打开了。", acted=True)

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
        self._keys(KEYS[round((angle - self._north(frame)) % 360 / 45) % 8 * 45])

    def _north(self, frame: np.ndarray) -> float:
        """Which way the view looks; what it was last if the compass cannot be read."""
        north = heading(frame)
        self._turned = self._turned if north is None else north
        return self._turned

    def _sides(self, angle: float, off: int = 1) -> list[float]:
        """The keys know eight ways only. The two that are `off` of them beside the one that `_head` takes for this angle, the nearer one first."""
        way = (angle - self._turned) % 360 / 45
        side = off if way > round(way) else -off
        return [(self._turned + 45 * (round(way) + n)) % 360 for n in (side, -side)]

    def _clear_of(self, area: Area, p: Pos, angle: float) -> float:
        """The way to head for so that the keys do not push him against a wall right before him: this one, or the nearer one beside it if
        only that is free. In the cave of 璧山 an edge pushed him back by 5 px whenever he came up along it, for 50 s."""
        been = self._been

        def free(way: float) -> bool:
            x, y, a = p[0] + area.origin[0], p[1] + area.origin[1], math.radians(way)
            band = [(d, s) for d in range(2, BEFORE + 1) for s in (-2, 0, 2)]  # he is some 4 px wide, and the small map slides by 5 px
            at = [(round(y - d * math.cos(a) + s * math.sin(a)), round(x + d * math.sin(a) + s * math.cos(a))) for d, s in band]
            return all(area.codes[q] <= FLOOR or been is not None and been.shape == area.codes.shape and been[q] for q in at)

        nearest = self._turned + 45 * round((angle - self._turned) % 360 / 45)
        side = self._sides(angle)[0]
        return side if not free(nearest) and free(side) else angle

    _been: np.ndarray | None = None  # see Area.been, as it was when he set out

    _only = False  # the last walk ended where the only way there is on the map refused him

    _start: Pos | None = None  # where the action began, if `_go` is only a part of it: how far he has gone is told from there

    def _go(self, goal: Pos) -> tuple[bool, str]:
        """Walk to a place in this area, also on another level if he has been across before. Returns (are we there?, what happened). What is in the open is on
        the maps of both levels where one lies over the other: he keeps to the one he set out on, and is on the upper one when he stands there in the end."""
        self.atlas.keep_level = True
        try:
            ok, text = self._go_on(goal)
        finally:
            out = self.atlas.come_out()
        return ok, f"{text}这里头顶是空的，从这儿起看上层的大地图 {self.atlas.area.label}。" if out else text

    def _go_on(self, goal: Pos) -> tuple[bool, str]:
        a, w = self.atlas, self.win
        w.capture()
        begin, said, start = w.now(), "", self._start or a.pos
        nearest, worse, ends = math.inf, 0, []  # how far from the goal the ways so far have ended, how many since then were no better, and where they ended
        leads = lambda area: bool(area.route(a.pos, goal)) or area.way(a.pos, goal)[1]  # noqa: E731
        if a.sure and a.area.blocked and not leads(a.area) and leads(a.area.unblocked()):
            a.area.blocked = {}  # what was in the way there may be gone, and he is sent there all the same
        while True:
            area, blocked = a.area, len(a.area.blocked) if a.area else 0
            for link in area.route(a.pos, goal) if a.sure else ():
                if w.now() - begin > FARTHEST:
                    return False, f"{said}没走到：已经走了很久，先停一下，再走一次就接着走。"
                ok, text = (True, "") if link.start == a.pos else self._on_foot(link.start, start)  # he may stand on it already
                if ok:
                    ok, text = self._cross(link, start)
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
            if not (a.sure and a.area is area and len(area.blocked) > blocked and w.now() - begin < FARTHEST and (area.route(a.pos, goal) or not self._only and area.way(a.pos, goal)[1])):
                return False, said
            left = math.dist(a.pos, goal)
            nearest, worse = (left, 0) if left < nearest - 2 else (nearest, worse + 1)
            if worse and any(math.dist(a.pos, p) < SAME_END for p in ends):
                return False, f"{said}图上还有别的路，可是换了路又停在同一处，不再试了。"
            ends.append(a.pos)
            if worse >= NO_NEARER:
                return False, f"{said}图上还有别的路，可是连换 {NO_NEARER} 条都没有更近，不再试了；停得最近的一次离目标 {nearest:.0f} 格。"
            said += "换一条路。"

    def _cross(self, link: Link, start: Pos | None = None) -> tuple[bool, str]:
        """From one level to the other, as he has done before. He stands at its start. `start`: see `_on_foot`."""
        a, w, area = self.atlas, self.win, self.atlas.area
        way = math.degrees(math.atan2(link.end[0] - link.start[0], link.start[1] - link.end[1]))
        side = lambda: SIDES[round((way - (heading(w.capture()) or 0)) % 360 / 45) % 8]
        if link.how in ("click", "door"):
            what = "点一下东西才能过去的地方（比如木柱、梯子），东西在他的" if link.how == "click" else "要穿过屋子的地方，门就在旁边，对面在他的"
            return False, f"停下来了：到了{what}{side()}方。你自己过去，到了对面再接着走。"
        if link.how == "gate":
            ok, text = self._leave(link.start, link.end)
            if not ok and a.sure and a.area is area:  # so it takes more than to walk there, next time he is told
                if not link.sure:
                    area.refused.append(link)
                for x in area.links:
                    if link.sure and x.how == "gate" and x.near(link):
                        x.how, x.seen = "click", True
            return ok, text

        def look(angle: float) -> None:
            """Turn the view this way, so that the other side is up the screen from him."""
            for enough in (ENOUGH, NOTCH):  # the second time only what is left
                off = (angle - self._north(w.capture()) + 180) % 360 - 180
                if abs(off) <= enough:
                    break
                w.scroll(500, 470, round(off / NOTCH))
                self._turned = (self._turned + NOTCH * round(off / NOTCH)) % 360  # should the compass not be read
                w.sleep(SETTLE)

        known = [None]  # the grounds of the map, and at what size of it they were found out: it grows as he comes to the other side
        length = math.dist(link.start, link.end)
        stand: Pos | None = None  # where he leaps from

        def grounds() -> tuple[Pieces, int | None, int | None]:
            """The grounds, the one he comes from and the one he wants to get to."""
            if known[0] != (area.origin, area.codes.shape):
                found = Pieces(area)
                known[:] = (area.origin, area.codes.shape), (found, found.of(link.start), found.of(link.end))
            return known[1]

        def across() -> bool:
            """Does he stand on other ground than before? To be nearer to where he once came down is not enough: he may have slid along the edge.
            "跳过去了" was said then in 九龙坡, and he went all the way back on the same side."""
            if not a.sure or a.area is not area:
                return False
            pieces, here, there = grounds()
            on = pieces.under(a.pos)
            if here != there and on is not None:
                return on != here
            # The edge itself may be drawn under him, or all of it is one ground on our map.
            far = ((a.pos[0] - link.start[0]) * (link.end[0] - link.start[0]) + (a.pos[1] - link.start[1]) * (link.end[1] - link.start[1])) / length**2
            return far > 0.7 and (link.how != "jump" or stand is not None and math.dist(a.pos, stand) > 0.7 * length)

        def lands(beside: float) -> int:
            """How likely he comes down on the other side if he leaps so many degrees beside the way."""
            pieces, _, there = grounds()
            t = math.radians(way + beside)
            return sum(pieces.under((round(a.pos[0] + n * length * math.sin(t)), round(a.pos[1] - n * length * math.cos(t)))) == there for n in FARS)

        def leap(beside: float) -> None:
            turned = math.radians(way + beside - self._north(w.capture()))
            reach = REACH if math.cos(turned) > 0 else LOWER
            w.click(FEET[0] + reach * math.sin(turned), FEET[1] - reach / FLAT * math.cos(turned), "right")
            begin = w.now()
            while w.now() - begin < JUMP and not across():
                w.sleep(LOOK)
                w.capture()  # so short a sleep does not look by itself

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

        if link.via:  # a bridge has a bend and rails, straight on he gets stuck
            ok, text = self._on_foot(link.end, start, link)
            if not ok and link.how == "sent" and a.sure and a.area is area:  # so the keys do not do, next time he is told
                for x in area.links:
                    if x.how == "sent" and (x.near(link) or Link(x.end, x.start, x.how).near(link)):
                        x.how, x.via, x.seen = "click", (), True
                text += "以前是点地面走过去的，用方向键没有走过去。"
            if ok and not across():  # THERE px from the end he may still be on this side: a way over the stones of 大渡口 is no longer than 9
                push(math.degrees(math.atan2(link.end[0] - a.pos[0], a.pos[1] - link.end[1])), CROSS)
            return ok, "过了一道坎。" if ok else text

        views = VIEWS if link.how == "jump" else VIEWS[:2]  # to walk against it, the view does not matter
        for aside in views:
            if link.how == "jump":
                look(way + aside)
            push(way, CROSS)
            if link.how == "jump":
                stand = a.pos
                for beside in sorted(FAN, key=lambda x: (-lands(x), abs(x))):
                    if across() or not a.sure or a.area is not area or math.dist(a.pos, stand) > 3:  # he leapt, but not over it
                        break
                    leap(beside)
            w.sleep(SETTLE)
            if across():
                return True, "跳过去了。" if link.how == "jump" else "过了一道坎。"
            if not a.sure or a.area is not area:
                return False, f"停下来了：{self._why_lost(w.capture())}。"
            push(way + 180, BACK)  # and once more
            if not self._on_foot(link.start)[0]:
                break
        if link.how == "walk":  # it takes more than to walk, so next time he is told
            for x in area.links:
                if x.near(link) or x.near(Link(link.end, link.start, "walk")):
                    x.how, x.seen = "click", True
            return False, f"没走到：到了跨层的地方，对面在他的{side()}方，可是走不过去，也许要点一下那里的东西（比如木柱、梯子）。你自己过去，到了对面再接着走。"
        if not link.sure:
            area.refused.append(link)
            return False, "没走到：到了跨层的地方。以前只从对面过来过，从这边过不去，要另找上去的路。"
        return False, f"没走到：到了以前{HOW[link.how]}过去的地方，试了 {len(views)} 次没过去。换个人领头也许行：同一道坎，有的人跳不过。"

    @staticmethod
    def _why_lost(frame: np.ndarray) -> str:
        """Why he is not known where he is. At 20261231-001946, t=1385, a head of stone had pushed him off a ledge with the small map there all the time, and the player was told that it was gone."""
        if talks(frame):
            return "出现了对话"
        if is_open(frame):
            return "小地图还开着，可是和刚才的位置接不上，人可能忽然到了别处，程序一时认不出在哪里"
        return "小地图不见了，可能进了门、开了战斗或者有剧情"

    def _on_foot(self, goal: Pos, start: Pos | None = None, over: Link | None = None) -> tuple[bool, str]:
        """Walk to a place on this level by the arrow keys, looking all the time where we are. Returns (are we there?, what happened).
        `start`: how far he has gone is told from there, if not from here. `over`: a link that he may go over on the way, see `Link.via`."""
        a, w = self.atlas, self.win
        w.capture()
        if not a.sure:
            return False, "没有走：小地图不在画面上，程序不知道人在哪里。"
        area, start = a.area, start or a.pos
        area.blocked = {p: t for p, t in area.blocked.items() if w.now() - t < FORGET}
        shut: list[Pos] = []  # what has refused us just now
        way = lambda: area.way(a.pos, goal, shut=shut, over=over)  # noqa: E731
        apart = lambda p, q, beside=0: not over and area.apart(p, q, self._been, beside)  # noqa: E731  # over a link his way leads through what is drawn as a wall
        line, whole = way()
        if not line:
            return False, "没有走：找不到路。"
        self._been, self._only = area.been(over), False
        self._off()
        begin = moved = w.now()
        still, gone, strayed = a.pos, 0, begin
        around, since, circled = a.pos, begin, 0  # where he has been near, since when, and how often he only went to and fro
        across, spots = False, []  # is he trying the two ways at right angles to his own? Where the only way has refused him, time after time
        angle, sides, held = 0.0, [], []  # where he heads for; the ways beside that which are left to try, and where they had to be
        tacked: list[Pos] = []  # where he had to step aside, and got on by that
        off, backed = False, []  # is he trying all the ways off this place, the way back at last? And where he had to
        had = whole  # was there ever a way on the map?
        self._passed = [p for p in self._passed if begin - p[0] < FARTHEST]

        def far() -> str:
            return f"走了 {math.dist(start, a.pos):.0f} 格远，现在离目标 {math.dist(a.pos, goal):.0f} 格"

        def keep() -> None:
            """Where he has walked before it was somebody who stood in the way; the rest is kept in mind."""
            area.blocked |= {p: w.now() for p in shut if all(math.dist(p, q) > 3 for q in area.trail)}

        try:
            while w.now() - begin < LONGEST:
                f = w.capture()
                if a.area is not area:
                    return False, f"没走到：途中{'到了同一个地方的另一层' if a.area.other == area.id else '换了地方'}，现在在 {a.area.label}。"
                if not self._passed or w.now() - self._passed[-1][0] >= EVERY:
                    self._passed.append((w.now(), f))
                gone = 0 if a.sure else gone + 1
                if gone >= GONE:
                    return False, f"停下来了：{self._why_lost(f)}。之前{far()}。"
                if gone:
                    self._keys()  # he may have come to another place, see `_leave`
                    w.sleep(LOOK)
                    continue
                if math.dist(a.pos, still) >= 2:
                    still, moved = a.pos, w.now()
                if math.dist(a.pos, around) > AROUND:
                    around, since = a.pos, w.now()
                if sides and math.dist(a.pos, held[-1]) >= PAST:
                    sides, across, off = [], False, False
                last = line[-1]
                if math.dist(a.pos, last) <= THERE:
                    self._keys()
                    if whole:
                        return True, f"走到了，{'离目标不到 15 格' if math.dist(a.pos, goal) > THERE else '就在目标上'}。"
                    more, whole = way()  # more has come into view on the way here
                    if not more or math.dist(more[-1], goal) > math.dist(last, goal) - 2:
                        if shut:
                            keep()
                            why = "图上有路，可是有东西挡着，别处也过不去" if had else "看过的地图上没有路通到那里，近旁也有东西挡着"
                            return False, f"没走到：{why}，停在最近的地方。{far()}。"
                        return False, f"没走到：看过的地图上没有路通到那里，停在最近的地方。{far()}。"
                    line, moved, had = more, w.now(), had or whole
                elif w.now() - moved > (BESIDE if sides else STUCK) or w.now() - since > CIRCLING:
                    circled += w.now() - moved <= (BESIDE if sides else STUCK)
                    if across and sides and math.dist(a.pos, held[-1]) >= ASIDE_BY:  # now he stands at the other edge
                        sides, across, off, held, moved, since = [], False, False, [], w.now(), w.now()
                        continue
                    if len(sides) == 2 and all(math.dist(a.pos, q) >= ASIDE_BY for q in (*tacked, *held)) and all(math.dist(held[-1], q) >= ASIDE_BY for q in tacked):
                        # The way lies between two of the eight, on a pier as narrow as he is: the one beside it has got him on, so now the
                        # first is free again. The other one would only push him back. Once at each place, or it would be to and fro: it was, for 40 s
                        # before a row of people, as only the place he had come to was looked up and not the one that had refused him.
                        tacked += held
                        sides, held, moved = [], [], w.now()
                        continue
                    if len(sides) > 1 or not sides and circled < 2 and all(math.dist(a.pos, q) >= PAST for q in held):
                        # The keys push him against an edge, or a stone that is not on the map, while the way may lead past it.
                        if not sides:
                            held.append(a.pos)
                        sides = sides[1:] or self._sides(angle)
                        moved = since = w.now()
                        continue
                    if sides and math.dist(a.pos, held[-1]) < ASIDE_BY:
                        if off:
                            return False, f"没走到：人一步也挪不动，八个方向都试过了。{far()}。"
                        if not across and all(math.dist(a.pos, q) >= PAST for q in backed):
                            # He has not got off that place at all: what he touches holds him. Behind a tree stump in 九龙坡 only the way straight off it was free.
                            backed.append(a.pos)
                            sides, across, off = [*self._sides(angle, 2), *self._sides(angle, 3), self._sides(angle, 4)[0]], True, True
                            moved = since = w.now()
                            continue
                    sides, off = [], False
                    shut.append(self._before(area, a.pos, line))
                    if len(shut) > TRIES or circled > 1:
                        keep()
                        return False, f"没走到：有东西挡着，{'只在原地来回挪' if circled > 1 else f'换了 {TRIES} 次路还是过不去'}。{far()}。"
                    other, still_whole = way()
                    if whole and not (still_whole and math.dist(other[0], a.pos) <= math.dist(line[0], a.pos) + LEAP):
                        # There is no way but this one, such as the mouth of a pier: shut, it would send him off to wherever is nearest as
                        # the crow flies, or across a wall. So it stays, and he tries again from where he has come to by now.
                        # Other places beside it that have refused him before it was the only way show that it is a row of things that stands
                        # there, such as tree stumps in 九龙坡: then he tries less often.
                        spots.append(a.pos)
                        again = sum(math.dist(a.pos, q) < ONWARD for q in spots)
                        if again > max(1, AGAIN - ROW * sum(math.dist(shut[-1], q) < FRONT for q in shut[:-1])):
                            keep()  # there may be a way over another level
                            self._only = True
                            return False, f"没走到：有东西挡着，图上只有这一条路，试了 {again - 1} 次还是过不去。{far()}。"
                        shut.pop()
                        across = not across
                        sides, held = (self._sides(angle, 2), [a.pos]) if across else ([], [])
                        other, still_whole = way()
                    line, whole = other, still_whole
                    if not line:
                        keep()
                        return False, f"没走到：被挡住了，也没有别的路。{far()}。"
                    moved = since = w.now()
                to = self._next(a.pos, line, apart)
                if math.dist(a.pos, line[0]) > OFF_WAY and w.now() - strayed > STUCK:
                    # He slid along something and off the way, maybe behind a wall. Nothing on the way has refused him, so it is not shut.
                    strayed = w.now()
                    line, whole = way()
                    if not line:
                        return False, f"没走到：被挡住了，也没有别的路。{far()}。"
                    to = self._next(a.pos, line, apart)
                angle = math.degrees(math.atan2(to[0] - a.pos[0], a.pos[1] - to[1]))
                self._head(sides[0] if sides else self._clear_of(area, a.pos, angle), f)
                w.sleep(LOOK)
            return False, f"没走到：已经走了 {LONGEST:g} 秒，先停一下。{'' if whole else '看过的地图上没有路通到那里，是在往离它最近的地方走。'}{far()}。"
        finally:
            self._keys()

    _passed: list[tuple[float, np.ndarray]] = []  # when, and what was to be seen on the way

    def _pages(self) -> list[np.ndarray]:
        """Some pictures from the way, evenly spread: there may have been something to take beside it."""
        got = [f for _, f in self._passed[1:]]
        return [got[round(i * (len(got) - 1) / (PAGES - 1))] for i in range(PAGES)] if len(got) > PAGES else got

    def _back(self, p: Pos) -> float:
        """How many px the way to p begins with that lead back along where he has just come."""
        a, gone = self.atlas, 0.0
        line, steps = [a.pos, *a.area.way(a.pos, p)[0]], np.array(self._walked)
        for q, n in zip(line, line[1:]):
            if np.hypot(*(steps - n).T).min() > ALONG:
                break
            gone += math.dist(q, n)
        return gone

    def _explore(self, a: dict) -> Report:
        """Go where it goes on, and on from there, as long as there is only one way."""
        at, begin = self.atlas, self.win.now()
        self.win.capture()
        if not at.sure:
            return Report("没有走：小地图不在画面上，程序不知道人在哪里。", ok=False)
        area, start = at.area, at.pos
        barred = area.barred_ends(at.pos)  # he goes there again only if the player points at it
        ends = area.all_ends(at.pos) + barred if "x" in a else area.open_ends(at.pos) or area.all_ends(at.pos)
        if not ends and not barred:
            return Report("没有走：这一层和去过的其他层都没有还没看完的方向了。去别处要走门、出口、机关，或者找没跳过的坎。", ok=False)
        goal = at.pos
        if "x" in a and "y" in a:
            place = self._place(a["x"], a["y"])
            if not place or place[0] is not area:
                return Report("没有走：x、y 要是这里的 view_map 大地图上的点。", ok=False)
            goal = place[1]
        out = area.out
        if not out(goal) or "x" not in a:  # not back through an exit he knows, unless that is what the player points at
            ends = [p for p in ends if not out(p)]
            if not ends and (left := [p for p in barred if not out(p)]):
                return Report(f"没有走：没被挡住过的方向都看完了，还剩 {len(left)} 个没看完的，去那里的路上被图上没有的东西挡住过。它们在 view_map 上也是黄点，填了 x、y 才再去试。", ok=False)
            if not ends:
                return Report("没有走：图上只剩已知的出口旁边还能往前走，那里的黄点要在 view_map 上看好、填了 x、y 才去。要去别处就用 travel_to，或者看看画面上有没有图上看不出的路、门和机关。", ok=False)
        wanted, goal = goal, min(ends, key=lambda p: math.dist(p, goal))
        if "x" in a and math.dist(goal, wanted) > math.dist(at.pos, wanted):  # it would only take him away from there
            return Report(f"没有走：离 ({a['x']:g}, {a['y']:g}) 最近的黄点在 {self._spot(goal)}，比你现在离那里还远，那个方向没有黄点。", ok=False)
        if goal in barred:
            area.blocked, barred = {}, []
        others = [p for p in area.open_ends(at.pos) if p != goal]
        self._passed, self._walked, ok, why = [], [at.pos], True, ""
        while not why:
            before = at.pos
            self._start = start
            try:
                ok, text = self._go(goal)
            finally:
                self._start = None
            if at.area is not area or not at.sure:
                return Report(text, self._pages(), ok=ok and at.sure)
            # Two gears across a passage of 蓬莱 are not on the map. What lay behind them had then no way on the map or was the next goal again: he went
            # to and fro before them for 70 s and was told that it goes on, or in trials that it ends there. `_go` has tried all there is.
            if not ok and any(x in text.rsplit("没走到：", 1)[-1] for x in HELD_UP):
                why, new = text.removesuffix("。"), [goal]
                break
            ends = area.open_ends(at.pos)
            # The others may have moved a bit as more came into view, and what is far from here has nothing to do with this way.
            same = lambda p: any(math.dist(p, q) <= (MOVED if math.dist(p, q) < math.dist(p, goal) else SAME_END) for q in others)  # noqa: E731, B023
            new = [p for p in ends if math.dist(p, at.pos) < IN_VIEW and not same(p)]
            leads = [p for p in new if p == goal or not out(p)]  # nor out through an exit he knows on the way
            if new and not leads:
                why = "这个方向只剩已知的出口旁边还能往前走"
            new = [p for p in leads if "x" not in a or p == goal or self._back(p) <= BACKWARDS]
            if leads and not new:
                why = f"这个方向走到头了，近旁别的没看完的方向要沿来路折回 {BACKWARDS} 格以上才能去，没有去"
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
        where = f"现在在 {at.pos}，离出发的地方 {math.dist(start, at.pos):.0f} 格。" + (f"这张图上另外还有 {len(others)} 个没看完的方向。" if others else "") + (f"还有 {len(barred)} 个没看完的，去的路上以前被挡住过。" if barred else "")
        return Report(f"{why}。{where}", self._pages(), ok=ok or len(new) != 1)

    def _leave(self, exit: Pos, to: Pos | None = None) -> tuple[bool, str]:
        """Walk to an exit and on through it, trying all sides: often we know only where he stood when he came in.
        The next place may be there within one look, with the small map open all the time. There he stands right before the way back, and
        with the keys still down he was in it again after 0.3 to 0.8 s, four times in the recordings. So they go up at the first look that
        does not know where he is; in 3 minutes of walking about in two places there were three stretches of such looks.
        `to`: he is not led out there, but sent to this other part of the same place. The way to another level goes on where he walked on that one."""
        a, w = self.atlas, self.win
        sent = lambda: to is not None and a.sure and math.dist(a.pos, to) < SAME_EXIT  # noqa: E731
        area, out, looks = a.area, a.area.outward(exit), to is None and not a.area.by_choice(exit)  # there is no arrow at a raft, only at another exit
        i, at = area.exits.get(exit, (0, exit))
        if level := i > 0 and i == area.other:
            on = [p for p in a.areas[i].trail if HOLE / 2 <= math.dist(p, at) <= HOLE] or [at]
            out, looks = math.degrees(math.atan2(sum(p[0] for p in on) / len(on) - exit[0], exit[1] - sum(p[1] for p in on) / len(on))) % 360, False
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
                    elif looks and (arrow := way_out(f)):
                        looks, gone = False, self._follow(*arrow)
                        break
                    elif level and math.dist(a.pos, exit) >= HOLE / 2 and a.come_down():
                        break
                    else:
                        self._head(out + turn, f)
                    w.sleep(LOOK)
            finally:
                self._keys()
            if a.area is not area or gone or sent():
                break
        self._found()  # the next place has to be loaded first
        if a.area is not area:
            return True, f"{'到了另一层' if a.area.id == area.other else '走出去了'}，现在在 {a.area.label}。"
        if sent():
            return True, "被送过去了。"
        if to and a.sure and not gone:
            return False, "停下来了：到了以前被送走的地方，往四面走都没有被送走。也许要点一下旁边的东西，你自己过去，到了对面再接着走。"
        if level and a.sure and not gone:
            return False, "没走到：到了和另一层相通的地方，往四面走都没有过去。也许要跳，或者点一下旁边的东西，你自己过去，到了那一层再接着走。"
        f, asked = w.capture(), "上次在这里换地方，中间出现过选项。" if area.by_choice(exit) else ""
        if not a.sure and (asks(f) or talks(f)):
            return False, f"停下来了：到了出口，出现了{'选项，没有去选' if asks(f) else '对话，没有去翻'}，人还没有换地方。{asked}"
        if a.sure and gone:
            return False, f"没走到别处：到了出口，有一会儿认不出人在哪里，后来看到人还在 {area.label}，可能出去又回来了。"
        return False, f"没走到别处：到了出口，往四面走都没有换地方。{asked}" if a.sure else f"停下来了：{self._why_lost(f)}。" if is_open(f) else "停下来了：小地图不见了，换了画面，程序不知道现在在哪里。"

    def _follow(self, at: Pos, way: float) -> int:
        """Walk to the yellow arrow there on the screen and on the way it points, until another place is there. How many looks in a row, up to
        GONE, did not know where he is? In 13 of 76 walks through an exit up to 20261230 he had stopped short of it and no side led out: it was kept
        where he had come in, some steps before. In most of them the arrow was in sight, and the player clicked on it."""
        a, w = self.atlas, self.win
        area, gone, last = a.area, 0, w.capture()
        way += self._north(last)
        self._keys()
        w.click(*at)
        begin = moved = w.now()
        still = a.pos
        there = lambda: a.area is not area or gone >= GONE  # noqa: E731
        while not there() and w.now() - begin < TO_ARROW and w.now() - moved < (SETS_OFF if moved == begin else RESTED):
            w.sleep(GLANCE)
            before, last = last, w.capture()
            gone = 0 if a.sure else gone + 1
            if a.pos != still or not _stays(before, last):
                still, moved = a.pos, w.now()
        begin = w.now()
        try:
            while not there() and w.now() - begin < ON_ARROW:
                self._head(way, w.capture())
                w.sleep(LOOK)
                gone = 0 if a.sure else gone + 1
        finally:
            self._keys()
        return gone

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
    def _next(p: Pos, line: list[Pos], apart: Callable[..., bool]) -> Pos:
        """The place on the way to steer for: a bit further on than the one we are at. What lies behind us is dropped. `apart`: is there
        a wall between two places? Nothing is steered for that lies behind one: round the end of a rail in 德阳 (20261230-091125, t=1795) he was
        sent to its other side, and slid down along it, four times over. Nor is one we are at: with his foot in the rail the other side of it
        was the nearest, the end he had to go round was dropped, and he went to and fro there."""
        order = sorted(range(min(len(line), 40)), key=lambda k: math.dist(line[k], p))
        i = next((k for k in order if not apart(p, line[k])), order[0])
        del line[:i]
        k, gone, tight = 0, 0.0, False
        while k + 1 < len(line) and gone < AHEAD:
            # Past the next place only with 1 px of room on both sides: with none he was steered close round the end of that rail and caught on it,
            # 16 to 22 s for a walk of 8. But where the way itself has none, as on a pier, there is none to ask for.
            tight = tight or apart(line[k], line[k + 1], beside=1)
            if apart(p, line[k + 1], beside=int(k > 0 and not tight)) and (k or math.dist(p, line[0]) >= 2):  # at the place itself there is nothing to head for
                break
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
        if why := self._in_vain(place[1]):
            return Report(why, ok=False)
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
        if at.area is not area:
            at.come_out()
        taken = []  # the exits of this walk
        for _ in range(8):
            if at.area is area:
                break
            if (step := self._out(at.area, area, goal)) is None:
                return Report("".join(said) + f"没有走：不知道从 {at.area.label} 怎么去 {area.label}，要有走过的出口才行。", ok=False)
            if (at.area.id, step) in taken:  # what is kept of an exit is wrong, or a part of a place has a map of its own as yet
                return Report("".join(said) + f"没走到：又回到了 {at.area.label}，按记下的出口走只会来回打转，先停在这里。", ok=False)
            taken.append((at.area.id, step))
            left, there = at.area, at.areas.get(at.area.exits.get(step, (0,))[0])
            ok, text = self._leave(step)
            said.append(text)
            if not ok:
                return Report("".join(said), ok=False)
            if at.area not in (area, left, there) and (back := self._out(at.area, area, goal)) and at.area.exits[back][0] == left.id:
                # Into 蜀山故道, 20261230-202418, t=1728: a new map had been begun for it, and he was led back out to look for the one we know.
                return Report("".join(said) + f"没走到：这个出口以前通到 {there.label if there else '别处'}，这回到的地方程序没有认出来，记成了 {at.area.label}，从这里只知道原路回 {left.label}。先停在这里，没有往回走。", ok=False)
        if goal is None:
            return Report("".join(said) + f"到了 {area.label}。")
        ok, text = self._go(goal)
        return Report("".join(said) + text, ok=ok)

    def _out(self, start: Area, end: Area, goal: Pos | None = None) -> Pos | None:
        """The exit of `start` that begins the shortest way from where he is to `end`, and to `goal` there, by exits we have taken. As the
        crow flies, but what he cannot walk to on the map from where he comes in counts as far off: an island in 璧山 has an exit as well.
        The pieces of a map are found out once: for each two of 13 exits in 古藤林 it took 25 s in which he only stood there."""
        areas, pieces = self.atlas.areas, {}

        def leg(area: Area, a: Pos, b: Pos) -> float:
            if area.id not in pieces:
                pieces[area.id] = Pieces(area)
            apart = pieces[area.id].of(a) != pieces[area.id].of(b) and not area.route(a, b, pieces[area.id])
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
    def _page(self, wait: float, old: np.ndarray | None = None, stay: float = 0.0) -> tuple[np.ndarray | None, str]:
        """(the next page of the talk as soon as it is complete, "") or (None, why there is none). `old`: the page the key was pressed
        on. It is over once the sign ▼ has gone; if it stays, None and "" are returned. `stay`: how long it waits for the next box
        though the portrait of the hero is out; `wait` then counts from when that has gone again."""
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
                if old is not None and free is not None:
                    if now - free >= FREE + stay:
                        return None, "对话框没了，右上角的头像出来了" + (f"，又等了 {stay:g} 秒没有新的对话框" if stay else "")
                    seen = now if stay else seen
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
        stay = max(0.0, min(LONGEST_WAIT, a.get("stay", 0)))
        if self.win.at != ASIDE:
            self.win.point(*ASIDE, 0.1)
        page, why = self._page(wait)
        if page is None:
            return Report(f"没有按键：{why}。", ok=False)
        pages, turned, stuck = [page], 0, False
        while turned < most:
            for _ in range(2):  # a key may get lost
                self.win.tap("space")
                following, why = self._page(wait, page, stay)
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
        usual = super().tools()
        next(t for t in usual if t.name == "click").description += f"左键点右上角的头像时，点完会再等最多 {OPENS:g} 秒，说明菜单打开了还是没有打开。"
        return [
            *usual,
            Tool(
                "read_dialogue",
                "翻对话",
                f"用空格翻对话，翻 pages 页（最多 {MOST}）。每一页都等字出完、翻页的 ▼ 出现，留下画面，再按一次空格；对话框中途消失又出来，会接着翻。留下的各页按顺序给你看。"
                f"出现选项（不会去选）、右上角的头像出来了、对话框消失 wait 秒没有再出现（不填是 {AWAIT:g}，最多 {LONGEST_WAIT:g}），就停下来说明是哪一种，画面换没换也会说。翻够了页数，最后一页留着不翻。开始时没有对话框，也会等 wait 秒，等不到就不按键。"
                f"有的剧情里头像一直在，对话一句一停：填了 stay，头像出来后再等 stay 秒（不填是 0，最多 {LONGEST_WAIT:g}），这期间对话框又出来就接着翻，没有才停。",
                {"pages": INT, "wait": NUM, "stay": NUM},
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
                "绿点是走过的路，红箭头是你，黄点是能走却还没看完的方向（去的路上被图上没有的东西挡住过的，文字里单列），粉点是进出过的房门，蓝点是通到别的大地图的出口，白点是你做的标记，紫线是你跳过、爬过、穿过屋子换了层，或者走过了图上的墙（比如画成橙色的桥）的地方。area 填另一个地方的编号或名字就看那里的，不填就看这里。"
                "地图是平的，看不出高低；桥、机关和换了层的地方以画面为准。",
                {"area": STR},
                self._view,
                [],
                picture=lambda: self._large,
            ),
            Tool(
                "walk_on_map",
                "按地图走",
                f"走到上一张 view_map 大地图上的 (x, y)，自己找路、绕开墙。你跳过去过的坎它会自己再跳，用方向键或点地面走过去过的桥、窄道（图上画成墙）它会用方向键照着脚印再走；要点木柱、梯子或穿过屋子才能过去的，它走到跟前停下来告诉你在哪一边。被挡住会先往两边偏一点试，再换条路，连换 {NO_NEARER} 条都没有更近，或只在原地来回挪，就停下来说明；图上只有一条路时不换，在原处试 {AGAIN} 次；以前被挡住过的地方会绕开，没有别的路就再走一次；出现对话、战斗或换了地方就停下来说明。图上没有路通到的点，走到离它最近的地方；要是得走 {IN_VAIN[0]} 格以上、又几乎走不近（最多近 {IN_VAIN[1]} 格），就不走，告诉你最近的地方在哪里。一次最多走 {LONGEST:g} 秒。",
                {"x": NUM, "y": NUM},
                self._walk_on_map,
                move=True,
            ),
            Tool(
                "explore",
                "探路",
                "朝还没看完的方向走：只有一条路就一直走下去，到了岔路、走到头、被图上没有的东西挡住、出现对话或战斗就停下来说明，并给你看路上的几张画面，好发现路边的东西。"
                f"不填 x、y 就去最近的黄点；填上一张 view_map 上的一点，就去离它最近的黄点，要是那个黄点比你现在离那一点还远，就不走，告诉你它在哪里；指明了方向时，那边走到头以后，要沿来路折回 {BACKWARDS} 格以上的别的黄点它不去，停下说明。已知出口旁边的黄点不去，除非你填的点就在出口旁边。路上被图上没有的东西挡住过的黄点，填了 x、y 指明才再去试，只剩这种时会说明还有几个。没走过的出口图上看不出来，走进去就换了地方，会停下来说明。一次最多走 {FARTHEST:g} 秒左右。",
                {"x": NUM, "y": NUM},
                self._explore,
                [],
                move=True,
            ),
            Tool("travel_to", "前往", "走到一个标记，或者已经去过、有大地图的另一个地方。去别处时走以前走过的出口，有几个就按整段路的远近挑；到了出口旁边，看见地上的黄箭头就点它走过去；到了出口出现对话或选项，不去翻、不去选，停下来说明，上次在那里换地方时出现过选项也会说。刚换了地方，会先等小地图出来、认清人在哪里；认不出就不走，照实说明。", {"place": STR}, self._travel, move=True),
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
