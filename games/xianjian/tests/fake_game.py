"""A tiny stand-in for the real window: isometric rooms, obstacles, doors, dialogue. Virtual clock."""

import numpy as np
from fake_fight import FakeFight, number

from games.xianjian.battle import CREAM
from games.xianjian.game import Game
from games.xianjian.vision import BODY, BOX, CENTRE, FEET, FRAME, HERO, NAME, H, W
from games.xianjian.world import DIRS, add, to_px
from pal_llm.controls import Hands

MENUS = (Game.MAIN, Game.SYSTEM, Game.SLOTS)


def room(seed: int, size=(900, 1400), grain: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(40, 150, (size[0] // grain, size[1] // grain, 3), dtype=np.uint8)
    return np.kron(coarse, np.ones((grain, grain, 1), np.uint8))


class FakeWindow:
    STEP = 0.1  # s per tile
    gone = False
    hands = Hands(0)

    def __init__(self):
        self.t = 0.0
        self.rooms = {1: room(1), 2: room(2)}
        self.free = {i: {(u, r) for u in range(-8, 9) for r in range(-8, 9)} for i in (1, 2)}
        self.doors = {(1, (0, 9)): (2, (0, -8)), (2, (0, -9)): (1, (0, 8))}
        self.room, self.pos, self.key, self.next_step = 1, (0, 0), None, 0.0
        self.holes: dict = {}  # like doors, but we are seen standing in them for a moment before the picture changes
        self.sink = None  # when we fall through the hole we stand in
        self.hold_up = 0.3  # s until then
        self.stairs: dict = {}  # like doors, but first the game itself walks us up for a while, not from tile to tile
        self.climb = None  # when it began to do so
        self.leaves: dict = {}  # (room, tile) -> the steps, one letter of u r d l each, that a leaf there carries us, 0.1 s for half a step
        self.ride = None  # when it set off with us
        self.birds: set = set()  # those of the leaves that are birds: wings on both sides of us, and gone when we are down
        self.rails: set = set()  # (room, tile, next tile): no step from one to the other
        self.cries: set = set()  # (room, tile) where a short "…!!" comes up once and holds us until space is pressed
        self.cry = False
        self.pushes: dict = {}  # (room, tile) -> tile where somebody walking by pushes us, once
        self.shoves: dict = {}  # (room, tile) -> (s after the picture is back, direction): somebody pushes us through a door
        self.talkers: dict = {}  # tile -> list of page texts
        self.pages: list[int] = []
        self.page_t = 0.0
        self.turns = None  # s after which a finished page turns by itself, as in a flashback; it has no ▼ then
        self.answer = None  # what a second speaker says below on the same page
        self.lose_taps = 0
        self.taps: list[str] = []
        self.facing = "right"
        self.turned = (-1.0, "right")  # when he turned, and from where: it shows a moment later
        self.fade_until = -1.0
        self.menu = False
        self.rows = [0]  # chosen row of the main menu, then of the system menu and the list of slots if they are open
        self.goods = 0  # item list (1), with somebody to use it on (2)
        self.saved: list[int] = []  # slots written to
        self.still = None  # the picture while the game is held
        self.fight = None  # a FakeFight
        self.spoils = False  # the two boxes after a victory
        self.deaf = 0.0  # so long after them the arrows do nothing
        self.hunter = None  # so long after them somebody beside us attacks again
        self.deaf_until, self.attack = -1.0, None
        self.stunned = False  # the story goes on: the arrows neither move nor turn the hero
        self.behind: set = set()  # (room, tile) where something hides him
        self.flicker = (-1.0, -1.0)  # picture gone for a moment, game goes on
        self.colours = lambda f: f  # the colour scheme: night, a flashback…

    # clock
    def now(self):
        return self.t

    def sleep(self, s):
        end = self.t + s
        while self.key and self.next_step <= end:
            self.t = self.next_step
            self._step()
            self.next_step += self.STEP
        self.t = max(self.t, end)
        if self.sink and self.t >= self.sink:
            (self.room, self.pos), self.sink = self.holes[(self.room, self.pos)], None
            self.fade_until = self.t + 1.2
        if self.climb and self.t >= self.climb + 1.3:
            (self.room, self.pos), self.climb = self.stairs[(self.room, self.pos)], None
            self.fade_until = self.t + 1.2
        if self.ride is not None and self.t >= self.ride + 0.2 * len(self.leaves[(self.room, self.pos)]):
            self.pos, self.ride = self._drifted(1000), None
        after, way = self.shoves.get((self.room, self.pos), (0, None))
        if way and self.t >= self.fade_until + after:
            self.room, self.pos = self.doors[(self.room, add(self.pos, DIRS[way]))]
            self.fade_until = self.t + 1.2

    def _drifted(self, halves):
        """Where the leaf has brought us after so many half steps."""
        p = self.pos
        for i, c in enumerate(self.leaves[(self.room, self.pos)]):
            p = add(p, DIRS[{"u": "up", "r": "right", "d": "down", "l": "left"}[c]], max(0, min(2, halves - 2 * i)) / 2)
        return int(p[0]) if p[0] % 1 == 0 else p[0], int(p[1]) if p[1] % 1 == 0 else p[1]

    def _step(self):
        if self.stunned:
            return
        if self.facing != self.key:
            self.turned, self.facing = (self.t, self.facing), self.key
        if self.ride is not None or self.pages or self.cry or self.menu or self.sink or self.climb or self.fight or self.t < max(self.fade_until, self.deaf_until):
            return
        q = add(self.pos, DIRS[self.key])
        if (self.room, q) in self.doors:
            self.room, self.pos = self.doors[(self.room, q)]
            self.fade_until = self.t + 1.2
        elif q in self.free[self.room] and not {(self.room, self.pos, q), (self.room, q, self.pos)} & self.rails:
            self.pos = q = self.pushes.pop((self.room, q), q)
            if (self.room, q) in self.cries:
                self.cries.discard((self.room, q))
                self.cry = True
            if (self.room, q) in self.holes:
                self.sink = self.t + self.hold_up
            if (self.room, q) in self.stairs:
                self.climb = self.t
            if (self.room, q) in self.leaves:
                self.ride = self.t

    # holding it still
    @property
    def held(self):
        return self.still is not None

    def hold(self):
        self.still = self.capture()

    def release(self):
        self.still = None

    # keys
    def key_down(self, k):
        self.release()
        self.key, self.next_step = k, self.t + 0.03

    def key_up(self, k):
        self.key = None

    def tap(self, k, ms=60):
        self.release()
        self.sleep(ms / 1000)
        self.taps.append(k)
        if self.cry:
            self.cry = k != "space"
            return
        if self.spoils:
            self.spoils = k != "space"
            if not self.spoils:
                self.deaf_until, self.attack = self.t + self.deaf, self.hunter and self.t + self.hunter
            return
        if self.fight and not self.pages:
            self.fight.tap(k, self.t)
            return
        if self.lose_taps:
            self.lose_taps -= 1
            return
        if self.goods:
            self.goods -= k == "esc"
            return
        if k in DIRS:  # a short press is one step
            self.key = k
            self._step()
            self.key = None
        if self.menu and k in ("up", "down"):
            self.rows[-1] = (self.rows[-1] + (1 if k == "down" else -1)) % len(MENUS[len(self.rows) - 1][2])
        if self.menu and k == "enter":
            if len(self.rows) == 3:
                self.saved.append(self.rows[-1] + 1)
                self.menu, self.rows = False, self.rows[:1]
            elif self.rows in ([3], [3, 0]):
                self.rows.append(0)
        if k == "esc" and not self.pages:
            if len(self.rows) > 1:
                self.rows.pop()
            else:
                self.menu = not self.menu
        if k == "space" and not self.menu:
            if self.pages:
                self.pages.pop(0)
                self.page_t = self.t
            else:
                self.pages = list(self.talkers.get(add(self.pos, DIRS[self.facing]), []))
                self.page_t = self.t

    # picture
    def capture(self):
        if self.still is not None:
            return self.still
        f = self._draw()
        light = 1 - max(0.0, self.fade_until - self.t) / 1.2  # a new scene fades in
        return self.colours(f if light == 1 else (f * light * (light > 0.3)).astype(np.uint8))

    def _draw(self):
        self.sleep(0.03)
        if self.turns and self.pages and self.t - self.page_t > 0.6 + (0.6 if self.answer else 0) + self.turns:
            self.pages.pop(0)
            self.page_t = self.t
        if self.flicker[0] <= self.t < self.flicker[1]:
            return np.zeros((H, W, 3), np.uint8)
        if self.attack and self.t >= self.attack:
            self.fight, self.attack = FakeFight(), None
        if self.fight:
            if self.fight.speech and self.fight.mode == "play" and self.t - self.fight.t0 > 0.7:  # somebody cries out
                self.pages, self.page_t, self.fight.speech = self.fight.speech, self.t, None
            if self.pages:
                self.fight.t0 += 0.03  # the round waits
                f = self.fight.draw()
                self._page(f)
                return f
            self.fight.tick(self.t)
            if not self.fight.won:
                return self.fight.draw()
            self.fight, self.spoils = None, True
        if self.spoils:
            f = np.full((H, W, 3), (70, 60, 50), np.uint8)
            f[60:85, 80:180] = f[105:130, 60:190] = BOX
            number(f, 3050, 188, 74, CREAM)  # experience
            return f
        dx, dy = map(int, to_px(self.pos if self.ride is None else self._drifted(int((self.t - self.ride) / 0.1))))
        up = 2 * int((self.t - self.climb) * 32) if self.climb else 0  # 64 px a second to the right and as many up
        x, y = 500 + dx + up, 350 + dy - up
        f = self.rooms[self.room][y : y + H, x : x + W].copy()
        if self.ride is not None and (self.room, self.pos) in self.birds:
            f[40:75, 100:220] = self.rooms[self.room][:35, :120]
        if (self.room, self.pos) not in self.behind:
            f[60:115, 145:178] = (230, 230, 230)  # hero
            i = list(DIRS).index(self.facing if self.t - self.turned[0] > 0.02 else self.turned[1])
            f[HERO][8:14, 7 * i : 7 * i + 6] = 40  # his face
        if self.menu:
            for (x0, x1, ys), row in zip(MENUS, self.rows):
                f[ys[0] - 12 : ys[-1] + 13, x0 - 10 : x1 + 10] = BOX
                f[ys[row] - 5 : ys[row] + 5, x0 + 3 : x1 - 2] = (230, 190, 90)  # highlighted row
            f[6:28, 4:90] = BOX  # money
        if self.goods:
            f[:] = 60
            f[:, 4:8] = f[:, 312:315] = FRAME
        if self.pages:
            self._page(f)
        if self.cry:  # 43 pixels, as in the game
            for i in range(43):
                y, x = 40 + i % 4 * 3, 80 + i // 4 * 3
                f[y, x], f[y + 1, x + 1] = CENTRE, 0
        return f

    def _page(self, f):
        n = min(12, int((self.t - self.page_t) / 0.05))  # letters appear one by one
        self._text(f, 8, 12, 4, NAME)
        self._text(f, 30, 40, n, BODY, self.pages[0])
        if self.answer:
            m = max(0, min(12, int((self.t - self.page_t - 0.6) / 0.05)))
            self._text(f, 130, 12, 4 if m else 0, NAME)
            self._text(f, 152, 40, m, BODY, self.answer)
        if n == 12 and not self.turns:
            for k in range(5):
                f[60 + k, 240 + k : 249 - k] = (228, 192, 92)

    @staticmethod
    def _text(f, y, x, n, colour, seed=0):
        rng = np.random.default_rng(seed)
        for i in range(n):
            g = rng.random((12, 12)) < 0.35
            for a, b in zip(*np.nonzero(g)):
                f[y + a + 1, x + i * 16 + b + 1] = 0
            for a, b in zip(*np.nonzero(g)):
                f[y + a, x + i * 16 + b] = colour


assert FEET == (160, 112)
