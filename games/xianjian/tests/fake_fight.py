"""A stand-in for the battle screen: command wheel, lists, targets, HP panels, numbers that pop up."""

from __future__ import annotations

import numpy as np

from games.xianjian.battle import _DIGITS, _ICONS, BLUE, CREAM, ICON_H, ICON_W, TEAL
from games.xianjian.vision import BOX, FRAME, FRAME_X, H, W

BITS = {d: [[code >> (47 - 6 * i - j) & 1 for j in range(6)] for i in range(8)] for code, d in _DIGITS.items()}
SPELLS = [("heal", 20), ("thunder", 30), ("quake", 999)]  # name, MP


def _icon(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A round icon of our own, as the game shows them: what belongs to it, plain grey, and coloured when chosen."""
    y, x = np.mgrid[:ICON_H, :ICON_W]
    grey = np.random.default_rng(k).integers(8, 40, (ICON_H, ICON_W, 1)) * 4
    return (y - 15) ** 2 + (x - 15) ** 2 < 196, grey.repeat(3, 2).astype(np.uint8), np.dstack([grey + 60, grey, grey // 2]).astype(np.uint8)


ICONS = {name: _icon(k) for k, name in enumerate(_ICONS)}


def wheel_looks() -> dict[str, np.ndarray]:
    """What Wheel has learned once it has seen them all."""
    return {name: np.stack([np.dstack([look, mask * 255]) * mask[..., None] for look in (grey, lit)]).astype(np.int16) for name, (mask, grey, lit) in ICONS.items()}


def triangle(f, x, y, colour, down=False):
    for i in range(5):
        half = 4 - i if down else i
        f[y + i, x - half : x + half + 1] = colour


def number(f, value, x, y, colour):
    for k, c in enumerate(str(value)):
        m = np.array(BITS[int(c)], bool)
        f[y : y + 8, x + 6 * k : x + 6 * k + 6][m] = colour


class FakeFight:
    PLACES = [(240, 90), (275, 120)]

    def __init__(self, enemies=((40, 60, 100), (90, 50, 60)), party=((100, 100, 50, 50), (80, 80, 90, 90)), blow=10, last_page=None, spells=SPELLS, bare=0.0):
        self.enemies = [list(e) for e in enemies]  # x, y, HP
        self.party = [list(p) for p in party]
        self.spells = spells
        self.blow = blow  # what each of our people loses per round
        self.mode, self.turn, self.icon, self.cell, self.target = "wheel", 0, "attack", 0, 0
        self.act = None
        self.orders: list[tuple] = []
        self.log: list[tuple] = []  # every order ever given
        self.pops: list[tuple] = []  # kind, value, x, y while the round plays
        self.auto = False
        self.t0 = 0.0
        self.eaten = 0  # key presses that get lost
        self.ground = (70, 60, 50)
        self.t = 0.0
        self.aim_t = 0.0
        self.speech = None  # pages spoken in the middle of the next round
        self.stare = 0.0  # so long nothing moves after the blows
        self.failed = None  # so long into the next round "no effect" comes up for 0.7 s, and the blows after it wait
        self.note_t = -1.0
        self.bare, self.since = bare, None  # so long after the first picture there are no wheel and no panels yet

    @property
    def won(self):
        return self.mode == "wheel" and not self.enemies

    def usable(self, icon):
        return icon != "joint" or len(self.party) > 1

    # --- keys
    def tap(self, k, t):
        self.t = t
        if self.eaten:
            self.eaten -= 1
        elif self.mode == "play":
            self.auto = self.auto and k != "esc"
        elif self.mode == "wheel":
            if k in ("up", "left", "right", "down"):
                icon = next(n for n, i in _ICONS.items() if i[0] == k)
                self.icon = icon if self.usable(icon) else self.icon
            elif k == "a":
                self.auto = True
                self._all_attack()
            elif k == "r":
                self._all_attack()
            elif k == "d":
                self._order("defend", None)
            elif k == "e":
                self.mode, self.act, self.cell = "items", "item", 0
            elif k == "enter" and self.icon == "attack":
                self.mode, self.act, self.target = "aim", "attack", 0
            elif k == "enter" and self.icon == "magic":
                self.mode, self.cell = "spells", 0
        elif self.mode in ("spells", "items"):
            n = len(self.spells) if self.mode == "spells" else 5
            self.cell = min(max(self.cell + {"left": -1, "right": 1, "up": -3, "down": 3}.get(k, 0), 0), n - 1)
            if k == "esc":
                self.mode = "wheel"
            elif k == "enter":
                if self.mode == "spells":
                    name, mp = self.spells[self.cell]
                    if self.party[self.turn][2] < mp:
                        return
                    self.act = name
                self.mode, self.target = "aim", 0
        elif self.mode == "aim":
            n = len(self.party) if self.act in ("heal", "item") else len(self.enemies)
            if k == "right":
                self.target = (self.target + 1) % n
            elif k == "esc":
                self.mode = "wheel"
            elif k == "enter":
                self._order(self.act, self.target)

    def _order(self, act, target):
        self.orders.append((act, target))
        self.log.append((act, target))
        self.mode, self.icon = "wheel", "attack"
        self.turn += 1
        if self.turn == len(self.party):
            self._play()

    def _all_attack(self):
        self.orders = [("attack", 0)] * len(self.party)
        self._play()

    def _play(self):
        self.mode, self.t0, self.pops, self.turn = "play", self.t, [], 0
        for who, (act, target) in enumerate(self.orders):
            if act in ("attack", "thunder") and self.enemies:
                e = self.enemies[min(target, len(self.enemies) - 1)]
                n = 15 if act == "attack" else 45
                e[2] -= n
                self.pops.append(("掉", n, e[0], e[1] - 20))
                self.party[who][2] -= 30 if act == "thunder" else 0
            elif act == "heal":
                self.party[target][0] = min(self.party[target][1], self.party[target][0] + 33)
                self.pops.append(("补", 33, self.PLACES[target][0], self.PLACES[target][1] - 30))
        self.enemies = [e for e in self.enemies if e[2] > 0]
        for p, (x, y) in zip(self.party, self.PLACES):
            if self.enemies:
                p[0] = max(0, p[0] - self.blow)
                self.pops.append(("掉", self.blow, x, y - 25))
        self.orders = []

    def tick(self, t):
        self.t = t
        self.since = t if self.since is None else self.since
        # A single enemy is chosen by the game itself: for a moment neither wheel nor list shows.
        if self.mode == "aim" and self.act not in ("heal", "item") and len(self.enemies) == 1:
            self.aim_t = self.aim_t or t
            if t - self.aim_t > 0.12:
                self._order(self.act, 0)
        if self.mode != "aim":
            self.aim_t = 0.0
        if self.mode == "play" and self.failed is not None and t - self.t0 > self.failed:
            self.t0, self.note_t, self.failed = self.t0 + 0.7, t, None
        if self.mode == "play" and t - self.t0 > 0.6 * len(self.pops) + 0.8 + self.stare:
            if not any(p[0] for p in self.party):
                self.mode = "lost"
            else:
                self.mode = "wheel"
                if self.auto and self.enemies:
                    self._all_attack()

    # --- picture
    def draw(self):
        f = np.full((H, W, 3), self.ground, np.uint8)
        if self.mode == "lost":
            f[:], f[::3] = (92, 0, 0), (120, 0, 0)  # the battlefield, dyed red
            return f
        for i, (x, y, _) in enumerate(self.enemies):
            lit = self.mode == "aim" and self.act not in ("heal", "item") and i == self.target and int(self.t / 0.1) % 2
            f[y - 12 : y + 12, x - 12 : x + 12] = 180 if lit else 110
        if self.mode == "play" and self.t - self.note_t < 0.7:
            f[60:85, 80:180] = BOX
            f[100:115, 130:160] = int(self.t * 10) % 2 * 90
            return f
        if self.mode == "play":
            k = int((self.t - self.t0) / 0.6)
            if k < len(self.pops):
                kind, n, x, y = self.pops[k]
                number(f, n, x, y - int((self.t - self.t0) % 0.6 * 20), BLUE if kind == "掉" else CREAM)
            elif self.stare:
                return f
            f[195, int(self.t * 40) % 300] = 255
            if self.speech is None and int(self.t * 20) % 8 == 0:
                f[60:85, 80:180] = BOX  # flames that look like a message for one picture
            f[100:115, 130:160] = int(self.t * 10) % 2 * 90  # something always moves
            return f
        if self.since is not None and self.t - self.since < self.bare:
            return f
        for i, (hp, top, mp, top_mp) in enumerate(self.party):
            x = 118 + 77 * i
            f[165:200, x - 26 : x + 47] = (154, 128, 90)
            f[166:199, x - 25 : x + 45] = (48, 20, 8)
            number(f, hp, x, 170, CREAM)
            number(f, top, x + 23, 173, CREAM)
            number(f, mp, x, 186, TEAL)
            number(f, top_mp, x + 23, 189, TEAL)
        if self.mode == "wheel":
            for name, (_, x, y) in _ICONS.items():
                mask, grey, lit = ICONS[name]
                part = f[y : y + ICON_H, x : x + ICON_W]
                look = lit if name == self.icon else grey if self.usable(name) else grey * np.uint8([1, 0, 0])
                part[mask[: len(part)]] = look[: len(part)][mask[: len(part)]]
            x, y = self.PLACES[self.turn]
            triangle(f, x, y - 45, (252, 252, 232))
        elif self.mode == "aim" and self.act in ("heal", "item"):
            x, y = self.PLACES[self.target]
            triangle(f, x, y - 45, (236, 148, 132), down=True)
        elif self.mode == "aim":
            x, y = self.PLACES[self.turn]
            triangle(f, x, y - 45, (252, 252, 232))  # it stays while a target is chosen
        elif self.mode in ("spells", "items"):
            row, col = divmod(self.cell, 3)
            if self.mode == "spells":
                f[8:26, 6:88] = BOX
                f[48:145, 14:306] = (108, 24, 8)
                top = max(0, min(row - 2, (len(self.spells) - 1) // 3 - 4))  # five rows show, the chosen one in the middle
                for i in range(3 * top, min(len(self.spells), 3 * top + 15)):
                    a, b = 52 + 18 * (i // 3 - top), 40 + 87 * (i % 3)
                    f[a : a + 12, b : b + 48][np.random.default_rng(i).random((12, 48)) < 0.4] = 190
                row -= top
                x, y = 64 + 87 * col, 64 + 18 * row
            else:
                f[4:130, 4:316] = BOX
                for a, b in FRAME_X:
                    f[4:130, a:b] = FRAME
                x, y = 44 + 100 * col, 22 + 18 * row
            triangle(f, x, y, (252, 252, 232))
        return f
