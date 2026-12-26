"""Battles: one order per fighter, every key checked on screen. After each round the player gets the numbers
(who lost how much, what the blows did), so that it can judge its own tactics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from pal_llm import config

from . import vision
from .vision import SX, SY, _is, changed, daylight, in_battle, is_night, menu_page_open, read_text_state

# --- reading the battle screen ------------------------------------------------
_ICONS = {"attack": ("up", 27, 139), "magic": ("left", 0, 154), "joint": ("right", 55, 154), "other": ("down", 27, 169)}
ICON_W, ICON_H = 31, 32

# The game's small digits: 6x8 cells, read row by row as bits.
_DIGITS = {0x736DB6DB6700: 0, 0x638618618F00: 1, 0xF0618C630F80: 2, 0xF0619C186F00: 3, 0x10C734F84100: 4,
           0xFB0C3C186F00: 5, 0x736C3CDB6700: 6, 0xF8618C630C00: 7, 0x736D9CDB6700: 8, 0x736D9E186700: 9}  # fmt: skip
CREAM, TEAL, BLUE = (212, 200, 168), (80, 184, 148), (120, 156, 232)  # HP and healing, MP, damage
OUR_SIDE = 175  # native x: enemies stand left of it


def looks() -> Path:
    """Where Wheel keeps what it has learned: next to the program, and no part of it."""
    return config.PROJECT_ROOT / "looks" / "xianjian" / "battle_wheel.png"


class Wheel:
    """The command wheel's icons, learned from the game itself: pictures from the game do not come with this program.

    An icon is plain grey, and coloured when it is chosen. So once each has been chosen, whatever is coloured in one
    picture and the same grey in all others belongs to that icon, and the rest is battlefield."""

    def __init__(self):
        self.icons: dict[str, np.ndarray] = {}  # name → two pictures, grey and chosen, the fourth layer says what belongs to it
        self.by_day = True
        if looks().exists():
            im = Image.open(looks())
            a = np.asarray(im.convert("RGBA")).astype(np.int16)
            for i, name in enumerate(_ICONS):
                icon = np.stack([a[y : y + ICON_H, ICON_W * i : ICON_W * (i + 1)] for y in (0, ICON_H)])
                if icon[..., 3].any():
                    self.icons[name] = icon
            self.by_day = im.info.get("light") != "night"

    @staticmethod
    def _part(day: np.ndarray, name: str) -> np.ndarray:
        """Where this icon is. The lowest one reaches below the picture."""
        _, x, y = _ICONS[name]
        part = day[y : y + ICON_H, x : x + ICON_W].astype(np.int16)
        return np.pad(part, ((0, ICON_H - part.shape[0]), (0, 0), (0, 0)), constant_values=-99)

    def chosen(self, day: np.ndarray) -> str | None:
        """Which icon is lit? "?" for one we do not know, None if the wheel is not on screen."""
        lit, seen = "?", 0
        for name, looks in self.icons.items():
            part = self._part(day, name)
            for k, look in enumerate(looks):
                if (np.abs(part - look[..., :3]).max(2) <= 10)[look[..., 3] > 0].mean() > 0.9:
                    seen += 1
                    lit = name if k else lit
                    break
        return lit if seen >= 2 else None  # an icon that cannot be used now looks different

    def moved(self, before: np.ndarray, now: np.ndarray, name: str) -> bool:
        """Has this icon just been chosen? The key may get lost, or the icon cannot be used now."""
        return (np.abs(self._part(now, name) - self._part(before, name)).max(2) > 10).sum() >= 250

    def learn(self, shots: dict[str, list[np.ndarray]], by_day: bool = True) -> list[str]:
        """`shots`: pictures of the screen with each icon chosen. Returns the names of those that can be told now."""
        found = {}
        for name in [n for n in shots if shots[n]] if sum(map(bool, shots.values())) >= 3 else []:  # two do not show what is battlefield
            own = np.stack([self._part(f, name) for f in shots[name]])
            rest = np.stack([self._part(f, name) for n in shots if n != name for f in shots[n]])
            still = np.logical_and(*((np.abs(p - p[0]).max(3) <= 2).all(0) for p in (own, rest))) & (rest[0] >= 0).all(2)
            grey = np.ptp(rest[0], axis=2) <= (2 if by_day else 12)  # colours of the night are only known roughly
            mask = still & grey & (np.abs(own[0] - rest[0]).max(2) > 10)
            if 250 <= mask.sum() <= 850:  # they have 541 to 608, rim included, of 992
                found[name] = np.stack([np.dstack([look, mask * 255]) * mask[..., None] for look in (rest[0], own[0])])
        if self.icons and self.by_day and not by_day:  # what we know from the day is better
            found = {name: look for name, look in found.items() if name not in self.icons}
            by_day = True
        if found:
            self.icons, self.by_day = {**self.icons, **found}, by_day
            self._save()
        return list(self.icons)

    def _save(self) -> None:
        out = np.zeros((2 * ICON_H, ICON_W * len(_ICONS), 4), np.uint8)
        for i, name in enumerate(_ICONS):
            if name in self.icons:
                out[:, ICON_W * i : ICON_W * (i + 1)] = np.concatenate(self.icons[name])
        note = PngInfo()
        note.add_text("light", "day" if self.by_day else "night")
        looks().parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(looks(), pnginfo=note)


def numbers(day: np.ndarray, colour) -> list[tuple[int, int, int]]:
    """All numbers printed in this colour: (value, x, y of the first digit)."""
    m = _is(day, colour, 8)
    code = np.zeros((vision.H - 7, vision.W - 5), np.int64)
    for i in range(8):
        for j in range(6):
            code = code << 1 | m[i : i + vision.H - 7, j : j + vision.W - 5]
    found = {(int(y), int(x)): _DIGITS[int(code[y, x])] for y, x in np.argwhere(np.isin(code, list(_DIGITS)))}
    out = []
    for (y, x), d in sorted(found.items()):
        if (y, x - 6) in found:
            continue
        value, k = d, x + 6
        while (y, k) in found:
            value, k = value * 10 + found[(y, k)], k + 6
        out.append((value, x, y))
    return out


@dataclass
class Fighter:
    hp: int
    max_hp: int
    mp: int
    max_mp: int


def party(day: np.ndarray) -> list[Fighter]:
    """HP and MP from the panels at the bottom, left to right."""
    hp, mp, out = numbers(day[:], CREAM), numbers(day[:], TEAL), []
    for i in range(3):
        x0 = 118 + 77 * i
        vals = []
        for ns, y in ((hp, 170), (mp, 186)):
            now = [v for v, x, yy in ns if x0 <= x < x0 + 24 and abs(yy - y) <= 1]
            top = [v for v, x, yy in ns if x0 + 22 <= x < x0 + 46 and abs(yy - y - 3) <= 1]
            vals += [now[0] if now else None, top[0] if top else None]
        if None in vals:
            break
        out.append(Fighter(*vals))
    return out


def pointer(day: np.ndarray, down: bool = False) -> tuple[int, int] | None:
    """Tip of the little triangle: ▲ at a list entry or over the fighter to command, ▼ (red) over an ally chosen as target."""
    for colour in ((236, 148, 132),) if down else ((252, 252, 232), (220, 184, 140)):
        m = np.pad(_is(day, colour, 10), ((0, 5), (5, 5)))
        score = np.zeros((vision.H, vision.W), np.int16)
        for i in range(5):
            half = 4 - i if down else i
            for j in range(-half, half + 1):
                score += m[i : i + vision.H, 5 + j : 5 + j + vision.W]
        beside = m[0 : vision.H, 5 - 2 : 5 - 2 + vision.W] | m[0 : vision.H, 5 + 2 : 5 + 2 + vision.W]
        ok = (score >= 23) & (True if down else ~beside)
        if ok.any():
            y, x = np.argwhere(ok)[0]
            return int(x), int(y)
    return None


def _list_origin(day: np.ndarray) -> tuple[int, int, int]:
    """Tip of the triangle at the first entry (x, y) and the distance between columns."""
    spells = _is(day[8:26, 6:88], vision.BOX, 6).mean() > 0.5  # the box with the MP cost
    return (64, 64, 87) if spells else (44, 22, 100)


def list_cell(day: np.ndarray) -> tuple[int, int] | None:
    """Row and column (from 1) of the chosen entry in the open list of spells or items, as it stands on the screen."""
    at = pointer(day)
    if not at or not menu_page_open(day):
        return None
    x0, y0, dx = _list_origin(day)
    return round((at[1] - y0) / 18) + 1, round((at[0] - x0) / dx) + 1


def scrolled(day: np.ndarray, other: np.ndarray) -> bool:
    """Do two pictures of an open list show different entries? The triangle and the colour of the chosen one do not count."""
    y = _list_origin(day)[1]
    a, b = (f[y - 12 : y + 78, 16:304, 1] > 110 for f in (day, other))
    return bool((a != b).mean() > 0.02)


def is_defeat(frame: np.ndarray) -> bool:
    """Everyone is down: the whole picture turns red, even its darkest spots. A pool of blood is red up to 70%, and a
    flash in a cutscene is one flat red with no battlefield in it. A place in red light can be red all over, but its
    shadows stay black: its darkest spot has 0.00 of the mean red, in a defeat it has 0.35 to 0.71, also while fading."""
    r, other = frame[::2, ::2, 0].astype(int), frame[::2, ::2, 1:].max(2)
    return bool(((r > 25) & (other < 0.35 * r)).mean() > 0.88 and r.std() > 3 and r.min() > 0.17 * r.mean())


# --- giving orders ------------------------------------------------------------
ACTS = ("attack", "magic", "joint", "item", "throw", "defend", "best", "flee")
CN_ACT = {"attack": "攻击", "magic": "仙术", "joint": "合击", "item": "用道具", "throw": "投掷", "defend": "防御", "best": "最强仙术", "flee": "逃跑"}
_SHORTCUT = {"defend": "d", "best": "f", "flee": "q"}
LISTS = ("magic", "item", "throw")  # these open a list to choose from


@dataclass
class Round:
    """What one round did."""

    end: str = "timeout"  # "turn" | "text" (boxes: the spoils) | "speech" | "lost" | "still" | "timeout" | "list" (opened to look at, no round yet)
    hits: list[tuple[str, int, int, int]] = field(default_factory=list)  # (kind, value, x, y) in order


class Battle:
    def __init__(self, win):
        self.win = win
        self.history: list[str] = []  # the rounds of this fight, for looking back
        self.lost = False
        self.over = True
        self.won = False  # we have seen the spoils: it has ended, even if we do not know the place we are in now
        self.fallen = False  # somebody of ours went down in the last round
        self._text_since: float | None = None
        self._speech = False
        self._night = False
        self._before: list[Fighter] = []  # how we stood before the round
        self._live: list[list] = []  # the numbers on screen when we last looked: kind, value, x, when, y, place in Round.hits
        self.wheel = Wheel()
        self._looked = False  # in this fight, at what the icons look like

    # --- looking ---------------------------------------------------------
    def _day(self, raw: np.ndarray) -> np.ndarray:
        night = is_night(raw)
        self._night = self._night if night is None else night
        return daylight(raw, self._night)

    def see(self) -> np.ndarray:
        return self._day(self.win.capture())

    def state(self, day: np.ndarray) -> str:
        if menu_page_open(day):
            return "list"
        if not in_battle(day, self._night):
            return "away"  # the round is playing, or the fight is over
        return "wheel" if self.wheel.chosen(day) else "aim"

    def _text(self, raw: np.ndarray) -> bool:
        """Is there text on screen, and not just for a moment? Flames can look like letters."""
        now = self.win.now()
        kind = read_text_state(raw).kind
        if kind not in ("talk", "message", "choice"):
            self._text_since = None
        elif self._text_since is None:
            self._text_since, self._speech = now, kind == "talk"
        return self._text_since is not None and now - self._text_since > 0.3

    def _until(self, test, timeout: float = 1.5) -> np.ndarray | None:
        end = self.win.now() + timeout
        while True:
            f = self.see()
            if test(f):
                return f
            if self.win.now() >= end:
                return None
            self.win.sleep(0.04)

    def _my_turn(self, timeout: float = 12.0) -> np.ndarray | None:
        """Wait for the wheel, leaving any list or target choice that is still open."""
        end, self._text_since = self.win.now() + timeout, None
        while self.win.now() < end:
            f = self.see()
            s = self.state(f)
            if s == "wheel" and pointer(f):
                if self.wheel.by_day or self._night or self._looked:
                    return f
                self._learn()  # by day the colours are exact
            elif s == "aim" and len(self.wheel.icons) < 2 and pointer(f):  # the wheel, or somebody has left a target open
                if self._looked:
                    return None
                self._learn()
                s = self.state(self.see())
            if s in ("list", "aim"):
                if self._until(lambda g: self.state(g) == "wheel", 0.6) is None:
                    self.win.tap("esc")
                    self.win.sleep(0.3)
            elif self._text(f):
                return None
            else:
                self.win.sleep(0.05)
        return None

    def _learn(self) -> None:
        """Choose each icon a few times to see what they look like."""
        shots, before = {name: [] for name in _ICONS}, self.see()
        for _ in range(3):  # a key may get lost, and somebody alone cannot choose 合击
            for name in ("magic", "joint", "other", "attack"):  # the last one is where the game itself begins
                self.win.tap(_ICONS[name][0])
                self.win.sleep(0.3)
                now = self.see()
                if self.wheel.moved(before, now, name):
                    shots[name].append(now)
                    before = now
            if not any(shots.values()):
                return  # this is not the wheel
            if min(map(len, shots.values())) >= 2:  # what moves behind the icons shows in the second one
                break
        self._looked = True
        known = self.wheel.learn(shots, not self._night)
        print(f"（记下了战斗指令图标的样子：{'、'.join(known) or '还没认出来'}）", flush=True)

    # --- one order ---------------------------------------------------------
    def _icon(self, name: str) -> bool:
        chosen = self.wheel.chosen
        for _ in range(4):
            if self._until(lambda f: chosen(f) == name, 0.1) is not None:
                return True
            self.win.tap(_ICONS[name][0])
            if self._until(lambda f: chosen(f) == name, 0.6) is not None:
                return True
            if name not in self.wheel.icons and not self._looked:
                self._learn()  # one that could not be used when we looked first, such as 合击 for somebody alone
        if name not in self.wheel.icons:  # we do not know its look, but we can see whether the key does something
            self.win.tap(_ICONS["attack" if name == "magic" else "magic"][0])
            self.win.sleep(0.3)
            before = self.see()
            self.win.tap(_ICONS[name][0])
            return self._until(lambda f: self.wheel.moved(before, f, name), 0.6) is not None
        return False

    def _choose(self, row: int, col: int) -> bool:
        """Move to an entry of the open list, which may be shorter than thought. Long lists scroll, so rows are counted
        from the first one of all: up to the top, then down one by one."""
        f = self._until(lambda g: list_cell(g) is not None, 1.5)
        if f is None:
            return False

        def press(key: str) -> bool:
            nonlocal f
            old, cell = f, list_cell(f)
            for _ in range(2):  # a key may get lost
                self.win.tap(key)
                if (g := self._until(lambda g: (c := list_cell(g)) is not None and (c != cell or scrolled(g, old)), 0.6)) is not None:
                    f = g
                    return key != "down" or list_cell(g)[0] > cell[0] or scrolled(g, old)  # below the last row it only jumps to the last entry
            return False

        for _ in range(60):
            if list_cell(f)[0] == 1:  # a list that has scrolled keeps the chosen row in the middle
                break
            if not press("up"):
                return False
        if not all(press("down") for _ in range(row - 1)):
            return False
        while (at := list_cell(f)[1]) != col:
            if not press("right" if at < col else "left") or list_cell(f)[1] == at:
                return False
        return True

    def _target(self) -> tuple[int, int] | None:
        """Native position of the target chosen now: ▼ over an ally, or the enemy that flashes brighter."""
        frames, end = [], self.win.now() + 0.45
        while self.win.now() < end:
            f = self.see()
            if p := pointer(f, down=True):
                return p
            frames.append(f.astype(np.int32).sum(2)[:138])
            self.win.sleep(0.02)
        total = [int(f.sum()) for f in frames]
        d = frames[int(np.argmax(total))] - frames[int(np.argmin(total))]
        c = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        n = 24
        box = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]  # animations cancel out, a flash does not
        if box.max() < 40 * n * n // 4:
            return None
        y, x = np.unravel_index(int(box.argmax()), box.shape)
        return int(x) + n // 2, int(y) + n // 2

    def _aim(self, want: tuple[float, float] | None) -> str:
        """Choose the target nearest to `want` (native pixels). Returns where it ended up, for the report."""
        at = self._target()
        if want is None or at is None:
            return "默认目标"

        def off(p):
            return abs(p[0] - want[0]) + abs(p[1] - want[1])

        def near(p, q):
            return abs(p[0] - q[0]) + abs(p[1] - q[1]) < 16

        seen = [at]
        for _ in range(8):  # once round all targets
            self.win.tap("right")
            self.win.sleep(0.12)
            p = self._target()
            if p is None or near(p, seen[0]) or near(p, seen[-1]):
                at = p or at
                break
            seen.append(p)
            at = p
        best = min(seen, key=off)
        for _ in range(8):
            if near(at, best):
                break
            self.win.tap("right")
            self.win.sleep(0.12)
            at = self._target() or at
        return f"目标({round(at[0] * SX)},{round(at[1] * SY)})"

    def _give(self, o: dict, turn: np.ndarray) -> tuple[bool, str]:
        """One fighter's order. Returns (given?, what was done or what went wrong)."""
        act, who = o["act"], pointer(turn)

        def given(f):
            s = self.state(f)
            p = pointer(f) if s == "wheel" else None
            return s == "away" or bool(p and who and abs(p[0] - who[0]) > 15)

        name = CN_ACT[act]
        if act in _SHORTCUT:
            self.win.tap(_SHORTCUT[act])
        elif act in ("item", "throw"):
            self.win.tap("e" if act == "item" else "w")
        else:
            if not self._icon(act):
                return False, f"{name}这个指令现在选不了"
            self.win.tap("enter")
        if act in LISTS:
            if self._until(lambda f: self.state(f) == "list", 1.5) is None:
                return False, f"{name}的列表没有打开"
            if not o.get("row"):
                return True, f"{name}的列表开着，看清后再下指令，用 row、col 指明第几行第几列。"
            row, col = int(o["row"]), int(o.get("col") or 1)
            if not self._choose(row, col):
                return False, f"{name}的列表里移不到第 {row} 行第 {col} 列"
            name = o.get("name") or f"{name}({row},{col})"
            # A key may get lost while the game stutters. When it is heard, the list is gone within 0.25 s of getting to the
            # entry (about 300 orders measured), so after 1 s it is not just late: a late one and a second one would give
            # the next fighter's order too. On an entry that cannot be used the second one does nothing.
            for _ in range(2):
                self.win.tap("enter")
                if self._until(lambda f: self.state(f) != "list", 1.0) is not None:
                    break
            else:
                return False, f"{name}选不了：按了两次回车，列表都还开着（可能是真气不够，或现在不能用）"
        f = self._until(lambda f: given(f) or self.state(f) == "aim", 1.5)
        if f is None:
            return False, f"{name}没有反应"
        # With a single enemy the game picks the target itself, and the wheel is gone only for a moment:
        # one more enter would then be the next fighter's order.
        if given(f) or self._until(given, 0.4) is not None:
            return True, name
        want = (o["x"] / SX, o["y"] / SY) if o.get("x") is not None and o.get("y") is not None else None
        name += "→" + self._aim(want)
        if given(self.see()):
            return True, name
        self.win.tap("enter")
        if self._until(given, 1.5) is None:
            return False, f"{name}没有确认成功"
        return True, name

    # --- a round -----------------------------------------------------------
    def watch(self, timeout: float = 45.0, stop_auto_below: int = 0, goes_on: bool = False) -> Round:
        """Follow the round until we can act again, noting every number that pops up. `goes_on`: the same round as before."""
        win, r, t0 = self.win, Round(), self.win.now()
        gone, last, still, hurt = goes_on, None, None, 0
        # A number may still be on screen that was counted before somebody spoke.
        live = [[*e[:3], t0, e[4], None] for e in self._live if goes_on and t0 - e[3] < 1.0]
        self._text_since = None
        while win.now() - t0 < timeout:
            raw, now = win.capture(), win.now()
            f = self._day(raw)
            if is_defeat(raw):
                r.end = "lost"
                break
            if self._text(raw):
                r.end = "speech" if self._speech else "text"
                break
            s = self.state(f)
            if s == "away" and vision.spoils(raw):
                gone = True  # the experience is printed in the colour of healing
            elif s == "away":
                gone = True
                live = [e for e in live if now - e[3] < 0.4]
                for kind, colour in (("掉", BLUE), ("补", CREAM)):
                    for v, x, y in numbers(f, colour):
                        # The same number again, a little higher, or a part of it with some digits hidden.
                        old = next((e for e in live if e[0] == kind and abs(e[2] - x) <= 12 and -2 <= e[4] - y <= 14 and (str(v) in str(e[1]) or str(e[1]) in str(v))), None)
                        if old:
                            old[3], old[4] = now, y
                            if v > old[1] and old[5] is not None:
                                hurt += v - old[1] if kind == "掉" and x >= OUR_SIDE else 0
                                old[1] = v
                                r.hits[old[5]] = (kind, v, x, y)
                        else:
                            live.append([kind, v, x, now, y, len(r.hits)])
                            r.hits.append((kind, v, x, y))
                            hurt += v if kind == "掉" and x >= OUR_SIDE else 0
                if stop_auto_below and hurt >= stop_auto_below:
                    win.tap("esc")  # ends the game's automatic attacking
                    stop_auto_below = 0
            elif s == "wheel" and (gone or now - t0 > 3.0):
                r.end = "turn"
                break
            still = (still or now) if last is not None and changed(last, f) < 0.004 else None
            if gone and still and now - still > 4.0:  # an enemy who calls for help makes all stand still for over 2 s
                r.end = "still"
                break
            last = f
            win.sleep(0.05)
        self._live = live
        return r

    def report(self, orders: str, before: list[Fighter], r: Round) -> str:
        """One round in words and numbers."""
        self._before = before
        text = "；".join([f"指令：{orders}", *self._numbers(r)])
        self.history.append(f"第{len(self.history) + 1}回合 {text}")
        if r.end == "lost":
            self.defeat()
        return text

    def rest_of_round(self) -> tuple[str, Round]:
        """People speak in the middle of a round too (when a friend falls…), or a message says that a spell had no effect.
        What happened after that."""
        r = self.watch(30.0, goes_on=True)
        text = "；".join(self._numbers(r))
        if text and self.history:
            self.history[-1] += "；" + text
        if r.end == "lost":
            self.defeat()
        return text, r

    def _numbers(self, r: Round) -> list[str]:
        before = self._before

        def hits(kind, ours):
            h = [(v, x, y) for k, v, x, y in r.hits if k == kind and (x >= OUR_SIDE) == ours]
            if len(h) > 8:
                return f"{len(h)} 次共 {sum(v for v, _, _ in h)}"
            return "、".join(f"{v}({round(x * SX)},{round(y * SY)})" for v, x, y in h)

        lines = []
        if h := hits("掉", False):
            lines.append(f"敌方掉血：{h}")
        if h := hits("掉", True):
            lines.append(f"我方掉血：{h}")
        if h := hits("补", True):
            lines.append(f"我方回复：{h}")
        after = party(self.see()) if r.end == "turn" else []
        self.fallen = any(p.hp == 0 < q.hp for p, q in zip(after, before))
        for i, p in enumerate(after):
            q = before[i] if i < len(before) else p
            lines.append(f"第{i + 1}人：体力 {q.hp}→{p.hp}/{p.max_hp}，真气 {q.mp}→{p.mp}/{p.max_mp}")
        if r.end == "lost":
            lines.append("全员倒下，这一仗输了。画面停住后按 space，游戏会读回最近的存档。")
        return lines

    def defeat(self) -> None:
        if not self.over:  # the red screen stays until a key is pressed: count it once
            self.lost = self.over = True

    @property
    def ended(self) -> bool:
        return self.over or self.won

    def notice_spoils(self, raw: np.ndarray) -> None:
        if not self.over and vision.spoils(raw):
            self.won = True

    def begin(self) -> None:
        if self.ended:
            self.history, self.over, self.won, self.lost, self._looked = [], False, False, False, False

    def _no_turn(self) -> str:
        if self._looked and len(self.wheel.icons) < 2:
            return "没有轮到我们下指令：程序认不出战斗指令的图标。这一仗请用 press_keys 按方向键和回车自己选。"
        return "没有轮到我们下指令。"

    def orders(self, orders: list[dict]) -> tuple[str, Round | None]:
        """Give each fighter an order, then watch the round. Returns (report, how the round ended or None)."""
        self.begin()
        done: list[str] = []
        before: list[Fighter] = []
        for k, o in enumerate(orders, 1):
            f = self._my_turn(12.0 if k == 1 else 1.5)
            if f is None:
                if k == 1:
                    return self._no_turn(), None
                break  # fewer fighters can act than there are orders
            before = before or party(f)
            ok, what = self._give(o, f)
            head = f"已下的指令：{'；'.join(done)}。" if done else ""
            if not ok:
                return f"{head}第 {k} 条没下成：{what}。", None
            if o["act"] in LISTS and not o.get("row"):  # only to be looked at: that is done, but any orders after it are not
                left = len(orders) - k
                return f"{head}{what}" + (f"后面的 {left} 条没下成。" if left else ""), None if left else Round("list")
            done.append(what)
        self.win.sleep(0.25)
        f = self.see()
        if self.state(f) == "wheel":
            return f"已下的指令：{'；'.join(done)}。还有人在等指令（头上有 ▲ 的那个），只给他补一条就行。", None
        r = self.watch()
        return self.report("；".join(done), before, r), r

    def auto(self, key: str) -> tuple[str, Round | None]:
        """a: everyone attacks until the fight is over. r: everyone repeats the last orders, one round."""
        self.begin()
        f = self._my_turn()
        if f is None:
            return self._no_turn(), None
        before = party(f)
        self.win.tap(key)
        r = self.watch(120.0 if key == "a" else 45.0, sum(p.hp for p in before) // 2 if key == "a" else 0)
        return self.report("全体自动普攻" if key == "a" else "全体重复上回合", before, r), r
