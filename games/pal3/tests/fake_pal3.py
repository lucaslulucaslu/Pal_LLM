"""A little 仙剑三: a made-up place with walls, the small map of it on the screen, a hero who walks by the arrow keys of whatever way
the view looks, and rooms, talks and another place to go to."""

import math

import numpy as np
from PIL import Image, ImageDraw

from games.pal3.atlas import FLOOR, HERO, LEFT, NORTH, SIZE, SOLID, TILT, TOP, UNSEEN, WALL
from pal_llm.controls import Hands
from pal_llm.pictures import widened

INK = {FLOOR: (52, 74, 100), WALL: (177, 105, 38), SOLID: (10, 116, 121)}
WAYS = {"up": 0, "right": 90, "down": 180, "left": 270}
SPEED = 25  # px of the small map in a second
CLOSE = 4  # px on the screen, to the side, for one of the small map; up and down half of that


def place(rooms, size=(700, 700), bridges=(), rocks=0) -> np.ndarray:
    """Codes of a place: solid all over but for these boxes (x, y, x2, y2), which have walls around them, with some rocks along them."""
    out = np.full((size[1], size[0]), SOLID, np.uint8)
    for x, y, x2, y2 in rooms:
        part = out[y - 6 : y2 + 6, x - 6 : x2 + 6]
        part[part == SOLID] = WALL
    for x, y, x2, y2 in (*rooms, *bridges):
        out[y:y2, x:x2] = FLOOR
    rng = np.random.default_rng(3)
    ys, xs = np.nonzero(out == WALL)
    for i in rng.integers(0, len(ys), rocks):
        h, w = rng.integers(2, 5, 2)
        out[ys[i] - h : ys[i] + h, xs[i] - w : xs[i] + w] = WALL
    for x, y, x2, y2 in rooms:  # they leave the middle free
        out[y + 5 : y2 - 5, x + 5 : x2 - 5] = FLOOR
    return out


class Pal3:
    gone, title, pid = False, "PAL3--SOFTSTAR.sh", None
    hands = Hands(0)

    def __init__(self, places, at=(200, 200), north=0.0, exits=None, doors=(), dark=(), glow=25):
        self.places, self.i, self.at, self.north = places, 0, [float(v) for v in at], north
        self.exits, self.doors = exits or {}, doors  # (place, box) → (place, where to); boxes that lead into a room
        self.lit = {i: np.zeros_like(places[i], bool) for i in dark}  # places of which the small map shows only what he has been near
        self.glow = glow  # px that light up on each side of him there: not the same in every place
        self.night = FLOOR  # what the rest of it looks like
        self.flicker = 0.0  # share of the black line around walls that looks like wall for a moment; 0: there is no such line
        self.rng = np.random.default_rng(3)
        self.t, self.down, self.held, self.log = 0.0, set(), False, []
        self.talk, self.indoors, self.dark = 0.0, False, 0.0  # talk, dark: until when
        self.cursor = (35.0, 567.0)  # on the compass: then he does not walk
        self.shut = False  # the small map
        self.jumps, self.flight = {}, None  # (place, box) → where the right button takes him from there; (from, to, since when)
        self.tired = 0  # so many jumps fail first
        self.leap = 0  # px: so far he leaps from anywhere, if there is ground; otherwise he only hops
        self.hill = 0.0  # degrees: ground that lies farther than this from straight up the screen is hidden; he turns elsewhere and hops on the spot. 0: none
        self.veil = None  # looking that way, give or take 50 degrees, a hill hides him and the ground: a click goes to its slope, and he leaps away
        self.load = 0.8  # s of black before the next place is there
        self.visits = [0]  # the places he has been to, one after the other
        self.people = []  # (x, y): nobody gets closer than 6 px
        self.arrows = []  # (place, (x, y), degrees from north): yellow arrows on the ground. With any there he walks to where the left button clicks
        self.goes = None  # where to
        self.slabs = {}  # place → where its ground is a way of slabs: teal on the small map, with a line for the way that is drawn a fifth as far to the north and south of him as it is

    # --- the picture ---------------------------------------------------------------------------------------------------------
    def capture(self) -> np.ndarray:
        if self.t < self.dark:
            return np.zeros((600, 800, 3), np.uint8)
        f = np.full((600, 800, 3), (90, 110, 70), np.uint8)
        f[52:92, 765:800][:13] = (90, 90, 230)  # the frame of the portrait: a third of it blue
        if self.indoors:
            return f
        if self.shut:
            return self._compass(f)
        self._arrows(f)
        x, y = (int(round(v)) for v in self.at)
        place = self.places[self.i]
        if self.i in self.lit:
            self.lit[self.i][max(0, y - self.glow) : y + self.glow - 1, max(0, x - self.glow - 1) : x + self.glow - 2] = True
            if self.flicker:
                line = widened(place == WALL, 1) & (place != WALL)
                place = np.where(line, np.where(self.rng.random(place.shape) < self.flicker, WALL, UNSEEN), place)
            place = np.where(self.lit[self.i], place, self.night)
        codes = np.pad(place, 200, constant_values=self.night)[y + 200 - HERO[0] : y + 200 - HERO[0] + SIZE[0], x + 200 - HERO[1] : x + 200 - HERO[1] + SIZE[1]]
        part = np.zeros((*SIZE, 3), np.uint8)
        for code, colour in INK.items():
            part[codes == code] = colour
        if self.i in self.slabs:
            slabs = np.pad(self.slabs[self.i], 200)[y + 200 - HERO[0] : y + 200 - HERO[0] + SIZE[0], x + 200 - HERO[1] : x + 200 - HERO[1] + SIZE[1]]
            part[slabs] = INK[SOLID]
            for c in np.flatnonzero(slabs.any(0)):
                r = np.flatnonzero(slabs[:, c]).mean() - HERO[0]
                part[round(HERO[0] + r / 5), c] = (80, 122, 88)
        f[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1]] = part
        f[HERO[0] + TOP - 4 : HERO[0] + TOP + 5, HERO[1] + LEFT - 4 : HERO[1] + LEFT + 5] = (255, 240, 80)
        f[385:560, 36:39], f[385:562, 215:219] = (119, 131, 199), (40, 40, 140)
        f = self._compass(f)
        x, y = (int(v) for v in self.cursor)
        if LEFT <= x < LEFT + SIZE[1] - 20 and TOP <= y < TOP + SIZE[0] - 34:  # it lies on the small map: a blade, nearly white
            for i in range(20):
                f[y + i, x + i // 2 : x + i // 2 + 8] = (235, 235, 240)
        if self.t < self.talk:
            f[450:590, 6:796] = (6, 3, 22)
            f[450:590, (6, 795)] = (10, 254, 254)  # the frame of the box
        return f

    def _arrows(self, f: np.ndarray) -> None:
        im = Image.fromarray(f)
        for i, (x, y), way in self.arrows:
            if i != self.i:
                continue
            a, t = math.radians(self.north), math.radians(way - self.north)
            dx, dy = x - self.at[0], y - self.at[1]
            mx, my = 400 + CLOSE * (dx * math.cos(a) + dy * math.sin(a)), 310 + CLOSE / 2 * (dy * math.cos(a) - dx * math.sin(a))
            on = lambda ahead, aside: (mx + ahead * math.sin(t) + aside * math.cos(t), my - ahead * math.cos(t) / 2 + aside * math.sin(t) / 2)  # noqa: E731, B023
            for n, colour in enumerate(((254, 180, 28), (254, 207, 62), (254, 242, 76))):
                ImageDraw.Draw(im).polygon([on(20 * n - 30, -18), on(20 * n - 30, 18), on(20 * n - 11, 0)], fill=colour)
        f[:] = np.asarray(im)

    def _compass(self, f: np.ndarray) -> np.ndarray:
        """It lies on the corner of the small map."""
        im = Image.fromarray(f)
        a = math.radians(-self.north - TILT)
        x, y = NORTH[0] + 18 * math.sin(a), NORTH[1] - 18 * math.cos(a)
        ImageDraw.Draw(im).rectangle((x - 4, y - 3, x + 4, y + 3), fill=(250, 250, 60))
        return np.asarray(im).copy()

    def capture_full(self) -> Image.Image:
        return Image.fromarray(self.capture())

    # --- time ------------------------------------------------------------------------------------------------------------------
    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        assert not self.held
        while seconds > 0:
            dt = min(0.02, seconds)
            seconds -= dt
            self.t += dt
            if self.flight:
                a, b, since = self.flight
                part = min(1.0, (self.t - since) / 0.6)
                self.at = [p + (q - p) * part for p, q in zip(a, b)]
                self.flight = None if part == 1 else self.flight
                continue
            if self.down and self.t >= max(self.talk, self.dark) and not self.indoors and math.dist(self.cursor, NORTH) > 40:
                self._walk(dt)
            elif self.goes and self.t >= max(self.talk, self.dark):
                a = math.atan2(self.goes[0] - self.at[0], self.at[1] - self.goes[1])
                before = list(self.at)
                self._step(dt, a)
                if math.dist(self.at, before) < SPEED * dt * 0.2 or self.goes and math.dist(self.at, self.goes) < 1:
                    self.goes = None

    def _walk(self, dt: float) -> None:
        x = sum(math.sin(math.radians(WAYS[k])) for k in self.down)
        y = sum(math.cos(math.radians(WAYS[k])) for k in self.down)
        if math.hypot(x, y) < 0.1:
            return
        self._step(dt, math.atan2(x, y) + math.radians(self.north))

    def _step(self, dt: float, a: float) -> None:
        for dx, dy in ((math.sin(a), -math.cos(a)), (math.sin(a), 0), (0, -math.cos(a))):  # he slides along the walls
            to = self.at[0] + SPEED * dt * dx, self.at[1] + SPEED * dt * dy
            free = self.places[self.i][int(round(to[1])), int(round(to[0]))] == FLOOR
            if free and all(math.dist(to, p) >= 6 or math.dist(to, p) > math.dist(self.at, p) for p in self.people):
                self.at = list(to)
                break
        for (i, (x, y, x2, y2)), (to, at) in self.exits.items():
            if i == self.i and x <= self.at[0] < x2 and y <= self.at[1] < y2:
                self.i, self.at, self.dark, self.goes = to, [float(v) for v in at], self.t + self.load, None
                self.visits.append(to)
                return
        for x, y, x2, y2 in self.doors:
            if x <= self.at[0] < x2 and y <= self.at[1] < y2:
                self.indoors, self.dark = True, self.t + 0.5

    def hold(self) -> None:
        self.held = True

    def release(self) -> None:
        self.held = False

    def point(self, x: float, y: float, seconds: float = 0.5) -> np.ndarray:
        self.release()
        self.cursor = x, y
        self.sleep(seconds)
        return self.capture()

    def scroll(self, x: float, y: float, notches: int) -> None:
        self.release()
        self.cursor = x, y
        self.log.append("wheel")
        self.north = (self.north + 8.2 * notches) % 360
        self.sleep(0.05 * abs(notches))

    def key_down(self, key: str) -> None:
        self.release()
        self.log.append(key)
        self.goes = None
        self.down.add(key)

    def key_up(self, key: str) -> None:
        self.down.discard(key)

    def tap(self, key: str, ms: int = 60) -> None:
        self.release()
        self.log.append(key)
        self.sleep(ms / 1000)

    def click(self, x: float, y: float, button: str = "left", seconds: float = 0) -> None:
        self.release()
        self.cursor = x, y
        self.log.append(f"{button} button")
        if self.arrows and button == "left" and math.dist(self.cursor, NORTH) > 40:
            a, dx, dy = math.radians(self.north), (x - 400) / CLOSE, 2 * (y - 310) / CLOSE
            self.goes = self.at[0] + dx * math.cos(a) - dy * math.sin(a), self.at[1] + dx * math.sin(a) + dy * math.cos(a)
        if self.veil is not None and button == "right" and not self.flight and abs((self.north - self.veil + 180) % 360 - 180) < 50:
            a = math.radians(self.north)
            to = self.at[0] - 10 * math.sin(a), self.at[1] + 10 * math.cos(a)
            if self.places[self.i][round(to[1]), round(to[0])] == FLOOR:
                self.flight = tuple(self.at), to, self.t
            self.sleep(0.05)
            return
        if self.leap and button == "right" and not self.flight:
            aim = math.atan2(x - 400, 2 * (310 - y)) + math.radians(self.north)
            to = self.at[0] + self.leap * math.sin(aim), self.at[1] - self.leap * math.cos(aim)
            if self.places[self.i][round(to[1]), round(to[0])] == FLOOR:
                self.flight = tuple(self.at), to, self.t
        for (i, (x, y, x2, y2)), to in self.jumps.items():
            if button == "right" and i == self.i and x <= self.at[0] < x2 and y <= self.at[1] < y2 and not self.flight:
                self.tired -= 1
                aim = math.degrees(math.atan2(self.cursor[0] - 400, 2 * (310 - self.cursor[1])))  # he jumps to the ground under the cursor
                off = (aim + self.north - math.degrees(math.atan2(to[0] - self.at[0], self.at[1] - to[1])) + 180) % 360 - 180
                if self.tired < 0 and abs(off) < 40 and (not self.hill or abs((aim + 180) % 360 - 180) < self.hill):
                    self.flight = tuple(self.at), to, self.t
                break
        self.sleep(0.05)
