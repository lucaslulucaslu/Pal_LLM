"""Along a straight corridor the small map looks the same all the way: how far he has come is told by the scenery behind him, by the arrow and by his pace. In 锁妖塔陆层, where it was dark,
20261231-183034, t=1386 to 1790, corridors of 365 px were drawn 111 and 222 px long, and one floor became five maps."""

import math

import numpy as np
import pytest
from fake_pal3 import INK, place
from PIL import Image, ImageDraw

from games.pal3 import atlas as A

PACE, EVERY, ON_SCREEN = 14.0, 0.1, 7  # px/s; s between two looks; px on the screen for one of the small map


class Corridor:
    """He walks along, and the view follows him a bit late, as in the game."""

    def __init__(self, codes, x, y, glow=None, north=0.0, plain=False):
        self.codes, self.x, self.y, self.glow, self.north = codes, float(x), float(y), glow, north
        self.seen, self.view, self.way = self.x, self.x, 90
        self.lit = np.full(codes.shape, glow is None)
        rng = np.random.default_rng(5)
        blocks = np.kron(rng.integers(20, 120, (110, 1000), np.uint8), np.ones((6, 6), np.uint8))
        self.ground = np.full_like(blocks, 60) if plain else blocks
        self.maps = A.Atlas()

    def frame(self) -> np.ndarray:
        x, y = round(self.x), round(self.y)
        if self.glow:
            self.lit[y - self.glow : y + self.glow + 1, x - self.glow : x + self.glow + 1] = True
        left = 400 + round(self.view * ON_SCREEN)
        f = np.repeat(self.ground[:600, left : left + 800, None], 3, 2)
        r, c = y - A.HERO[0], x - A.HERO[1]
        codes = np.where(self.lit[r : r + A.SIZE[0], c : c + A.SIZE[1]], self.codes[r : r + A.SIZE[0], c : c + A.SIZE[1]], A.FLOOR)
        part = np.zeros((*A.SIZE, 3), np.uint8)
        for code, colour in INK.items():
            part[codes == code] = colour
        f[A.TOP : A.TOP + A.SIZE[0], A.LEFT : A.LEFT + A.SIZE[1]] = part
        f[385:560, 36:39], f[385:562, 215:219] = (119, 131, 199), (40, 40, 140)
        im = Image.fromarray(f)
        a, n = math.radians(self.way), math.radians(-self.north - A.TILT)
        at = lambda on, side: (A.LEFT + A.HERO[1] + 1 + 1.2 * (on * math.sin(a) + side * math.cos(a)), A.TOP + A.HERO[0] - on * math.cos(a) + side * math.sin(a))  # noqa: E731
        ImageDraw.Draw(im).polygon([at(5, 0), at(-8.4, 5), at(-5, 0), at(-8.4, -5)], fill=(255, 255, 90))
        nx, ny = A.NORTH[0] + 18 * math.sin(n), A.NORTH[1] - 18 * math.cos(n)
        ImageDraw.Draw(im).rectangle((nx - 4, ny - 3, nx + 4, ny + 3), fill=(250, 250, 60))
        return np.asarray(im)

    def go(self, seconds: float, pace: float = PACE, keys: bool = True) -> None:
        self.way = 90 if pace >= 0 else 270
        for _ in range(round(seconds / EVERY)):
            self.x += pace * EVERY
            self.view += (self.x - self.view) * (1 - math.exp(-EVERY / 0.2))
            self.maps.look(self.frame(), EVERY, keys)

    def off(self, start) -> float:
        return self.maps.pos[0] - (self.x - start)


@pytest.fixture
def long() -> np.ndarray:
    return place([(90, 90, 640, 104), (90, 120, 640, 134)], (740, 230))


def test_the_arrow_tells_which_way_he_goes(sample):
    for part, way in zip(np.split(sample("corridors"), 4, 1), (90, 0, 180, 270), strict=True):
        f = np.zeros((600, 800, 3), np.uint8)
        f[384:600, :224] = part
        assert abs((A.faces(f) - way + 180) % 360 - 180) <= 15, way
    assert A.faces(np.zeros((600, 800, 3), np.uint8)) is None


def test_a_dark_corridor_gets_as_long_as_it_is(long):
    w = Corridor(long, 100, 97, glow=25)
    w.go(1, 0)
    for _ in range(4):
        w.go(5)
        w.go(1, 0, keys=False)
    assert w.x - 100 == pytest.approx(280) and len(w.maps.areas) == 1 and w.maps.sure
    assert abs(w.off(100)) <= 0.05 * 280, w.off(100)
    assert w.maps.area.stride == pytest.approx(PACE, rel=0.1)


def test_he_does_not_drift_on_while_he_stands(long):
    """The view goes on for a while after he has stopped."""
    w = Corridor(long, 100, 97)
    w.go(1, 0)
    for _ in range(2):
        w.go(5)
        w.go(1, 0, keys=False)
    assert (off := abs(w.off(100))) <= 15
    at = w.maps.pos
    w.go(5, 0)  # he runs against a post: the keys are down, but nothing moves
    assert w.maps.pos == at, off


def test_the_end_of_the_corridor_puts_him_right(long):
    """What has added up on the way goes away when there is something to see."""
    w = Corridor(long, 100, 97)
    w.go(1, 0)
    w.go(5)
    w.go(1, 0)
    w.maps.area.strides = [1.06 * PACE] * A.STRIDES[3]  # his pace is not known that well
    while w.x < 530:
        w.go(5)
    assert len(w.maps.areas) == 1 and abs(w.off(100)) > 10
    w.maps.area.codes[:] = A.UNSEEN  # of all that he has drawn until now only the true picture is left
    r, c = w.maps.area.origin[1] - 97, w.maps.area.origin[0] - 100
    w.maps.area._room((600, 0), 200)
    r, c = w.maps.area.origin[1] - 97, w.maps.area.origin[0] - 100
    w.maps.area.codes[r : r + long.shape[0], c : c + long.shape[1]] = long
    while w.x < 625:
        w.go(1)
    assert abs(w.off(100)) <= 2 and len(w.maps.areas) == 1


def test_he_is_put_right_when_he_is_back_at_the_crossing():
    """He goes on for 2 s, stops for a moment and goes on again, and the view never comes to rest meanwhile: each time he is taken for some px farther than he is. After 250 px out of a crossing in 锁妖塔贰层 and back,
    20261231-214058, t=2572 to 2700, he was 57 px off. It was only looked for him 24 px around, so the crossing was drawn a second time over the first one, and a new map began."""
    w = Corridor(place([(90, 90, 640, 104), (200, 40, 214, 200)], (740, 230)), 207, 97)
    w.go(1, 0)
    w.maps.area.strides = [PACE] * A.STRIDES[3]
    w.go(2)
    crossing = w.maps.area.view((0, 0))
    while w.x < 540:
        w.go(2)
        w.go(0.4, 0)
    assert w.off(207) > 1.5 * A.ROUND[1]
    w.go(1, 0)
    while w.x > 180:
        w.go(2, -PACE)
    assert abs(w.off(207)) <= 3 and len(w.maps.areas) == 1 and w.maps.sure
    now = w.maps.area.view((0, 0))
    both = (now != A.UNSEEN) & (crossing != A.UNSEEN)
    assert (now == crossing)[both].mean() > 0.98


def test_nothing_is_told_by_a_scene_that_is_too_plain_or_turns(long):
    w = Corridor(long, 100, 97, plain=True)
    w.go(1, 0)
    assert w.maps._way_on is None
    w = Corridor(long, 100, 97)
    w.go(1, 0)
    assert w.maps._way_on == (0.0, 0.0)
    w.go(1)
    east, south = w.maps._way_on
    assert east == pytest.approx(EVERY, rel=0.1) and abs(south) < EVERY / 4
    w.north = 8.0
    w.go(EVERY)
    assert w.maps._way_on is None


def test_his_pace_is_kept_with_the_map(long, tmp_path):
    w = Corridor(long, 100, 97)
    w.maps.folder = tmp_path
    w.go(1, 0)
    w.go(6)
    w.maps.save()
    assert A.Atlas(tmp_path).area.stride == pytest.approx(w.maps.area.stride, abs=0.01) and w.maps.area.stride > 10
