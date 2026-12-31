"""A game that does what 《新仙剑奇侠传》 does with its picture: a painting, a hero who walks on it by 8 px, and a view that follows him
until it comes to the edge."""

from __future__ import annotations

import numpy as np
from PIL import Image

W, H = 640, 480
WAYS = {"up": (0, -8), "down": (0, 8), "left": (-8, 0), "right": (8, 0)}


def painting(w: int, h: int, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    coarse = Image.fromarray(r.integers(20, 200, (h // 24 + 1, w // 24 + 1, 3), np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    return (np.asarray(coarse).astype(np.int16) + r.integers(-12, 13, (h, w, 1))).clip(0, 255).astype(np.uint8)


def figure(seed: int) -> list[np.ndarray]:
    """Four steps of somebody 28 x 70 px large; 0, 0, 0 is see-through."""
    r, out = np.random.default_rng(seed), []
    ys, xs = np.mgrid[:70, :28]
    for i in range(4):
        body = ((xs - 14 - (ys > 45) * (i - 1.5) * 3) / 12) ** 2 + ((ys - 35) / 35) ** 2 < 1
        out.append(np.where(body[..., None], r.integers(1, 255, (70, 28, 3), np.uint8), 0).astype(np.uint8))
    return out


class Painted:
    """The game: `place` is (painting, where he is)."""

    def __init__(self, seed: int = 1):
        self.him, self.step = figure(seed + 100), 0
        self.ground, self.at, self.others, self.walls = painting(1600, 1200, seed), (405, 402), [], np.zeros((1200, 1600), bool)
        self.slippery = True  # walking against a wall he slides along it, if there is a way at a slant to where he is told to go

    @property
    def view(self) -> tuple[int, int]:
        h, w = self.ground.shape[:2]
        return min(max(0, self.at[0] - 317), max(0, w - W)), min(max(0, self.at[1] - 250), max(0, h - H))

    def walk(self, way: str) -> bool:
        x, y = self.at[0] + sum(WAYS[k][0] for k in way.split("+")), self.at[1] + sum(WAYS[k][1] for k in way.split("+"))
        self.step += 1
        h, w = self.ground.shape[:2]
        ways = [(x, y)]
        if self.slippery and "+" in way:
            ways += [(x, self.at[1]), (self.at[0], y)]
        elif self.slippery:
            ways += [(x + (8 * i if way in ("up", "down") else 0), y + (8 * i if way in ("left", "right") else 0)) for i in (-1, 1)]
        for x, y in ways:
            if 16 <= x < w - 16 and 72 <= y < h - 2 and not self.walls[y, x]:
                self.at = x, y
                return True
        return False

    def picture(self) -> np.ndarray:
        x, y = self.view
        f = np.zeros((H, W, 3), np.uint8)
        part = self.ground[y : y + H, x : x + W]
        f[: part.shape[0], : part.shape[1]] = part
        for (ox, oy), look in self.others:
            self._draw(f, (ox - x, oy - y), look)
        self._draw(f, (self.at[0] - x, self.at[1] - y), self.him[self.step % 4])
        return f

    @staticmethod
    def _draw(f: np.ndarray, at: tuple[int, int], look: np.ndarray) -> None:
        h, w = look.shape[:2]
        x, y = at[0] - w // 2, at[1] - h + 2
        a, b, c, d = max(0, y), min(H, y + h), max(0, x), min(W, x + w)
        if a < b and c < d:
            s = look[a - y : b - y, c - x : d - x]
            f[a:b, c:d] = np.where(s.any(2, keepdims=True), s, f[a:b, c:d])
