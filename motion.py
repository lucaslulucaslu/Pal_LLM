"""Estimate how far the hero walked between two frames, from pixels only.

Pal's camera follows the hero, so the background scroll equals the hero's
displacement in the world (what a human perceives as "I walked two tiles").

Calibrated live (SDLPAL, 2026-11-10), at the 320x240 analysis resolution:
one tile step = (±16, ±9.7) px, and
  UP = (+16, −9.7)  RIGHT = (+16, +9.7)  DOWN = (−16, +9.7)  LEFT = (−16, −9.7)
Holding an arrow for 200 ms walks 2-3 tiles.

Pitfalls handled:
- The hero sprite sits still at screen centre while the world scrolls, which
  biases correlation towards "no shift" → the centre is masked out.
- Floors are periodic diamond tiles, so correlation has several near-equal
  peaks → the top candidates are re-checked by actual pixel difference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

WORK_W, WORK_H = 320, 240
TILE_X, TILE_Y = 16.0, 9.7  # one isometric step at analysis resolution

# Hero sprite at screen centre (analysis px): masked out of the comparison.
_HERO_BOX = (138, 70, 182, 140)  # x0, y0, x1, y1


def _tukey(n: int, alpha: float = 0.3) -> np.ndarray:
    w = np.ones(n, dtype=np.float32)
    edge = int(alpha * (n - 1) / 2)
    if edge > 0:
        t = np.arange(edge, dtype=np.float32) / edge
        ramp = 0.5 * (1 - np.cos(np.pi * t))
        w[:edge], w[-edge:] = ramp, ramp[::-1]
    return w


_WIN = np.outer(_tukey(WORK_H), _tukey(WORK_W))
_MASK = np.ones((WORK_H, WORK_W), dtype=bool)
_MASK[_HERO_BOX[1] : _HERO_BOX[3], _HERO_BOX[0] : _HERO_BOX[2]] = False


@dataclass
class Shift:
    dx: float  # hero world displacement, analysis px (+x = right on screen)
    dy: float  # (+y = down on screen)
    residual: float  # mean abs pixel diff after alignment (0-255); high = unreliable
    overlap: float  # fraction of the frame that overlaps after alignment

    @property
    def moved(self) -> bool:
        return abs(self.dx) + abs(self.dy) >= 4.0

    @property
    def reliable(self) -> bool:
        return self.overlap > 0.35 and self.residual < 25.0

    def tiles(self) -> dict[str, float]:
        """Decompose into the four arrow-key directions (in tile steps)."""
        # Basis: UP=(+1,-1), RIGHT=(+1,+1) in tile units; DOWN/LEFT are negatives.
        u = self.dx / TILE_X
        v = self.dy / TILE_Y
        up = (u - v) / 2  # along UP axis (negative = DOWN)
        right = (u + v) / 2  # along RIGHT axis (negative = LEFT)
        return {"up": up, "right": right}

    def describe(self) -> str:
        if not self.reliable:
            return "movement unclear (scene changed or too little overlap)"
        if not self.moved:
            return "you did NOT move"
        t = self.tiles()
        parts = []
        for pos, neg, val in (("UP ↗", "DOWN ↙", t["up"]), ("RIGHT ↘", "LEFT ↖", t["right"])):
            n = round(val)
            if n:
                parts.append(f"{abs(n)} tile{'s' if abs(n) > 1 else ''} {pos if n > 0 else neg}")
        return "you moved " + (" and ".join(parts) if parts else "less than one tile")


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L").resize((WORK_W, WORK_H), Image.Resampling.BILINEAR), dtype=np.float32)


def _residual(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> tuple[float, float]:
    """Mean abs diff between before(a) and after(b) assuming the world scrolled so that
    a pixel at p in `a` appears at p - (dx, dy) in `b` (hero moved by +dx,+dy)."""
    h, w = a.shape
    ax0, ax1 = max(0, dx), min(w, w + dx)
    ay0, ay1 = max(0, dy), min(h, h + dy)
    if ax1 - ax0 < 8 or ay1 - ay0 < 8:
        return 255.0, 0.0
    pa = a[ay0:ay1, ax0:ax1]
    pb = b[ay0 - dy : ay1 - dy, ax0 - dx : ax1 - dx]
    m = _MASK[ay0:ay1, ax0:ax1] & _MASK[ay0 - dy : ay1 - dy, ax0 - dx : ax1 - dx]
    if m.sum() < 100:
        return 255.0, 0.0
    return float(np.abs(pa - pb)[m].mean()), (ax1 - ax0) * (ay1 - ay0) / (w * h)


def estimate_shift(before: Image.Image, after: Image.Image, candidates: int = 6) -> Shift:
    a, b = _gray(before), _gray(after)
    fa_in = np.where(_MASK, a - a[_MASK].mean(), 0) * _WIN
    fb_in = np.where(_MASK, b - b[_MASK].mean(), 0) * _WIN
    cross = np.fft.fft2(fa_in) * np.conj(np.fft.fft2(fb_in))
    cross /= np.abs(cross) + 1e-6
    corr = np.fft.ifft2(cross).real
    h, w = corr.shape

    # Top peaks (with simple non-maximum suppression), plus "no movement".
    cands: list[tuple[int, int]] = [(0, 0)]
    c = corr.copy()
    for _ in range(candidates):
        py, px = np.unravel_index(np.argmax(c), c.shape)
        dy = py - h if py > h // 2 else py
        dx = px - w if px > w // 2 else px
        cands.append((int(dx), int(dy)))
        c[max(0, py - 3) : py + 4, max(0, px - 3) : px + 4] = -np.inf

    best = min(((*_residual(a, b, dx, dy), dx, dy) for dx, dy in set(cands)), key=lambda r: r[0])
    res, overlap, dx, dy = best
    return Shift(dx=float(dx), dy=float(dy), residual=res, overlap=overlap)
