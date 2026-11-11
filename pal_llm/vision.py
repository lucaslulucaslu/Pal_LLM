"""Pixel-only helpers: what a human sees, made easier to talk about.

Nothing here reads game memory. The overlay adds a labelled grid and a compass
explaining the isometric arrow-key mapping, drawn in margins around the frame.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MARGIN = 28
LEGEND_W = 240


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("consola.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rescale(img: Image.Image, width: int) -> Image.Image:
    if img.width == width:
        return img
    h = round(img.height * width / img.width)
    return img.resize((width, h), Image.Resampling.NEAREST)


def col_label(i: int) -> str:
    return chr(ord("A") + i)


def annotate(img: Image.Image, cols: int, rows: int, minimap: Image.Image | None = None) -> Image.Image:
    """Grid (A1 = top-left cell) + isometric compass legend (+ explored-area map) on the right."""
    w, h = img.size
    canvas = Image.new("RGB", (MARGIN + w + LEGEND_W, MARGIN + h), (24, 24, 24))
    canvas.paste(img, (MARGIN, MARGIN))

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = _font(16)
    cw, ch = w / cols, h / rows
    for c in range(cols + 1):
        x = MARGIN + round(c * cw)
        d.line([(x, MARGIN), (x, MARGIN + h)], fill=(255, 255, 0, 70), width=1)
    for r in range(rows + 1):
        y = MARGIN + round(r * ch)
        d.line([(MARGIN, y), (MARGIN + w, y)], fill=(255, 255, 0, 70), width=1)
    for c in range(cols):
        d.text((MARGIN + (c + 0.5) * cw - 5, 5), col_label(c), font=f, fill=(255, 230, 80, 255))
    for r in range(rows):
        d.text((6, MARGIN + (r + 0.5) * ch - 9), str(r + 1), font=f, fill=(255, 230, 80, 255))

    # Compass: what each arrow key does on screen
    lx, cy = MARGIN + w + LEGEND_W // 2, MARGIN + 110
    L = 42
    arrows = {"UP": (1, -1), "RIGHT": (1, 1), "DOWN": (-1, 1), "LEFT": (-1, -1)}
    sf = _font(13)
    for name, (dx, dy) in arrows.items():
        ex, ey = lx + dx * L * 0.8, cy + dy * L * 0.5
        d.line([(lx, cy), (ex, ey)], fill=(120, 220, 255, 255), width=3)
        d.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=(120, 220, 255, 255))
        tx = ex + (6 if dx > 0 else -6 - 7 * len(name))
        d.text((tx, ey - 8), name, font=sf, fill=(255, 255, 255, 255))
    d.text((MARGIN + w + 10, MARGIN + 8), "Arrow keys\non screen:", font=sf, fill=(200, 200, 200, 255))
    out = Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")
    if minimap is not None:
        out.paste(minimap, (MARGIN + w + (LEGEND_W - minimap.width) // 2, MARGIN + 190))
    return out


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def change_percent(a: Image.Image, b: Image.Image, pixel_delta: int = 24) -> float:
    """Percent of pixels that changed noticeably (0 = identical).

    Counting changed pixels (rather than averaging the difference) makes a new
    line of dialogue text register clearly (~4-26%), while a blocked walk only
    animates the hero sprite (well under 1%). Calibrated on run 20261110-195339.
    """
    size = (320, 240)
    x = np.asarray(a.convert("L").resize(size), dtype=np.int16)
    y = np.asarray(b.convert("L").resize(size), dtype=np.int16)
    return float((np.abs(x - y) > pixel_delta).mean() * 100.0)
