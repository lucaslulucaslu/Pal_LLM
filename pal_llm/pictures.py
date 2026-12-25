"""What every game needs of pictures: comparing them, and making them ready for the model."""

from __future__ import annotations

import base64
import io
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def differing(a: np.ndarray, b: np.ndarray, by: int = 24) -> np.ndarray:
    """Which pixels differ visibly?"""
    return np.abs(a.astype(np.int16) - b).max(2) > by


def changed(a: np.ndarray, b: np.ndarray, by: int = 24) -> float:
    """Fraction of pixels that differ visibly."""
    return float(differing(a, b, by).mean())


def widened(mask: np.ndarray, by: int) -> np.ndarray:
    """The marked pixels and all that are up to `by` px beside them."""
    k = 2 * by + 1
    n = np.pad(mask, ((by + 1, by), (by + 1, by))).cumsum(0).cumsum(1)
    return n[k:, k:] - n[:-k, k:] - n[k:, :-k] + n[:-k, :-k] > 0


@lru_cache(64)
def font(size: int) -> ImageFont.ImageFont:
    for name in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Shrunk to go into this size, never enlarged, with whole pixels averaged: small writing stays legible."""
    k = min(1.0, size[0] / img.width, size[1] / img.height)
    return img if k == 1 else img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.BOX)


def rulers(img: Image.Image, every: int = 120) -> Image.Image:
    """Faint pixel rulers so positions can be read off accurately."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d, f = ImageDraw.Draw(layer), font(13)
    for x in range(every, img.width, every):
        d.line([(x, 0), (x, img.height)], fill=(255, 255, 0, 45))
        d.text((x + 3, 1), str(x), font=f, fill=(255, 235, 90, 230))
    for y in range(every, img.height, every):
        d.line([(0, y), (img.width, y)], fill=(255, 255, 0, 45))
        d.text((3, y + 1), str(y), font=f, fill=(255, 235, 90, 230))
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def strips(pages: list[np.ndarray], width: int = 1280, height: int = 1500) -> Image.Image:
    """Several pictures of the same screen on one sheet, numbered: only the part that changes between them if that is
    small (the text in a box), else all of them made smaller."""
    a = np.stack([p.astype(np.int16) for p in pages])
    moved = (np.abs(a - a[0]).max(3) > 40).any(0) if len(pages) > 1 else np.ones(pages[0].shape[:2], bool)
    ys, xs = np.nonzero(moved)
    h, w = moved.shape
    if len(ys) and (ys.max() - ys.min()) * (xs.max() - xs.min()) < 0.45 * h * w:
        m = 12
        box = np.s_[max(0, ys.min() - m) : ys.max() + m, max(0, xs.min() - m) : xs.max() + m]
        ims, columns = [Image.fromarray(p[box]) for p in pages], 1
    else:
        ims, columns = [Image.fromarray(p) for p in pages], 1 if len(pages) == 1 else 2
    rows = -(-len(ims) // columns)
    k = min(1.0, (width / columns - 34) / ims[0].width, (height / rows - 6) / ims[0].height)
    ims = [i.resize((max(1, round(i.width * k)), max(1, round(i.height * k))), Image.Resampling.BOX) for i in ims] if k < 1 else ims
    cw, ch = ims[0].width + 34, ims[0].height + 6
    out = Image.new("RGB", (columns * cw, rows * ch), (0, 90, 140))
    d = ImageDraw.Draw(out)
    for i, im in enumerate(ims):
        x, y = i % columns * cw, i // columns * ch
        out.paste(im, (x + 30, y))
        d.text((x + 6, y + 4), str(i + 1), font=font(18), fill=(255, 255, 255))
    return out


def encode(img: Image.Image, exact: bool = True) -> tuple[bytes, str]:
    """(file contents, ending). `exact`: without any loss, right for pixel graphics; photographs grow far too large that way."""
    buf = io.BytesIO()
    img.save(buf, "PNG") if exact else img.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue(), "png" if exact else "jpg"


def content(data: bytes, ending: str) -> dict:
    """A picture as the model gets it."""
    return {"type": "image", "data": base64.standard_b64encode(data).decode("ascii"), "mimeType": "image/png" if ending == "png" else "image/jpeg"}
