"""For scripts in the workshop: `from lab import frames, frame, events, action, world_before, sheet`."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

RUNS = Path(os.environ.get("LAB_RUNS", "runs"))


def runs() -> list[str]:
    """Names of all recorded runs, oldest first."""
    return sorted(p.parent.name for p in RUNS.glob("*/game.mkv"))


def read(steps: Path) -> list[dict]:
    out = []
    for line in steps.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # the last line of a run that is still going on, or broke off
    return out


def events(run: str) -> list[dict]:
    """Everything that was logged. "t" is in seconds on the same clock as the frames."""
    steps = RUNS / run / "steps.jsonl"
    return _events(steps, steps.stat().st_size)


@lru_cache(4)
def _events(steps: Path, size: int) -> list[dict]:
    return read(steps)  # again when the file has grown: the player may be playing this one right now


def action(run: str, n: int) -> dict[str, dict]:
    """The events of action n by type: call, act, freeze, result."""
    return {e["type"]: e for e in events(run) if e.get("n") == n and e["type"] in ("call", "act", "freeze", "result")}


def frames(run: str, start: float, end: float, every: float = 0.0):
    """(t, picture as height x width x 3 uint8) from the recording. A frame is only stored when the picture changed."""
    with av.open(str(RUNS / run / "game.mkv")) as c:
        s = c.streams.video[0]
        c.seek(max(0, int(start / s.time_base)), stream=s)
        last = -1e9
        for g in c.decode(s):
            t = float(g.pts * s.time_base)
            if t > end:
                return
            if t >= start and t - last >= every:
                last = t
                yield t, g.to_ndarray(format="rgb24")


def frame(run: str, t: float) -> np.ndarray:
    """What was on screen at time t."""
    best = None
    for back in (3, 30, 300):
        for _, f in frames(run, max(0, t - back), t):
            best = f
        if best is not None:
            return best
    return next(f for _, f in frames(run, t, t + 300))


def world_before(run: str):
    """The maps as they were when the run began. None if they were not kept."""
    from pal_llm.world import World

    folder = RUNS / run / "state_before" / "areas"
    return World(folder) if folder.exists() else None


def sheet(pictures: list[tuple[str, np.ndarray]], columns: int = 4) -> Image.Image:
    """Several pictures on one, each with a label."""
    h, w = pictures[0][1].shape[:2]
    rows = -(-len(pictures) // columns)
    out = Image.new("RGB", (columns * (w + 4), rows * (h + 16)), (30, 30, 30))
    d = ImageDraw.Draw(out)
    for i, (label, f) in enumerate(pictures):
        x, y = i % columns * (w + 4), i // columns * (h + 16)
        out.paste(Image.fromarray(f), (x, y + 14))
        d.text((x + 2, y + 1), label, fill=(255, 255, 120))
    return out
