"""For scripts in the workshop: `from lab import runs, events, action, frames, frame, state_before, sheet, keep, temporary`."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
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
    with av.open(str(RUNS / run / "game.mkv")) as c:
        s = c.streams.video[0]
        for back in (0, 5, 30, 300):  # it goes back to the last key frame before that by itself
            c.seek(max(0, int((t - back) / s.time_base)), stream=s)
            best = None
            for g in c.decode(s):
                if best is not None and float(g.pts * s.time_base) > t:
                    break
                best = g
                if float(g.pts * s.time_base) > t:
                    break  # nothing before t from here
            if best is not None and float(best.pts * s.time_base) <= t or back == 300 and best is not None:
                return best.to_ndarray(format="rgb24")
    raise StopIteration


def usage(run: str) -> str:
    """Where the player's actions go: the tools by how often they were used, and what it did over and over."""
    ev = events(run)
    calls = [e for e in ev if e["type"] == "call"]
    results = {e["n"]: e for e in ev if e["type"] == "result"}
    if not calls:
        return "这次录像里没有动作。"
    total, by = ev[-1]["t"], defaultdict(list)
    for c in calls:
        by[c["tool"]].append(results.get(c["n"], {}))
    acting = sum(e.get("seconds", 0) for e in results.values())
    lines = [f"{run}：{len(calls)} 个动作，{total / 60:.0f} 分钟，其中工具动作 {acting / 60:.0f} 分钟，其余是玩家在想。"]
    for name, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        bad = sum(bool(e.get("error")) or e.get("ok") is False for e in rs)
        lines.append(f"  {name}：{len(rs)} 次，共 {sum(e.get('seconds', 0) for e in rs):.0f} 秒" + (f"，没办成 {bad} 次" if bad else ""))
    signs = [c["tool"] + " " + _what(c["args"]) for c in calls]
    often: Counter[tuple[str, ...]] = Counter()
    for k in range(1, 6):
        i = 0
        while i + k <= len(signs):  # what does not overlap
            part = tuple(signs[i : i + k])
            if len(set(part)) > 1 or k == 1:
                often[part] += 1
            i += 1
    worth = sorted(((n - 1) * len(p), n, p) for p, n in often.items() if n >= 3)[::-1]
    shown: list[tuple[str, ...]] = []
    for _, n, p in worth:
        if len(shown) >= 10:
            break
        if not any(" → ".join(p) in " → ".join(q) for q in shown):
            shown.append(p)
            lines.append(f"  一再重复（{n} 次）：{' → '.join(p)}")
    row = max((sum(1 for _ in g), k) for k, g in groupby(signs))
    if row[0] >= 4:
        lines.append(f"  最长的一串相同动作：{row[1]} 连着 {row[0]} 次")
    return "\n".join(lines)


def _what(args: dict) -> str:
    """The arguments without positions and numbers, which are never the same twice."""
    said = {k: v for k, v in args.items() if k != "why" and not isinstance(v, (int, float)) or isinstance(v, bool)}
    return json.dumps(said, ensure_ascii=False)[:120] if said else ""


def state_before(run: str) -> Path:
    """What the program had remembered when the run began: the player's notes, saves, and whatever the kit keeps, such as maps."""
    return RUNS / run / "state_before"


def temporary() -> Path:
    """An empty folder for something to try things on, such as a copy of the maps. It goes when the script ends: copies that nobody
    took away, 260 MB each, once filled the system drive with 22 GB in a day."""
    folder = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


def keep(picture: np.ndarray, name: str) -> Path:
    """Save a recorded picture for a test, which gets it back with the fixture `sample`: sample("name")."""
    folder = Path(os.environ["LAB_CODE"]) / "games" / os.environ["LAB_GAME"] / "samples"
    folder.mkdir(exist_ok=True)
    Image.fromarray(picture).save(folder / f"{name}.png")
    return folder / f"{name}.png"


def sheet(pictures: list[tuple[str, np.ndarray]], columns: int = 4, width: int = 1600) -> Image.Image:
    """Several pictures on one, each with a label, made smaller if they would be wider than this together."""
    h, w = pictures[0][1].shape[:2]
    if k := max(1, -(-columns * w // width)):
        small = [(label, np.asarray(Image.fromarray(f).resize((w // k, h // k), Image.Resampling.BOX)) if k > 1 else f) for label, f in pictures]
        pictures, (h, w) = small, small[0][1].shape[:2]
    rows = -(-len(pictures) // columns)
    out = Image.new("RGB", (columns * (w + 4), rows * (h + 16)), (30, 30, 30))
    d = ImageDraw.Draw(out)
    for i, (label, f) in enumerate(pictures):
        x, y = i % columns * (w + 4), i // columns * (h + 16)
        out.paste(Image.fromarray(f), (x, y + 14))
        d.text((x + 2, y + 1), label, fill=(255, 255, 120))
    return out
