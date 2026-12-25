"""Turn recorded runs into a video with sound: game, map, conversation and journal side by side.

Reads what recorder.py wrote and nothing else, so a run can be rendered again with another
layout or other timing at any time. The waiting while the model thinks is cut down.
"""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
from av.video.reformatter import ColorRange, Colorspace
from PIL import Image, ImageDraw

from .journal import SECTIONS as USUAL
from .pictures import font
from .tools import OURS

SIZE = (1920, 1080)  # 16:9, as on YouTube

BG, PANEL, LINE, NOW = (16, 18, 24), (24, 27, 35), (52, 58, 74), (46, 44, 50)
TEXT, DIM, GOLD, MODEL, PROGRAM = (232, 232, 228), (142, 148, 162), (246, 206, 110), (232, 156, 118), (118, 176, 232)

FPS = 30
LEAD = 0.7  # s the plan is up before the action starts
THINK_HOLD = 0.8  # s left of the model's thinking time, more if the plan is long
STILL = 1.2  # s kept of any other stretch in which nothing moves
RATE = 48000  # sound
FADE = 0.35  # s from one stretch of sound to the next
LAG = 0.6  # s the sound may be behind a picture that it belongs to
READ = 9.0  # characters read per second
QUICK = {"save_game": 3.0}  # routine that may run faster
FRESH = 6.0  # s a change in the notes stays marked
LEAF = 12.0  # s before a long note turns its page

SECTIONS = {k: v.partition("：")[0] for k, v in USUAL.items()}
# Recordings of before 2026-12-25 do not say what their tools and keys are called. They are all of 仙剑.
OLD_TOOLS = {
    "walk_to": "走过去", "walk_steps": "走几步", "walk_legs": "走几段", "talk_to": "搭话", "interact": "互动", "press_keys": "按键", "wait": "等待",
    "battle_round": "战斗", "battle_orders": "下指令", "view_map": "看地图", "walk_on_map": "按地图走", "travel_to": "前往", "mark_place": "做标记",
    "name_area": "给地方命名", "save_game": "存档", "load_game": "读档",
}  # fmt: skip
OLD_WORDS = {"enter": "确认", "space": "空格"}
# Keys as they are on the keyboard: in a menu "up" is up, whatever direction the hero would walk.
KEYS = {"up": "↑", "down": "↓", "left": "←", "right": "→"}


@dataclass(frozen=True)
class Layout:
    """Where everything goes, (x, y, width, height) each. The game keeps its shape: 4:3 gets 1120x840, 16:9 gets 1280x720."""

    game: tuple[int, int, int, int]
    map: tuple[int, int, int, int] | None
    chat: tuple[int, int, int, int]
    notes: dict[str, tuple[int, int, int, int]]


def layout(width: int, height: int, maps: bool = True, sections: tuple[str, ...] = ("quest", "places", "story", "lessons")) -> Layout:
    """For a game with frames of this size."""
    ratio = 4 / 3 if width == 320 and height == 200 else width / height  # that size was made for a 4:3 screen
    w = min(1280, round(840 * ratio / 2) * 2)
    h = round(w / ratio / 2) * 2
    side, below, each = SIZE[0] - w, SIZE[1] - h, SIZE[0] // len(sections)
    top = (350 if h > 800 else 270) if maps else 0
    return Layout(
        (0, 0, w, h),
        (w, 0, side, top) if maps else None,
        (w, top, side, h - top),
        {k: (each * i, h, each, below) for i, k in enumerate(sections)},
    )


# --- timing ----------------------------------------------------------------------
@dataclass
class Clock:
    """Piecewise linear: video seconds → recorded seconds."""

    video: list[float] = field(default_factory=lambda: [0.0])
    raw: list[float] = field(default_factory=lambda: [0.0])

    def add(self, raw_end: float, seconds: float) -> None:
        if raw_end >= self.raw[-1] and seconds >= 0:
            self.video.append(self.video[-1] + seconds)
            self.raw.append(raw_end)

    def at(self, v: float) -> float:
        i = min(max(1, bisect.bisect_right(self.video, v)), len(self.video) - 1)
        a, b = self.video[i - 1], self.video[i]
        return self.raw[i - 1] + (self.raw[i] - self.raw[i - 1]) * (min(1.0, (v - a) / (b - a)) if b > a else 1.0)


def _moving(clock: Clock, start: float, end: float, stamps: list[float], speed: float) -> None:
    """Play start..end, shortening every stretch without a new frame."""
    i, j = bisect.bisect_right(stamps, start), bisect.bisect_left(stamps, end)
    prev = start
    for t in [*stamps[i:j], end]:
        clock.add(t, min(t - prev, STILL) / speed)
        prev = t


def build_clock(events: list[dict], stamps: list[float], first: int, last: int) -> tuple[Clock, list[tuple[float, float]]]:
    """Also returns the recorded intervals in which the picture has to stand still (menu open, thinking)."""
    calls: dict[int, dict] = {}
    for e in events:
        if e["type"] in ("call", "act", "freeze", "result") and first <= e["n"] <= last:
            calls.setdefault(e["n"], {})[e["type"]] = e
    ns = [n for n in sorted(calls) if "result" in calls[n] and "call" in calls[n]]
    if not ns:
        raise SystemExit("No finished actions in that range.")
    begin = calls[ns[0]]["call"]["t"]
    clock, still, since = Clock([0.0], [begin]), [], None
    for e in events:  # looking at the map or naming a place leaves the game frozen, so go by the events
        if e["type"] == "freeze":
            since = e["t"]
        elif e["type"] == "act" and since is not None:
            still, since = [*still, (since, e["t"])], None
    if since is not None:
        still.append((since, float("inf")))
    for i, n in enumerate(ns):
        c = calls[n]
        call, done = c["call"]["t"], c["result"]["t"]
        act, freeze = c.get("act", c["call"])["t"], c.get("freeze", c["result"])["t"]
        after = calls[ns[i + 1]]["call"]["t"] if i + 1 < len(ns) else done + 1.5
        shown = clock.video[-1]
        clock.add(max(act, call + 0.001), LEAD)
        if freeze > act:
            _moving(clock, act, freeze, stamps, QUICK.get(c["call"]["tool"], 1.0))
        reading = len(c["call"]["args"].get("why", "")) / READ
        clock.add(after, max(THINK_HOLD, reading - (clock.video[-1] - shown)))
    return clock, still


# --- sound --------------------------------------------------------------------------
def sound_plan(events: list[dict], clock: Clock) -> list[tuple[float, float]]:
    """Stretches of recorded sound as (video second, recorded second) of their starts.

    Every cut in the picture would also cut the music. Walking and menus make no sound of their own, so there the
    music simply plays on and falls behind. It catches up before anything that has to fit: fights, talks, new places.
    """
    fits, act, area, moved = [], None, None, False
    for e in events:
        if e["type"] == "act":
            act, moved = e["t"], False
        elif e["type"] == "pos":
            moved, area = moved or e["area"] != area, e["area"]
        elif e["type"] == "result" and act is not None:
            if moved or area is None or e.get("pages") or e.get("tool", "").startswith("battle"):
                fits.append((act, e["t"]))
            act = None
    plan, k = [(0.0, clock.raw[0])], 0
    for v, v1, raw, raw1 in zip(clock.video, clock.video[1:], clock.raw, clock.raw[1:]):
        while k < len(fits) and fits[k][1] <= raw:
            k += 1
        if k < len(fits) and fits[k][0] <= raw and raw1 - raw < 1.01 * (v1 - v):
            if raw - (plan[-1][1] + v - plan[-1][0]) > LAG:
                plan.append((v, raw))
    return plan


class Sound:
    """Reads sound.mka from front to back."""

    def __init__(self, path: Path):
        self._file = av.open(str(path))
        self._frames, self._at, self._have = self._file.decode(audio=0), 0, np.zeros((0, 2), np.float32)

    def take(self, start: int, n: int) -> np.ndarray:
        """n samples from sample `start`, silence where nothing was recorded; `start` never goes back."""
        parts, end = [self._have], self._at + len(self._have)
        while end < start + n and (f := next(self._frames, None)) is not None:
            x = f.to_ndarray().reshape(-1, 2).astype(np.float32) / 32768
            if end + len(x) <= start:
                parts, self._at = [], end + len(x)
            else:
                parts.append(x)
            end += len(x)
        have = np.concatenate(parts) if parts else np.zeros((0, 2), np.float32)
        have = have[max(0, start - self._at) :]
        self._have, self._at = have, start
        return np.pad(have[:n], ((0, max(0, n - len(have))), (0, 0)))


def _silence(sound: Sound, stop: float, go: float) -> tuple[int, int] | None:
    """The samples between which a game held from `stop` to `go` gave no sound. It is heard a little later than it plays."""
    first, last = round(stop * RATE), round((go + 0.25) * RATE)
    quiet = np.r_[False, (sound.take(first, last - first) == 0).all(1), False]
    runs = np.flatnonzero(quiet[1:] != quiet[:-1]).reshape(-1, 2)
    if not len(runs) or (runs[:, 1] - runs[:, 0]).max() < 0.01 * RATE:
        return None
    a, b = runs[int((runs[:, 1] - runs[:, 0]).argmax())] + first
    limit = lambda x, t: int(min(max(x, round(t * RATE)), round((t + 0.15) * RATE)))  # noqa: E731
    # Where the game was silent anyway, take the usual delays.
    return limit(a if a > first else a + 0.055 * RATE, stop), limit(b if b < last else (go + 0.033) * RATE, go)


def held_clock(events: list[dict], sound: Sound | None, first: int, last: int) -> tuple[Clock, list[tuple[float, float]]]:
    """For a run in which the game was held still whenever the model thought: leave out those times, to the sample, and
    picture and music go on as if nothing had been. Returns the clock and where each stretch of sound starts."""
    spans, act = [], None
    for e in events:
        if e["type"] == "act" and first <= e["n"] <= last:
            act = e["t"]
        elif e["type"] == "freeze" and act is not None:
            spans.append((act, e["t"]))
            act = None
    if not spans:
        raise SystemExit("No finished actions in that range.")
    a = round(spans[0][0] * RATE)
    clock, plan = Clock([0.0], [a / RATE]), [(0.0, a / RATE)]
    for (_, stop), (go, _) in zip(spans, spans[1:]):
        cut = (_silence(sound, stop, go) if sound else None) or (round(stop * RATE), round(go * RATE))
        if go - stop > 0.08:  # otherwise the next action came at once
            clock.add(cut[0] / RATE, cut[0] / RATE - clock.raw[-1])
            clock.add(cut[1] / RATE, 0.0)
            plan.append((clock.video[-1], cut[1] / RATE))
    clock.add(spans[-1][1], spans[-1][1] - clock.raw[-1])
    return clock, plan


def mix(sound: Sound, plan: list[tuple[float, float]], seconds: float, fade_s: float = FADE):
    """The sound of the video in pieces of at most a second."""
    fade = round(fade_s * RATE)
    up = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32))[:, None]
    tail = np.zeros((fade, 2), np.float32)  # of the stretch before, already fading
    for i, (v, raw) in enumerate(plan):
        end = round((plan[i + 1][0] if i + 1 < len(plan) else seconds) * RATE)
        at, src = round(v * RATE), round(raw * RATE)
        first = at
        while at < end:
            n = min(RATE, end - at)
            x = sound.take(src + at - first, n).copy()
            done = at - first
            if done < fade:
                m = min(n, fade - done)
                x[:m] = x[:m] * up[done : done + m] + tail[done : done + m]
            at += n
            yield x
        done = end - first
        old = np.pad(tail[min(done, fade) :], ((0, min(done, fade)), (0, 0)))
        tail = sound.take(src + done, fade) * up[::-1] + old


# --- pictures ---------------------------------------------------------------------
HANG = set("，。、；：！？）】”’》,.;:!?)")  # never at the start of a row, rather a little over the edge


@lru_cache(4096)
def _wrap(text: str, size: int, width: int) -> list[str]:
    f, out = font(size), []
    for para in text.split("\n"):
        line = ""
        # Chinese breaks anywhere, Latin words and numbers stay whole.
        for piece in re.findall(r"[A-Za-z0-9_'(\-=]+(?:[.,][A-Za-z0-9_'(\-=]+)*|\s+|.", para):
            if line and piece not in HANG and f.getlength(line + piece) > width:
                out.append(line)
                line = piece.lstrip()
            else:
                line += piece
        out.append(line)
    return out


def _panel(size: tuple[int, int], title: str, right: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", size, PANEL)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, size[0] - 1, size[1] - 1), outline=LINE)
    d.text((16, 9), title, font=font(19), fill=GOLD)
    if right:
        d.text((size[0] - 16, 11), right, font=font(16), fill=DIM, anchor="ra")
    return img, d


def game_picture(frame: np.ndarray, size: tuple[int, int]) -> Image.Image:
    h, w = frame.shape[:2]
    W, H = size
    if h > H / 2:  # no pixel graphics
        return Image.fromarray(frame).resize((W, H), Image.Resampling.LANCZOS)
    # Whole-number enlargement first keeps the pixels crisp, then a slight squeeze to 4:3.
    k = -(-H // h)
    img = Image.fromarray(frame).resize((w * k, h * k), Image.Resampling.NEAREST)
    return img.resize((W, H), Image.Resampling.BOX) if img.size != (W, H) else img


class MapView:
    """The part of the map around the hero; scrolls between two recorded map pictures."""

    TILE = (16, 8)  # native pixels per half tile of the isometric grid
    ZOOM = (0.8, 0.96)

    def __init__(self, folder: Path, size: tuple[int, int]):
        self.folder, self.size, self._file, self._img = folder, size, None, None

    def draw(self, m: dict | None, pos: tuple[int, tuple[int, int]] | None) -> Image.Image:
        size = self.size
        img, d = _panel(size, "小地图", (m or {}).get("label", ""))
        if not m:
            return img
        if "walked" not in m:  # a plain picture
            big = Image.open(self.folder / m["file"]).convert("RGB")
            big.thumbnail((size[0] - 2, size[1] - 40), Image.Resampling.LANCZOS)
            img.paste(big, ((size[0] - big.width) // 2, 39 + (size[1] - 40 - big.height) // 2))
            return img
        if self._file != m["file"]:
            self._file = m["file"]
            big = Image.open(self.folder / m["file"]).convert("RGB")
            big = big.resize((round(big.width * self.ZOOM[0]), round(big.height * self.ZOOM[1])), Image.Resampling.BILINEAR).point(lambda v: int(v * 0.8))
            bd, f = ImageDraw.Draw(big), font(15)
            at = lambda c: (c[0] * self.ZOOM[0], c[1] * self.ZOOM[1])  # noqa: E731
            for c, r, colour in [(c, 1.8, (96, 214, 110)) for c in m["walked"]] + [(c, 1.8, (232, 84, 76)) for c in m["blocked"]]:
                x, y = at(c)
                bd.ellipse((x - r, y - r, x + r, y + r), fill=colour)
            taken: list[tuple[float, float, float, float]] = []
            for (c, name), colour in [((c, "→" + m["names"].get(str(i), "")), (130, 214, 255)) for c, i in m["exits"]] + [((c, n), (255, 196, 240)) for c, n in m["marks"]]:
                x, y = at(c)
                bd.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colour)
                box = bd.textbbox((x + 6, y - 9), name, font=f)
                if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken):  # no overlapping names
                    taken.append(box)
                    bd.text((x + 6, y - 9), name, font=f, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
            self._img = big
        dx = dy = 0
        if pos and pos[0] == m["area"]:
            u, r = pos[1][0] - m["pos"][0], pos[1][1] - m["pos"][1]
            dx, dy = self.TILE[0] * (u + r) * self.ZOOM[0], self.TILE[1] * (r - u) * self.ZOOM[1]
        w, h = size[0] - 2, size[1] - 40
        cx, cy = self._img.width / 2 + dx, self._img.height / 2 + dy
        img.paste(self._img.crop((round(cx - w / 2), round(cy - h / 2), round(cx - w / 2) + w, round(cy - h / 2) + h)), (1, 39))
        x, y = 1 + w / 2, 39 + h / 2
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 220, 0), outline=(0, 0, 0), width=2)
        return img


class Chat:
    """The conversation between the program and the model, newest at the bottom, the step being played in large."""

    def __init__(self, size: tuple[int, int]):
        self.size, self.words, self.tools = size, {}, OURS
        self.entries: list[tuple[str, tuple, tuple, int]] = []  # text, colour, bar colour, most rows
        self.plan: tuple[str, str] | None = None  # the step being played: what for, how
        self.after = 0  # entries since then

    def add(self, who: str, text: str, colour, bar, limit: int = 5) -> None:
        self.entries = [*self.entries[-40:], (f"{who}　{text}", colour, bar, limit)]
        self.after += 1

    def feed(self, e: dict) -> bool:
        kind = e["type"]
        if kind == "call":
            args = {k: v for k, v in e["args"].items() if k != "why"}
            if isinstance(args.get("keys"), list):
                args["keys"] = [KEYS.get(str(k), k) for k in args["keys"]]
            say = lambda v: (  # noqa: E731
                str(v.get("name") or say(next(iter(v.values()), ""))) if isinstance(v, dict) else f"{v:g}" if isinstance(v, float) else self.words.get(str(v), str(v))
            )
            shown = "，".join(" ".join(map(say, v)) if isinstance(v, list) else say(v) for v in args.values())
            if self.plan:  # the step before becomes an ordinary entry
                at = len(self.entries) - self.after
                self.entries.insert(max(0, at), (f"Claude　{self.plan[0]}\n{self.plan[1]}", TEXT, MODEL, 5))
            self.plan, self.after = (e["args"].get("why", ""), f"→ {self.tools.get(e['tool'], e['tool'])}　{shown}"), 0
        elif kind == "run":
            self.words, self.tools = {**({} if "tools" in e else OLD_WORDS), **e.get("words", {})}, {**OURS, **e.get("tools", OLD_TOOLS)}
            return False
        elif kind == "say":
            if not re.search(r"[\u4e00-\u9fff]", e["text"]):
                return False  # a word of English to itself, three times in ten thousand
            self.add("Claude", e["text"], TEXT, MODEL)
        elif kind == "result":
            self.add("程序", e.get("result") or e.get("error", ""), DIM, PROGRAM, 4)
        elif kind == "user":
            self.add("程序", e["text"], DIM, PROGRAM, 5)
        else:
            return False
        return True

    def draw(self, right: str = "") -> Image.Image:
        img, d = _panel(self.size, "对话", right)
        y, w, top = self.size[1] - 10, self.size[0], 42
        cut = lambda rows, n: rows if len(rows) <= n else [*rows[: n - 1], rows[n - 1][:-1] + "…"]  # noqa: E731
        older = len(self.entries) - self.after
        for i in range(len(self.entries), -1, -1):
            if i == older and self.plan:
                why, how = cut(_wrap(self.plan[0], 27, w - 60), 3), cut(_wrap(self.plan[1], 20, w - 60), 2)
                h = 36 * len(why) + 27 * len(how) + 16
                y -= h + 8
                if y < top:
                    break
                d.rectangle((10, y, w - 11, y + h), fill=NOW)
                d.rectangle((10, y, 15, y + h), fill=MODEL)
                for k, row in enumerate(why):
                    d.text((30, y + 6 + 36 * k), row, font=font(27), fill=(255, 255, 255))
                for k, row in enumerate(how):
                    d.text((30, y + 9 + 36 * len(why) + 27 * k), row, font=font(20), fill=GOLD)
            if not i:
                break
            text, colour, bar, limit = self.entries[i - 1]
            rows = cut(_wrap(text, 19, w - 52), limit)
            y -= 26 * len(rows) + 9
            for k, row in enumerate(rows):
                if y + 26 * k >= top:
                    d.text((28, y + 26 * k), row, font=font(19), fill=colour)
                    d.rectangle((14, y + 26 * k + 1, 17, y + 26 * k + 26), fill=bar)
            if y < top:
                break
        return img


class Notes:
    """The sections of the journal, each showing the part that matters now.

    The quest from its top, the place where the hero is, the latest of the story, and of the lessons those that
    share the most words with the step being played. Whatever has just been written is shown and marked first.
    """

    SIZE, PITCH, TOP = 17, 24, 40

    def __init__(self, boxes: dict[str, tuple[int, int, int, int]]):
        self.boxes = boxes
        self.sections: dict[str, str] = {}
        self.new: dict[str, tuple[set[str], float]] = {}  # lines just written, marked until
        self.found: tuple[int, float] | None = None  # page of the lessons, kept until

    def feed(self, sections: dict[str, str], changed: str | None, v: float) -> None:
        if changed:
            old = set(self.sections.get(changed, "").split("\n"))
            if lines := {x for x in sections[changed].split("\n") if x.strip() and x not in old}:
                self.new[changed] = lines, v + FRESH
            if changed == "lessons":
                self.found = None
        self.sections = sections

    def _pages(self, text: str, width: int, room: int) -> list[list[tuple[str, str]]]:
        """Rows with the line they come from; a line starts a new page rather than being split, if it fits on one."""
        pages: list[list[tuple[str, str]]] = [[]]
        for line in text.split("\n"):
            rows = [(r, line) for r in _wrap(line, self.SIZE, width)]
            if len(pages[-1]) + len(rows) > room and (len(rows) <= room or len(pages[-1]) > room // 2):
                pages.append([])
            for r in rows:
                if len(pages[-1]) >= room:
                    pages.append([])
                pages[-1].append(r)
        return [p for p in pages if p] or [[]]

    def _end(self, text: str, width: int, room: int) -> list[tuple[str, str]]:
        """As many of the last lines as fit."""
        out: list[tuple[str, str]] = []
        for line in reversed(text.rstrip().split("\n")):
            rows = [(r, line) for r in _wrap(line, self.SIZE, width)]
            if len(out) + len(rows) > room:
                break
            out = rows + out
        return out

    def _related(self, pages: list[list[tuple[str, str]]], topic: str) -> int | None:
        pairs = lambda t: {t[i : i + 2] for i in range(len(t) - 1) if re.fullmatch(r"[\u4e00-\u9fff]{2}", t[i : i + 2])}  # noqa: E731
        said, on = pairs(topic), [pairs("".join(r for r, _ in p)) for p in pages]
        worth = lambda w: 1 - np.log(max(1, sum(w in x for x in on))) / np.log(max(2, len(pages)))  # 1 = on one page only  # noqa: E731
        points = [sum(worth(w) for w in said & x) for x in on]
        best = int(np.argmax(points))
        return best if points[best] >= 1.5 else None

    def view(self, k: str, v: float, place: tuple[int, str] | None, topic: str) -> tuple[list[tuple[str, bool]], str, bool]:
        """Rows (text, just written), the page as "2/5", and whether anything on it is new."""
        width, room = self.boxes[k][2] - 34, (self.boxes[k][3] - self.TOP - 6) // self.PITCH
        text, page = self.sections.get(k, ""), 0
        lines, until = self.new.get(k, (set(), -1.0))
        fresh = lines if v < until else set()
        if k == "places" and place and not fresh:  # its entry and nothing else
            entries = re.split(r"\n(?=【)", text)
            text = next((e for e in entries if f"#{place[0]})" in e.split("\n")[0] or f"#{place[0]}）" in e.split("\n")[0]), None) or next(
                (e for e in entries if place[1] and place[1] in e.split("\n")[0]), text
            )
        pages = self._pages(text, width, room)
        if fresh:
            page = next((i for i, p in enumerate(pages) if any(line in fresh for _, line in p)), 0)
        elif k == "quest":  # what is going on and what comes next; the rest is a long list
            page = int(v / LEAF) % min(2, len(pages))
        elif k == "story":
            pages[-1] = self._end(text, width, room) or pages[-1]
            page = len(pages) - 1
        elif k == "lessons":
            if self.found and v < self.found[1] and self.found[0] < len(pages):
                page = self.found[0]
            elif (hit := self._related(pages, topic)) is not None:
                page, self.found = hit, (hit, v + LEAF / 2)
            else:
                page = int(v / LEAF) % len(pages)
        elif k == "places":
            page = int(v / LEAF) % len(pages)
        rows = [(r, line in fresh) for r, line in pages[page]]
        return rows, f"{page + 1}/{len(pages)}" if len(pages) > 1 else "", bool(fresh)

    def draw(self, k: str, rows: list[tuple[str, bool]], page: str, fresh: bool) -> Image.Image:
        img, d = _panel(self.boxes[k][2:], "记忆 · " + SECTIONS.get(k, k), "" if fresh else page)
        if fresh:
            d.text((self.boxes[k][2] - 16, 11), "刚更新", font=font(16), fill=GOLD, anchor="ra")
        for i, (r, new) in enumerate(rows):
            d.text((16, self.TOP + self.PITCH * i), r, font=font(self.SIZE), fill=GOLD if new else TEXT)
        return img


# --- words -------------------------------------------------------------------------
def reword(events: list[dict], changes: dict[str, str]) -> None:
    """Put sentences of the model right in the video, old to new; the recording itself stays as it is.

    A word of English slips into one sentence in a hundred.
    """

    def new(text: str) -> str:
        for old, right in changes.items():
            text = text.replace(old, right)
        return text

    for e in events:
        if e["type"] in ("say", "user"):
            e["text"] = new(e["text"])
        elif e["type"] == "call" and isinstance(e["args"].get("why"), str):
            e["args"]["why"] = new(e["args"]["why"])
        elif e["type"] == "journal":
            e["sections"] = {k: new(v) for k, v in e["sections"].items()}


# --- rendering ---------------------------------------------------------------------
class Run:
    def __init__(self, folder: Path):
        self.folder = folder
        self.events = [json.loads(x) for x in (folder / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        changes = folder / "wording.json"
        reword(self.events, json.loads(changes.read_text(encoding="utf-8")) if changes.exists() else {})
        if not (folder / "game.mkv").exists() or "t" not in self.events[0]:
            raise SystemExit(f"{folder} has no recorded footage (it was made before recording existed, or with --no-record).")
        self.stamps = []
        with av.open(str(folder / "game.mkv")) as v:
            c = v.streams.video[0].codec_context
            self.size = c.width, c.height
            for p in v.demux(video=0):
                if p.pts is not None:
                    self.stamps.append(float(p.pts * p.time_base))
        self.stamps.sort()
        journal = next((e["sections"] for e in self.events if e["type"] == "journal"), {})
        self.sections = tuple(journal) or tuple(USUAL)
        # Actions that did not touch the game showed the player something else, or nothing.
        acted = {e["n"] for e in self.events if e["type"] == "act"}
        self.shown = {
            e["n"]: p for e in self.events if e["type"] == "call" and e["n"] not in acted for p in (folder / "frames").glob(f"{e['n']:05d}.*")
        }


def _boxed(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """The whole picture in its own shape on a dark ground, unless it fits anyway."""
    k = min(size[0] / img.width, size[1] / img.height)
    small = img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.BICUBIC)
    out = Image.new("RGB", size, BG)
    out.paste(small, ((size[0] - small.width) // 2, (size[1] - small.height) // 2))
    return out


def render(folders: list[Path], out: Path, first: int = 1, last: int = 10**9) -> float:
    """Write one video from one or more runs. Returns its length in seconds."""
    total, played = 0, 0.0
    with av.open(str(out), "w", options={"movflags": "+faststart"}) as mp4:
        stream = mp4.add_stream("libx264", rate=FPS, options={"crf": "18", "preset": "veryfast"})
        c = stream.codec_context
        c.width, c.height, c.pix_fmt, c.time_base = *SIZE, "yuv420p", Fraction(1, FPS)
        # Say that the colours are BT.709, as players and YouTube expect of HD; the default is BT.601 without a word.
        c.colorspace = c.color_primaries = c.color_trc = 1
        c.color_range = 1
        track = mp4.add_stream("aac", rate=RATE, layout="stereo", bit_rate=192_000) if any((f / "sound.mka").exists() for f in folders) else None
        heard = 0

        def hear(x: np.ndarray) -> None:
            nonlocal heard
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(np.clip(x, -1, 1).T), format="fltp", layout="stereo")
            frame.sample_rate, frame.pts, frame.time_base = RATE, heard, Fraction(1, RATE)
            mp4.mux(track.encode(frame))
            heard += len(x)

        for folder in folders:
            run = Run(folder)
            heard_file = folder / "sound.mka" if (folder / "sound.mka").exists() else None
            held = any(e["type"] == "freeze" and e.get("held") for e in run.events)
            if held:
                clock, plan = held_clock(run.events, Sound(heard_file) if heard_file else None, first, last)
                still = []
            else:
                clock, still = build_clock(run.events, run.stamps, first, last)
                plan = sound_plan(run.events, clock)
            seconds = int(clock.video[-1] * FPS) / FPS
            pieces, end = iter(()), round((total / FPS + seconds) * RATE)
            if heard_file:
                pieces = mix(Sound(heard_file), plan, seconds, 0.0 if held else FADE)
            for picture in _pictures(run, clock, still, played):
                frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
                frame = frame.reformat(format="yuv420p", dst_colorspace=Colorspace.ITU709, dst_color_range=ColorRange.MPEG)
                frame.pts, frame.time_base = total, Fraction(1, FPS)
                mp4.mux(stream.encode(frame))
                total += 1
                while track and heard < min(end, total * RATE // FPS):
                    x = next(pieces, None)
                    hear(np.zeros((min(RATE, end - heard), 2), np.float32) if x is None else x[: end - heard])
            played += run.events[-1]["t"]
        mp4.mux(stream.encode(None))
        if track:
            mp4.mux(track.encode(None))
    return total / FPS


def _pictures(run: Run, clock: Clock, still: list[tuple[float, float]], played: float):
    canvas = Image.new("RGB", SIZE, BG)
    size = run.size
    place_of = layout(*size, any(e["type"] == "map" for e in run.events), run.sections)
    chat, notes = Chat(place_of.chat[2:]), Notes(place_of.notes)
    view = MapView(run.folder, place_of.map[2:]) if place_of.map else None
    GAME = place_of.game
    state = {"map": None, "pos": None, "model": "Claude", "call": None, "topic": "", "said": ""}
    i, said = 0, 0
    drawn: dict[str, object] = {}

    def put(name: str, key, box, make) -> None:
        if name not in drawn or drawn[name] != key:
            drawn[name] = key
            canvas.paste(make(), box[:2])

    with av.open(str(run.folder / "game.mkv")) as footage:
        frames = ((float(f.pts * f.time_base), f) for f in footage.decode(video=0))
        coming, frame, frame_t = next(frames, None), None, -1.0
        for k in range(int(clock.video[-1] * FPS)):
            v = k / FPS
            raw = clock.at(v)
            while i < len(run.events) and run.events[i]["t"] <= raw:
                e, i = run.events[i], i + 1
                said += chat.feed(e)
                if e["type"] == "map":
                    state["map"] = e
                elif e["type"] == "pos" and e["area"] is not None:
                    state["pos"] = (e["area"], e["pos"])
                elif e["type"] == "journal":
                    notes.feed(e["sections"], e["changed"], v)
                elif e["type"] == "run":
                    state["model"] = e["model"]
                elif e["type"] == "call":
                    state["call"], state["topic"] = e, e["args"].get("why", "") + state["said"]
                    state["said"] = ""
                elif e["type"] == "say":
                    state["said"] = e["text"]
            # While the menu is open to hold the game, keep the picture from just before.
            until = next((a for a, b in still if a < raw < b), raw)
            while coming and coming[0] <= max(until, 0.0):
                frame, frame_t = coming[1], coming[0]
                coming = next(frames, None)
            if frame is None and coming:
                frame, frame_t = coming[1], coming[0]
            call = state["call"]
            big_map = run.shown.get(call["n"]) if call else None  # a map or an enlargement that the player is looking at
            if big_map:
                put("game", big_map, GAME, lambda: _boxed(Image.open(big_map).convert("RGB"), GAME[2:]))
            elif frame is not None:
                put("game", frame_t, GAME, lambda: game_picture(frame.to_ndarray(format="rgb24"), GAME[2:]))
            m, pos = state["map"], state["pos"]
            if view:
                put("map", (m and m["file"], pos and (pos[0], tuple(pos[1]))), place_of.map, lambda: view.draw(m, pos))
            sec = int(played + raw)
            clock_text = f"实际已玩 {sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}"
            head = " · ".join([f"第 {call['n']} 步"] * bool(call) + [state["model"], clock_text])
            put("chat", (said, head), place_of.chat, lambda: chat.draw(head))
            place = (pos[0], (m or {}).get("names", {}).get(str(pos[0])) or (m["label"] if m and m["area"] == pos[0] else "")) if pos else None
            if k % (FPS // 5) == 0:
                for name, box in place_of.notes.items():
                    what = notes.view(name, v, place, state["topic"])
                    put(name, what, box, lambda: notes.draw(name, *what))
            yield np.asarray(canvas)
