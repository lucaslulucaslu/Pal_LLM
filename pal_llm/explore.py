"""Explored-area map built from screen motion only (what a player would sketch on paper).

Positions are tile coordinates within the current area, relative to where the
hero entered it: `up` counts steps along the UP ↗ axis, `right` along RIGHT ↘.

Besides the sketch, the map is turned into plain-text route hints (models reason
about text far better than about a small picture): which directions from the
current tile are blocked / walked / never tried, the route to the nearest tile
with untried directions, and the route back to the area entrance.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw

from .motion import Shift, estimate_shift
from .vision import _font, change_percent

DIRS = {"up": (1, 0), "right": (0, 1), "down": (-1, 0), "left": (0, -1)}
ARROW = {"up": "UP ↗", "right": "RIGHT ↘", "down": "DOWN ↙", "left": "LEFT ↖"}
SCENE_CUT_CHANGE = 45.0  # % pixels changed with no reliable alignment → new scene

Pos = tuple[int, int]


def _step(p: Pos, k: str) -> Pos:
    du, dr = DIRS[k]
    return (p[0] + du, p[1] + dr)


@dataclass
class Area:
    id: int
    pos: Pos = (0, 0)
    visited: set[Pos] = field(default_factory=lambda: {(0, 0)})
    blocked: set[tuple[Pos, str]] = field(default_factory=set)
    entry_step: int = 0

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "pos": list(self.pos),
            "visited": [list(p) for p in sorted(self.visited)],
            "blocked": [[list(p), k] for p, k in sorted(self.blocked)],
            "entry_step": self.entry_step,
        }

    @classmethod
    def from_json(cls, d: dict) -> "Area":
        return cls(
            id=d["id"],
            pos=tuple(d["pos"]),
            visited={tuple(p) for p in d["visited"]},
            blocked={(tuple(p), k) for p, k in d["blocked"]},
            entry_step=d.get("entry_step", 0),
        )

    # --- route reasoning -------------------------------------------------
    def dir_status(self, p: Pos) -> dict[str, str]:
        out = {}
        for k in DIRS:
            if (p, k) in self.blocked:
                out[k] = "blocked"
            elif _step(p, k) in self.visited:
                out[k] = "walked"
            else:
                out[k] = "untried"
        return out

    def _neighbors(self, p: Pos):
        for k in DIRS:
            q = _step(p, k)
            if q in self.visited and (p, k) not in self.blocked:
                yield k, q

    def route(self, goal) -> list[str] | None:
        """BFS over walked tiles from pos to the nearest tile satisfying goal(tile)."""
        start = self.pos
        if goal(start):
            return []
        prev: dict[Pos, tuple[Pos, str]] = {}
        q, seen = deque([start]), {start}
        while q:
            p = q.popleft()
            for k, n in self._neighbors(p):
                if n in seen:
                    continue
                seen.add(n)
                prev[n] = (p, k)
                if goal(n):
                    path, cur = [], n
                    while cur != start:
                        cur, kk = prev[cur]
                        path.append(kk)
                    return path[::-1]
                q.append(n)
        return None


def _compress(path: list[str]) -> str:
    if not path:
        return "(you are already there)"
    runs: list[list] = []
    for k in path:
        if runs and runs[-1][0] == k:
            runs[-1][1] += 1
        else:
            runs.append([k, 1])
    return ", then ".join(f"{ARROW[k]} {n} tile{'s' if n > 1 else ''}" for k, n in runs)


class Explorer:
    def __init__(self, state_path: Path | None = None):
        self.state_path = state_path
        self.areas: list[Area] = [Area(1)]
        self.last_map_frame: Image.Image | None = None
        self.pending_cut = False
        self.last_report = "start of tracking"
        # Keys pressed after the last saved frame (so a new run can account for them).
        self.pending_arrows: list[str] = []
        self.pending_screen: str | None = None
        if state_path and state_path.exists():
            data = json.loads(state_path.read_text(encoding="utf-8"))
            self.areas = [Area.from_json(a) for a in data["areas"]] or [Area(1)]
            self.pending_arrows = data.get("pending_arrows", [])
            self.pending_screen = data.get("pending_screen")
            frame_path = state_path.with_suffix(".png")
            if frame_path.exists():
                self.last_map_frame = Image.open(frame_path).convert("RGB")

    def save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "areas": [a.to_json() for a in self.areas[-20:]],
                "pending_arrows": self.pending_arrows,
                "pending_screen": self.pending_screen,
            }
            self.state_path.write_text(json.dumps(data), encoding="utf-8")
            if self.last_map_frame is not None:
                self.last_map_frame.resize((640, 480)).save(self.state_path.with_suffix(".png"))

    def note_actions(self, arrows: list[str], screen: str) -> None:
        """Record the keys about to be pressed (persisted for the next run)."""
        self.pending_arrows, self.pending_screen = arrows, screen
        self.save()

    @property
    def area(self) -> Area:
        return self.areas[-1]

    def observe(self, frame: Image.Image, last_arrow_keys: list[str], last_screen: str | None) -> str:
        """Call with each new frame BEFORE asking the model. Returns a movement report."""
        if self.last_map_frame is None:
            self.last_map_frame = frame
            self.last_report = "tracking started"
            return self.last_report

        shift: Shift = estimate_shift(self.last_map_frame, frame)
        if shift.reliable:
            self.pending_cut = False
            a = self.area
            if shift.moved:
                t = shift.tiles()
                du, dr = round(t["up"]), round(t["right"])
                # Walk the displacement axis by axis in the order the keys were pressed,
                # so the trail follows real tile adjacency.
                order = [k for k in dict.fromkeys(last_arrow_keys) if k in DIRS] or ["up", "right"]
                remaining = {"up": du, "right": dr}
                for k in order + ["up", "right"]:
                    axis = "up" if k in ("up", "down") else "right"
                    n = remaining[axis]
                    if not n:
                        continue
                    kk = ("up" if n > 0 else "down") if axis == "up" else ("right" if n > 0 else "left")
                    for _ in range(abs(n)):
                        a.pos = _step(a.pos, kk)
                        a.visited.add(a.pos)
                    remaining[axis] = 0
                self.last_report = shift.describe()
            elif last_arrow_keys and last_screen == "map" and change_percent(self.last_map_frame, frame) > 1.5:
                # No scroll but the screen changed: near a map edge the camera stops and the
                # hero walks on screen instead. Don't claim "blocked".
                self.last_report = (
                    "the background did not scroll but something on screen changed — near a map edge "
                    "the camera stops and the hero moves on screen; check the hero's position yourself"
                )
            elif last_arrow_keys and last_screen == "map":
                # Pressed arrows on the map and nothing moved → blocked that way.
                for k in set(last_arrow_keys):
                    a.blocked.add((a.pos, k))
                self.last_report = "you did NOT move (blocked: " + ", ".join(sorted(set(last_arrow_keys))) + ")"
            else:
                self.last_report = shift.describe()
            self.last_map_frame = frame
        else:
            big = change_percent(self.last_map_frame, frame) > SCENE_CUT_CHANGE
            self.pending_cut = big
            self.last_report = (
                "the whole screen changed (new area, battle, menu or cutscene)" if big else "movement unclear"
            )
        self.save()
        return self.last_report

    def confirm_screen(self, screen_type: str, frame: Image.Image, step: int) -> None:
        """Call after the model classified the current frame."""
        if self.pending_cut and screen_type == "map":
            # A scene cut that lands on a map screen = we entered a new area.
            self.areas.append(Area(len(self.areas) + 1, entry_step=step))
            self.last_map_frame = frame
            self.pending_cut = False
            self.last_report = f"entered a new area (#{self.area.id})"
            self.save()

    def text(self) -> str:
        a = self.area
        st = a.dir_status(a.pos)
        lines = [
            f"Area #{a.id}: you are {a.pos[0]:+d} UP / {a.pos[1]:+d} RIGHT from where you entered; "
            f"{len(a.visited)} tiles walked here.",
            "From your tile: " + "; ".join(f"{ARROW[k]} {v}" for k, v in st.items()) + ".",
        ]
        untried_here = [k for k, v in st.items() if v == "untried"]
        if untried_here:
            lines.append("Never tried from here: " + ", ".join(ARROW[k] for k in untried_here) + ".")
        else:
            r = a.route(lambda p: any(v == "untried" for v in a.dir_status(p).values()))
            if r is not None:
                tgt = a.pos
                for k in r:
                    tgt = _step(tgt, k)
                dirs = [ARROW[k] for k, v in a.dir_status(tgt).items() if v == "untried"]
                lines.append(
                    f"Every direction from here is blocked or already walked. Nearest tile with untried "
                    f"directions ({', '.join(dirs)}): go {_compress(r)}."
                )
            else:
                lines.append("No walked tile has untried directions left in this area (it may be fully explored).")
        if a.pos != (0, 0):
            back = a.route(lambda p: p == (0, 0))
            if back is not None:
                lines.append(f"Route back to where you entered this area: {_compress(back)}.")
        return "\n".join(lines)

    def render(self, size: tuple[int, int] = (230, 300)) -> Image.Image:
        """Isometric sketch with the same orientation as the game screen."""
        a = self.area
        W, H = size
        img = Image.new("RGB", size, (24, 24, 24))
        d = ImageDraw.Draw(img)
        f = _font(13)
        pts = a.visited | {a.pos}

        def proj(u: float, r: float) -> tuple[float, float]:
            return (u + r), (r - u)  # UP=↗, RIGHT=↘ like the game

        xs = [proj(*p)[0] for p in pts]
        ys = [proj(*p)[1] for p in pts]
        top, bottom = 24, 22
        span_x = max(xs) - min(xs) + 2
        span_y = max(ys) - min(ys) + 2
        s = min((W - 20) / span_x, (H - top - bottom) / (span_y * 0.6), 16.0)
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

        def px(u: float, r: float) -> tuple[float, float]:
            x, y = proj(u, r)
            return W / 2 + (x - cx) * s, top + (H - top - bottom) / 2 + (y - cy) * s * 0.6

        d.text((6, 4), f"Explored area #{a.id}", font=f, fill=(210, 210, 210))
        rr = max(2.5, s * 0.3)
        # walkable links between adjacent walked tiles
        for p in a.visited:
            for k in ("up", "right"):
                q = _step(p, k)
                if q in a.visited and (p, k) not in a.blocked:
                    d.line([px(*p), px(*q)], fill=(90, 90, 90), width=1)
        for p in a.visited:
            x, y = px(*p)
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(170, 170, 170))
        for p, k in a.blocked:
            x0, y0 = px(*p)
            du, dr = DIRS[k]
            x1, y1 = px(p[0] + du * 0.42, p[1] + dr * 0.42)
            d.line([(x0, y0), (x1, y1)], fill=(255, 70, 70), width=2)
        x, y = px(0, 0)
        d.rectangle([x - rr - 1, y - rr - 1, x + rr + 1, y + rr + 1], outline=(120, 200, 255), width=2)
        x, y = px(*a.pos)
        R = rr + 2.5
        d.ellipse([x - R, y - R, x + R, y + R], fill=(255, 215, 0))
        d.text((6, H - 18), "you=yellow entry=blue blocked=red", font=_font(11), fill=(160, 160, 160))
        return img
