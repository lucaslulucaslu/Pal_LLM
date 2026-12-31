"""What the player knows of the people it meets, and what has happened between them: for each a view that is written anew as
things change, and numbered entries that can be corrected, joined or dropped.

The file only grows: every change is a line of its own with its place in the recording. The player sees where that leads to, and
a video can also show what it thought before."""

from __future__ import annotations

import json
from pathlib import Path

LATEST = 2  # entries of each person a new conversation starts with


class People:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.views: dict[str, dict] = {}  # name → the latest view
        self.entries: dict[int, dict] = {}
        self.levels: list[dict] = []  # who, day, affection
        self.now: dict[str, str] = {}  # earlier name → later one
        if path and path.exists():
            for x in path.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    self._take(json.loads(x))

    def write(self, do: str, **line) -> dict:
        """`do`: "note", "view", "level", "change" or "drop"."""
        line = {"do": do, **{k: v for k, v in line.items() if v not in (None, "")}}
        if do == "note":
            line["id"] = max(self.entries, default=0) + 1
        self._take(line)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return line

    def _take(self, x: dict) -> None:
        if (before := x.get("before")) and before != x["who"]:
            self.now[before] = x["who"]
            self.now.pop(x["who"], None)
        if x["do"] == "note":
            self.entries[x["id"]] = dict(x)
        elif x["do"] == "change":
            self.entries[x["id"]].update({k: v for k, v in x.items() if k in ("day", "what", "feeling", "promise", "settled")})
        elif x["do"] == "drop":  # stays known, so that no number is given twice
            self.entries[x["id"]]["gone"] = True
        elif x["do"] == "view":
            self.views[x["who"]] = x
        if "affection" in x:
            self.levels.append({k: x[k] for k in ("who", "day", "affection")})

    # --- reading ------------------------------------------------------------------
    def name(self, who: str) -> str:
        """The name somebody has now: people are met before their names are known."""
        who = who.strip()
        while who in self.now:
            who = self.now[who]
        return who

    def names(self) -> list[str]:
        return list(dict.fromkeys(self.name(x["who"]) for x in (*self.entries.values(), *self.views.values(), *self.levels) if not x.get("gone")))

    def of(self, who: str) -> list[dict]:
        return [x for x in self.entries.values() if self.name(x["who"]) == self.name(who) and not x.get("gone")]

    def promises(self, who: str) -> list[str]:
        """Those neither kept nor broken yet."""
        settled = {x.get("settled") for x in self.of(who)}
        return [x["promise"] for x in self.of(who) if x.get("promise") and x["promise"] not in settled]

    def affection(self, who: str) -> list[tuple[int, float]]:
        """(day, per cent), as often as it was looked up."""
        return [(x["day"], x["affection"]) for x in self.levels if self.name(x["who"]) == self.name(who)]

    def tell(self, who: str, last: int | None = None) -> str:
        levels, all_of = self.affection(who), self.of(who)
        shown = all_of[-last:] if last else all_of
        out = [f"## {self.name(who)}" + (f"（好感 {levels[-1][1]:g}%，第{levels[-1][0]}天看的）" if levels else "")]
        if view := next((v for k, v in reversed(self.views.items()) if self.name(k) == self.name(who)), None):
            out.append(f"现在怎么看（第{view['day']}天写的）：{view['view']}")
        if len(all_of) > len(shown):
            out.append(f"- （更早的还有 {len(all_of) - len(shown)} 笔）")
        out += [f"- [{x['id']}] 第{x['day']}天：{x['what']}" + (f" 心里话：{x['feeling']}" if x.get("feeling") else "") for x in shown]
        return "\n".join([*out, *(f"- 答应过、还没了结：{p}" for p in self.promises(who))])

    def summary(self) -> str:
        return "\n".join(self.tell(who, LATEST) for who in self.names())
