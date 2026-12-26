"""The referee of 小丑牌: keeps count of how a player's run goes, from the file the game saves it in after every step.

For the score sheet only. The players never get to see any of this, they have to look at the screen."""

from __future__ import annotations

import json
import re
import threading
import time
import zlib
from pathlib import Path

TOKEN = re.compile(rb'\s*(?:"((?:[^"\\]|\\.)*)"|([{}\[\]=,])|([^\s{}\[\]=,"]+))', re.S)


def unpacked(data: bytes) -> dict:
    """One of the game's files: a Lua table, squeezed."""
    text = zlib.decompress(data, -15)
    tokens = ((m[1], m[2] or m[3]) for m in TOKEN.finditer(text, text.index(b"return") + 6))

    def value(t):
        string, other = t
        if string is not None:
            return re.sub(rb"\\(.)", rb"\1", string, flags=re.S).decode("utf-8", "replace")
        if other == b"{":
            out = {}
            while (t := next(tokens))[1] != b"}":
                if t[1] == b",":
                    continue
                key = value(next(tokens))  # after "["
                next(tokens), next(tokens)  # "]" and "="
                out[key] = value(next(tokens))
            return out
        if other in (b"true", b"false"):
            return other == b"true"
        n = float(other)
        return int(n) if n.is_integer() else n

    return value(next(tokens))


def read(path: Path) -> dict:
    """What matters of a saved run."""
    all = unpacked(path.read_bytes())
    game, areas, blind = all["GAME"], all.get("cardAreas", {}), all.get("BLIND", {})
    now, scores = game["current_round"], game["round_scores"]

    def cards(area: str) -> list[str]:
        found = areas.get(area, {}).get("cards", {})
        out = []
        for _, c in sorted(found.items()):
            edition = next((k for k in ("negative", "polychrome", "holo", "foil") if (c.get("edition") or {}).get(k)), "")
            out.append(c.get("save_fields", {}).get("center", "?") + (f"+{edition}" if edition else ""))
        return out

    return {
        "seed": game["pseudorandom"]["seed"], "stake": game.get("stake", 1), "ante": game["round_resets"]["ante"], "round": game["round"], "won": bool(game.get("won")), "state": all["STATE"],
        "blind": blind.get("name", ""), "boss": bool(blind.get("boss")), "need": blind.get("chips", 0), "chips": game["chips"],
        "money": game["dollars"], "hands_left": now["hands_left"], "discards_left": now["discards_left"], "played": game["hands_played"], "skips": game.get("skips", 0),
        "best": scores["hand"]["amt"], "rerolls": scores["times_rerolled"]["amt"], "bought": scores["cards_purchased"]["amt"],
        "hands": {k: [v["level"], v["played"]] for k, v in game["hands"].items() if v["played"] or v["level"] > 1},
        "jokers": cards("jokers"), "consumables": cards("consumeables"), "vouchers": sorted(game.get("used_vouchers", {})), "deck": sum(len(areas.get(a, {}).get("cards", {})) for a in ("deck", "hand", "discard", "play")),
    }  # fmt: skip


class Referee:
    """Follows one run. Every change goes to `sheet`, one line of JSON each."""

    def __init__(self, save: Path, sheet: Path):
        self.save, self.sheet = save, sheet
        self.last: dict = {}  # the latest that is known
        self.outcome = ""  # "won" or "lost", once that is certain; "restarted": the player has begun another run, which is not allowed
        self.back = 0  # how often the run went back to an earlier state: also not allowed
        self._stop, self._seen = threading.Event(), None
        self._thread = threading.Thread(target=self._follow, daemon=True)
        self._began = time.time()

    def start(self) -> Referee:
        self.look()
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(5)
        self.look()

    def look(self) -> None:
        try:
            mark = self.save.stat().st_mtime_ns
        except FileNotFoundError:  # the game removes it when the run is lost, and only then
            if self.last and not self.outcome:
                self.outcome = "lost"
            return
        if mark == self._seen or self.outcome in ("lost", "restarted"):
            return
        try:
            now = read(self.save)
        except (zlib.error, OSError, StopIteration, ValueError, KeyError):  # the game is writing it at this moment
            return
        self._seen = mark
        if self.last:
            if now["seed"] != self.last["seed"]:
                self.outcome = "restarted"
                return
            self.back += (now["round"], now["played"]) < (self.last["round"], self.last["played"])
        if now["won"]:
            self.outcome = "won"
        if now != self.last:
            self.last = now
            with self.sheet.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time() - self._began, 1), **now}, ensure_ascii=False) + "\n")

    def _follow(self) -> None:
        while not self._stop.wait(0.3):
            self.look()
