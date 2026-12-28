"""What the engineer is told: tools that do not do what they say, and tools the player would like to have. Mostly by the
player; the engineer adds what it comes across itself, and the season a list of what failed when nobody complained."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .language import Both, say

KINDS = {
    "broken": Both("工具做的和说的不一样，或者看错了画面", "a tool does not do what it says, or misreads the picture"),
    "wish": Both("想要一个新工具，或者想让现有的工具多做一点", "you would like a new tool, or more from one you have"),
}


class Problems:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.items: list[dict] = []
        if path and path.exists():
            self.items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def add(self, kind: str, text: str, **where) -> int:
        item = {"id": len(self.items) + 1, "kind": kind, "text": text.strip(), "time": time.strftime("%Y-%m-%d %H:%M"), **where, "state": "open"}
        self.items.append(item)
        self.save()
        return item["id"]

    def open(self) -> list[dict]:
        return [x for x in self.items if x["state"] == "open"]

    def close(self, id: int, state: str, answer: str, cause: str = "") -> None:
        """`state`: "done" or "declined"; `answer` is one sentence for the player, `cause` is for later engineers."""
        for x in self.items:
            if x["id"] == id:
                x["state"], x["answer"], x["cause"] = state, answer, cause
                x["told"] = state != "done" and x.get("by") is not None  # nobody asked, nothing changed: no news
        self.save()

    def tried(self, ids: list[int], most: int) -> None:
        """An attempt that came to nothing. The messages stay open, but not for ever."""
        for x in self.items:
            if x["id"] in ids:
                x["tries"] = x.get("tries", 0) + 1
        self.save()
        for x in self.open():
            if x["id"] in ids and x["tries"] >= most:
                self.close(x["id"], "declined", say(f"试了 {most} 次都没能处理好，请继续绕过去。", f"{most} attempts did not solve it. Please go on working around it."), "时间内没有做完或没有过关。")

    def closed(self) -> list[dict]:
        return [x for x in self.items if x["state"] != "open"]

    def news(self) -> str:
        """What the engineer has done since the player last heard of it."""
        new = [x for x in self.items if x.get("told") is False]
        for x in new:
            x["told"] = True
        if new:
            self.save()
        return "\n".join(
            say(
                f"- 第 {x['id']} 条“{x['text'][:60]}”：{'已处理' if x['state'] == 'done' else '没有改'}。{x['answer']}",
                f"- No. {x['id']}, \"{x['text'][:120]}\": {'done' if x['state'] == 'done' else 'not changed'}. {x['answer']}",
            )
            for x in new
        )

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in self.items), encoding="utf-8")
