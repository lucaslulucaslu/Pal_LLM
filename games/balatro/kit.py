"""小丑牌 (Balatro). The program recognises nothing in the picture: reading the cards and the numbers is up to the player, and
the same hands are lent to every model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pal_llm import kit
from pal_llm.kit import NUM, Report, Tool
from pal_llm.pictures import differing, widened

from . import table

MOST = 8  # clicks at a time: five cards, a button, and one or two to put a choice right
FEW = 460  # px that differ from one look to the next mean nothing; the last bit of an animation has 900 and more
CELL = 16  # px: places are told apart as finely as this
SIGN = np.s_[48 // CELL : 256 // CELL, 48 // CELL : 336 // CELL]  # the sign of the shop with its lights, or the turning chip of the blind: never still
SUM = np.s_[320 // CELL : 464 // CELL, 48 // CELL : 336 // CELL]  # the hand and its chips x mult: these move as long as points are being counted
# Foil and the like glitter for as long as they are there. What has moved in the same place for this long does not count, but for
# the sum: a card that counts several times moves in the same place for up to 2 s as well.
GLITTER = 3.0  # s
OFTEN = 0.4  # of the looks in that time
USEFUL = "press_keys", "click", "point", "drag", "wait", "zoom"  # of the tools every game has


class Kit(kit.Kit):
    wrap_up = 0  # a run may be left anywhere
    no_news = "没有看到新的画面"
    words = {"points": "位置"}
    sections = {
        "controls": "操作：点哪里会发生什么，还没弄清的有哪些",
        "rules": "规则：牌型、计分、盲注、商店、各种牌的效果，亲眼确认过的",
        "lessons": "经验：历次打到哪里、为什么输或赢，什么打法管用，下一局要怎么改",
        "run": "这一局：现在的打法、手上的小丑和消耗牌、接下来的打算（换局时清空）",
    }

    def opening(self) -> str:
        """Which run of how many this is; the contest leaves a note about it."""
        note = self.state_dir / "game.txt" if self.state_dir else Path()
        return note.read_text(encoding="utf-8").strip() if note.is_file() else ""

    _alive: np.ndarray | None = None  # where it glittered when the game last stood still

    def resume(self, tool: str = "") -> None:
        super().resume(tool)
        if (hwnd := getattr(self.win, "hwnd", None)) and table.fix_size(hwnd):
            self.win.sleep(0.5)

    def settle(self, timeout: float = 20.0, still: float = 0.6) -> np.ndarray:
        """Wait until the game waits for the player. Counting the points takes several seconds, with every card in its turn."""
        f, began = self.win.capture(), self.win.now()
        seen: list[tuple[float, np.ndarray]] = []  # when, and how much changed in each place
        alive = np.zeros((f.shape[0] // CELL, f.shape[1] // CELL), bool) if self._alive is None else self._alive
        since = now = began
        while now - began < timeout and now - since < still:
            self.win.sleep(0.05)
            g = self.win.capture()
            now = self.win.now()
            seen = [x for x in seen if now - x[0] <= GLITTER] + [(now, _where(f, g))]
            f = g
            if now - began >= GLITTER:
                alive = alive | widened(np.mean([m > 0 for _, m in seen], 0) >= OFTEN, 1)
            alive[SIGN], alive[SUM] = True, False
            since = max((t for t, m in seen if m[~alive].sum() >= FEW), default=max(began, now - GLITTER))
        moving = [m > 0 for t, m in seen if t > since]
        self._alive = widened(np.any(moving, 0), 1) if moving else None
        return f

    def tools(self) -> list[Tool]:
        spot = {"type": "object", "properties": {"x": NUM, "y": NUM}, "required": ["x", "y"]}
        several = Tool(
            "click_several", "连点", f"依次点几处，每处点一下左键，一次最多 {MOST} 处。中途不看画面，所以后面的位置不能因为前面的点击而移动太多。",
            {"points": {"type": "array", "items": spot, "minItems": 1, "maxItems": MOST}}, lambda a: self.several([(p["x"], p["y"]) for p in a["points"]]), move=True,
        )  # fmt: skip
        usual = {t.name: t for t in super().tools()}
        return [several, *(usual[name] for name in USEFUL)]

    def several(self, points: list[tuple[float, float]]) -> Report:
        before = self.win.capture()
        if out := [p for p in points if not self._inside(before, *p)]:
            return Report(f"一处也没有点：({out[0][0]:g}, {out[0][1]:g}) 在画面外。", ok=False)
        for i, p in enumerate(points):
            if i:
                self.win.sleep(0.12)  # a chosen card moves up, and the buttons light up
            self.win.click(*p)
        return Report("依次点了 " + "、".join(f"({x:g}, {y:g})" for x, y in points) + "。" + self._difference(before))


def _where(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How many pixels differ in each place."""
    h, w = a.shape[0] // CELL, a.shape[1] // CELL
    return differing(a, b)[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL).sum((1, 3))
