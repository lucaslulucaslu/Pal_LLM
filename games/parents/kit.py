"""中国式家长 (Chinese Parents). The program recognises nothing in the picture: reading it is up to the player, and the same
hands are lent to every model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from games.balatro.table import fix_size
from pal_llm import kit
from pal_llm.kit import NUM, Report, Tool
from pal_llm.pictures import changed, differing, widened

MOST = 8  # clicks at a time
FEW = 200  # px that differ from one look to the next mean nothing
CELL = 16  # px: places are told apart as finely as this
RESTLESS = 2.0  # s: what has moved in the same place for this long moves by itself, like the pointing hand of the lessons
OFTEN = 0.4  # of the looks in that time
KEEP = 0.2  # s between the pictures kept while waiting
NOTICE = 1500  # px: whatever came and went and was larger than this is shown to the player
USEFUL = "press_keys", "click", "point", "drag", "scroll", "type_text", "wait", "zoom"  # of the tools every game has


class Kit(kit.Kit):
    wrap_up = 0  # the window stays open, and the game saves by itself after every turn
    no_news = "没有看到新的画面"
    words = {"points": "位置"}
    sections = {
        "controls": "操作：点哪里会发生什么，还没弄清的有哪些",
        "rules": "规则：属性、脑洞、学习、日程、商店、面子、考试等等，亲眼确认过的",
        "plan": "打算：离高考还有多久，现在的重点，接下来几回合怎么安排",
        "child": "孩子：第几回合、各项属性、学会了什么、发生过的大事",
    }

    def opening(self) -> str:
        note = self.state_dir / "game.txt" if self.state_dir else Path()
        return note.read_text(encoding="utf-8").strip() if note.is_file() else ""

    _alive: np.ndarray | None = None  # where it went on moving when the game last stood still
    _film: list[np.ndarray] = []  # what was to be seen while waiting
    _flash: np.ndarray | None = None  # the notice that came and went after the last action

    def resume(self, tool: str = "") -> None:
        super().resume(tool)
        if (hwnd := getattr(self.win, "hwnd", None)) and fix_size(hwnd):
            self.win.sleep(0.5)
        if hands := getattr(self.win, "hands", None):  # out of focus the game stands still, on a black screen for example, and waiting does not help
            hands._awake = False
            hands.wake()

    def settle(self, timeout: float = 12.0, still: float = 0.5) -> np.ndarray:
        """Wait until nothing moves any more but what moves by itself."""
        f, began = self.win.capture(), self.win.now()
        seen: list[tuple[float, np.ndarray]] = []  # when, and how much changed in each place
        alive = np.zeros((f.shape[0] // CELL, f.shape[1] // CELL), bool) if self._alive is None else self._alive
        since = now = kept = began
        film = [f]
        while now - began < timeout and now - since < still:
            self.win.sleep(0.05)
            g = self.win.capture()
            now = self.win.now()
            seen = [x for x in seen if now - x[0] <= RESTLESS] + [(now, _where(f, g))]
            f = g
            if now - kept >= KEEP:
                film.append(g)
                kept = now
            if now - began >= RESTLESS:
                alive = alive | widened(np.mean([m > 0 for _, m in seen], 0) >= OFTEN, 1)
            since = max((t for t, m in seen if m[~alive].sum() >= FEW), default=max(began, now - RESTLESS))
        moving = [m > 0 for t, m in seen if t > since]
        self._alive = widened(np.any(moving, 0), 1) if moving else None
        self._film = film
        return f

    def _difference(self, before: np.ndarray, most: float = 0.0) -> str:
        """The game says for two seconds why it refuses something, and then all is as it was before. Whoever only sees the
        end takes the button for broken, so that moment is kept."""
        self._flash = None
        said = super()._difference(before, most)
        after = self._film[-1]
        still = ~self._alive if self._alive is not None else np.ones((after.shape[0] // CELL, after.shape[1] // CELL), bool)
        apart = lambda a, b: int(_where(a, b)[still].sum())  # noqa: E731
        if apart(before, after) >= NOTICE:
            return said
        shown = [min(apart(before, g), apart(g, after)) for g in self._film]
        if max(shown) < NOTICE:
            return said
        self._flash = self._film[int(np.argmax(shown))]
        return "画面途中闪过一下别的内容，附了那时的画面；现在又和之前一样。"

    def _with_flash(self, report: Report) -> Report:
        if self._flash is not None and report.ok:
            report.pages.append(self._flash)
            report.acted, self._flash = True, None
        return report

    def click(self, *a, **k) -> Report:
        return self._with_flash(super().click(*a, **k))

    def drag(self, *a, **k) -> Report:
        return self._with_flash(super().drag(*a, **k))

    def press(self, *a, **k) -> Report:
        return self._with_flash(super().press(*a, **k))

    def tools(self) -> list[Tool]:
        spot = {"type": "object", "properties": {"x": NUM, "y": NUM}, "required": ["x", "y"]}
        several = Tool(
            "click_several", "连点", f"依次点几处，每处点一下左键，一次最多 {MOST} 处。每点一下都等画面停下来，并留一张给你看。后面的位置不能因为前面的点击而移动。",
            {"points": {"type": "array", "items": spot, "minItems": 1, "maxItems": MOST}}, lambda a: self.several([(p["x"], p["y"]) for p in a["points"]]), move=True,
        )  # fmt: skip
        usual = {t.name: t for t in super().tools()}
        return [several, *(usual[name] for name in USEFUL)]

    def several(self, points: list[tuple[float, float]]) -> Report:
        before, pages = self.win.capture(), []
        if out := [p for p in points if not self._inside(before, *p)]:
            return Report(f"一处也没有点：({out[0][0]:g}, {out[0][1]:g}) 在画面外。", ok=False)
        for p in points:
            was = self.win.capture()
            self.win.click(*p)
            self._difference(was)
            pages.append(self._film[-1] if self._flash is None else self._flash)
        self._flash = None
        share = changed(before, self._film[-1])
        return Report("依次点了 " + "、".join(f"({x:g}, {y:g})" for x, y in points) + f"。每点一下的画面都附上了；前后相比变了 {share:.0%}。", pages)


def _where(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How many pixels differ in each place."""
    h, w = a.shape[0] // CELL, a.shape[1] // CELL
    return differing(a, b)[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL).sum((1, 3))
