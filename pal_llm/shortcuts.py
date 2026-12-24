"""Tools the player makes for itself: a series of its own actions under one name, repeated as often as it wants.

A shortcut can do nothing the player could not do step by step. It stops by itself as soon as something comes up
that needs a decision, and says after which step. Knows nothing about the particular game."""

from __future__ import annotations

import json
import time
from pathlib import Path

MAX_STEPS = 12
MAX_TIMES = 20
MAX_ACTIONS = 80  # one call must come back some time
MAX_SECONDS = 150.0
WALKS = ("walk_to", "walk_steps", "walk_on_map", "travel_to")
STATES = {"map": "在地图上", "menu": "菜单、选项或列表开着", "text": "有文字", "battle": "在战斗中", "lost": "全员倒下", "elsewhere": "不在认识的地图上"}


class Shortcuts:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.all: dict[str, dict] = {}
        if path and path.exists():
            self.all = json.loads(path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.all, ensure_ascii=False, indent=1), encoding="utf-8")

    def make(self, name: str, what: str, steps: list[dict], moves: dict) -> str:
        """`moves`: the actions a step may use."""
        name = name.strip()
        if not name or not steps:
            return "没有做成：要有名字，也至少要有一步。"
        if len(steps) > MAX_STEPS:
            return f"没有做成：最多 {MAX_STEPS} 步，这里有 {len(steps)} 步。"
        for i, s in enumerate(steps, 1):
            if s.get("tool") not in moves:
                return f"没有做成：第 {i} 步的 {s.get('tool')} 不能用在快捷动作里。能用的：{'、'.join(moves)}。"
            if s.get("then") not in (None, *STATES):
                return f"没有做成：第 {i} 步的 then 只能是 {'、'.join(STATES)}。"
        old = name in self.all
        self.all[name] = {"what": what.strip(), "steps": [{k: v for k, v in s.items() if k in ("tool", "args", "then")} for s in steps], "used": 0, "stopped": 0}
        self._save()
        holes = self.holes(name)
        return f"{'改好了' if old else '做好了'}快捷动作“{name}”，共 {len(steps)} 步" + (f"，用的时候要填：{'、'.join(holes)}。" if holes else "。")

    def drop(self, name: str) -> str:
        if self.all.pop(name.strip(), None) is None:
            return f"没有叫“{name}”的快捷动作。"
        self._save()
        return f"已删掉“{name}”。"

    def holes(self, name: str) -> list[str]:
        """Names in curly brackets inside the steps: to be filled in each time."""
        out: list[str] = []

        def look(v) -> None:
            if isinstance(v, str):
                for part in v.split("{")[1:]:
                    if "}" in part and (h := part.split("}")[0]) and h not in out:
                        out.append(h)
            elif isinstance(v, (list, dict)):
                for x in v.values() if isinstance(v, dict) else v:
                    look(x)

        for s in self.all[name]["steps"]:
            look(s.get("args", {}))
        return out

    def render(self) -> str:
        return "\n".join(
            f"- {n}" + (f"（要填：{'、'.join(h)}）" if (h := self.holes(n)) else "") + f"：{s['what']} 用过 {s['used']} 次，其中 {s['stopped']} 次中途停下。"
            for n, s in self.all.items()
        )

    def run(self, name: str, values: dict, times: int, moves: dict, state, place, note=lambda *_: None) -> tuple[str, list, bool]:
        """`state()` names the situation on screen, `place()` where the hero stands. Returns (report, pages, went to the end)."""
        s = self.all.get(name.strip())
        if not s:
            return f"没有叫“{name}”的快捷动作。已有：{'、'.join(self.all) or '无'}。", [], False
        if missing := [h for h in self.holes(name.strip()) if h not in values]:
            return f"没有执行：还要填 {'、'.join(missing)}。", [], False
        times, lines, pages, stop = max(1, min(MAX_TIMES, times)), [], [], ""
        began, start, done, n = time.monotonic(), state(), 0, 0
        for round_ in range(1, times + 1):
            for i, step in enumerate(s["steps"], 1):
                args, before = _fill(step.get("args", {}), values), place()
                note(step["tool"], args)
                rep = moves[step["tool"]](args)
                text, new, ok = (rep, [], True) if isinstance(rep, str) else (rep.text, rep.pages, rep.ok)
                n, now = n + 1, state()
                lines.append((round_, i, text))
                pages += new
                if now == "lost":
                    stop = "全员倒下"
                elif not ok:
                    stop = "这一步没做成"
                elif now == "battle" and start != "battle":
                    stop = "进了战斗"
                elif start == "battle" and now != "battle":
                    stop = "已经不在战斗中"
                elif step.get("then") and now != step["then"]:
                    stop = f"这一步之后应该{STATES[step['then']]}，现在却是{STATES[now]}"
                elif now == "menu" and step["tool"] != "press_keys" and not step.get("then"):
                    stop = "有选项或列表开着，要你来选"
                elif step["tool"] in WALKS and place() == before:
                    stop = "人没有走动"
                elif n >= MAX_ACTIONS or time.monotonic() - began > MAX_SECONDS:
                    stop = "已经做了很久"
                if stop:
                    break
            if stop:
                break
            done += 1
        s["used"] += 1
        whole = not stop or (done > 0 and times > 1)  # a loop ends by stopping, that is what it is for
        s["stopped"] += not whole
        self._save()
        last = f"第 {lines[-1][0]} 遍第 {lines[-1][1]} 步" if times > 1 else f"第 {lines[-1][1]} 步"
        head = f"“{name}”停在{last}（{s['steps'][lines[-1][1] - 1]['tool']}）：{stop}。完整做了 {done} 遍。" if stop else f"“{name}”做完了" + (f" {done} 遍。" if times > 1 else "。")
        shown = lines if len(lines) <= 14 else [*lines[:4], None, *lines[-8:]]
        return "\n".join([head, *(f"  {x[0]}.{x[1]} {x[2]}" if x else "  ……" for x in shown)]), pages, not stop


def _fill(v, values: dict):
    if isinstance(v, dict):
        return {k: _fill(x, values) for k, x in v.items()}
    if isinstance(v, list):
        return [_fill(x, values) for x in v]
    if isinstance(v, str) and "{" in v:
        if v[0] == "{" and v[-1] == "}" and v[1:-1] in values:
            return values[v[1:-1]]  # keeps a number a number
        for k, x in values.items():
            v = v.replace("{" + k + "}", str(x))
    return v


def repeated(signs: list[str], times: int = 3) -> int:
    """How long is the series of actions that the player has just done `times` times in a row? 0: none."""
    for k in range(2, 6):
        part = signs[-k:]
        if len(signs) >= k * times and all(signs[len(signs) - k * (j + 1) : len(signs) - k * j] == part for j in range(times)):
            return 0 if len(set(part)) == 1 else k
    return 0
