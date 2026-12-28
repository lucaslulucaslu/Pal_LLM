"""Tools the player makes for itself: a series of its own actions under one name, repeated as often as it wants.

A shortcut can do nothing the player could not do step by step. It stops by itself as soon as something comes up
that needs a decision, and says after which step. Knows nothing about the particular game."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .language import listed, say

MAX_STEPS = 12
MAX_TIMES = 20
MAX_ACTIONS = 80  # one call must come back some time
MAX_SECONDS = 150.0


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

    def make(self, name: str, what: str, steps: list[dict], moves: dict, states: dict[str, str]) -> str:
        """`moves`: the actions a step may use. `states`: the situations it may expect, see Kit.situation."""
        name = name.strip()
        if not name or not steps:
            return say("没有做成：要有名字，也至少要有一步。", "Not made: it needs a name and at least one step.")
        if len(steps) > MAX_STEPS:
            return say(f"没有做成：最多 {MAX_STEPS} 步，这里有 {len(steps)} 步。", f"Not made: {MAX_STEPS} steps at most, these are {len(steps)}.")
        for i, s in enumerate(steps, 1):
            if s.get("tool") not in moves:
                return say(f"没有做成：第 {i} 步的 {s.get('tool')} 不能用在快捷动作里。能用的：", f"Not made: {s.get('tool')} in step {i} cannot be used in a shortcut. These can: ") + listed(moves) + say("。", ".")
            if s.get("then") not in (None, *states):
                return say(f"没有做成：第 {i} 步的 then 只能是 ", f"Not made: then in step {i} can only be ") + (listed(states) or say("空着", "left out")) + say("。", ".")
        old = name in self.all
        self.all[name] = {"what": what.strip(), "steps": [{k: v for k, v in s.items() if k in ("tool", "args", "then")} for s in steps], "used": 0, "stopped": 0}
        self._save()
        holes = self.holes(name)
        done = say(f"{'改好了' if old else '做好了'}快捷动作“{name}”，共 {len(steps)} 步", f'Shortcut "{name}" {"changed" if old else "made"}, {len(steps)} steps')
        return done + (say("，用的时候要填：", "; to be filled in when used: ") + listed(holes) if holes else "") + say("。", ".")

    def drop(self, name: str) -> str:
        if self.all.pop(name.strip(), None) is None:
            return say(f"没有叫“{name}”的快捷动作。", f'There is no shortcut called "{name}".')
        self._save()
        return say(f"已删掉“{name}”。", f'"{name}" deleted.')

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
            f"- {n}"
            + (say(f"（要填：{listed(h)}）", f" (to fill in: {listed(h)})") if (h := self.holes(n)) else "")
            + say(f"：{s['what']} 用过 {s['used']} 次，其中 {s['stopped']} 次中途停下。", f": {s['what']} Used {s['used']} times, stopped on the way {s['stopped']} times.")
            for n, s in self.all.items()
        )

    def run(self, name: str, values: dict, times: int, moves: dict, kit, note=lambda *_: None) -> tuple[str, list, bool]:
        """`kit` tells when to stop, see Kit.halt. Returns (report, pages, went to the end)."""
        s = self.all.get(name.strip())
        if not s:
            return say(f"没有叫“{name}”的快捷动作。已有：{listed(self.all) or '无'}。", f'There is no shortcut called "{name}". There are: {listed(self.all) or "none"}.'), [], False
        if missing := [h for h in self.holes(name.strip()) if h not in values]:
            return say(f"没有执行：还要填 {listed(missing)}。", f"Not run: still to be filled in: {listed(missing)}."), [], False
        # All of them before the first step: a "-35" once broke off the fifth, and the menu opened by the first stayed open.
        kinds, filled = {t.name: {"type": "object", "properties": t.props} for t in kit.tools()}, []
        for i, step in enumerate(s["steps"], 1):
            try:
                filled.append(_fill(step.get("args", {}), values, kinds.get(step["tool"], {})))
            except ValueError as e:
                return say(f"没有执行，一步都没做：第 {i} 步（{step['tool']}）的 {e}。", f"Not run, no step was done: in step {i} ({step['tool']}), {e}."), [], False
        times, lines, pages, stop, over = max(1, min(MAX_TIMES, times)), [], [], "", ""
        began, start, done, n, before = time.monotonic(), kit.situation(), 0, 0, None
        for round_ in range(1, times + 1):
            for i, step in enumerate(s["steps"], 1):
                args, last, before = filled[i - 1], before, kit.mark()
                if n and kit.notice(last, before):  # this step may close it, and only the screen at the end is shown
                    pages.append(before)
                    lines[-1] = (*lines[-1][:2], lines[-1][2] + say("这时出现了牌子，留了画面。", " A notice came up here; a picture of it is kept."))
                note(step["tool"], args)
                rep = moves[step["tool"]](args)
                text, new, ok, news, acted = (rep, [], True, "", False) if isinstance(rep, str) else (rep.text, rep.pages, rep.ok, rep.stop, rep.acted)
                n, now = n + 1, kit.situation()
                lines.append((round_, i, text))
                pages += new
                same = ok and not acted and step["tool"] not in kit.waits and kit.same(before, kit.mark())  # may take a second
                well = ok and step.get("then") in (None, now)
                if well and (over := kit.over(start, now, step, s["steps"][i:])):
                    break
                if well and news and i == len(s["steps"]) and round_ == times:
                    break  # nothing is left that it could keep us from, and the report of this step tells it
                stop = news if ok and news else kit.halt(start, now, step, same, ok)
                if not stop and step.get("then") and now != step["then"]:
                    should, is_ = kit.states.get(step["then"], step["then"]), kit.states.get(now, now)
                    stop = say(f"这一步之后应该{should}，现在却是{is_}", f'after this step it should be "{should}", but it is "{is_}"')
                if not stop and (n >= MAX_ACTIONS or time.monotonic() - began > MAX_SECONDS):
                    stop = say("已经做了很久", "it has been running for a long time")
                if stop:
                    break
                start = kit.since(start, now, step)
            if stop or over:
                break
            done += 1
        s["used"] += 1
        whole = not stop or (done > 0 and times > 1)  # a loop ends by stopping, that is what it is for
        s["stopped"] += not whole
        self._save()
        round_, i = lines[-1][:2]
        last = say(f"第 {round_} 遍第 {i} 步", f"round {round_}, step {i}") if times > 1 else say(f"第 {i} 步", f"step {i}")
        tool = s["steps"][lines[-1][1] - 1]["tool"]
        if stop:
            head = say(f"“{name}”停在{last}（{tool}）：{stop}。完整做了 {done} 遍。", f'"{name}" stopped at {last} ({tool}): {stop}. Complete rounds: {done}.')
        else:
            head = say(f"“{name}”做完了", f'"{name}" is done') + (say(f" {done} 遍。", f", {done} rounds.") if times > 1 else say("。", "."))
        if over:
            head = say(f"“{name}”做到{last}（{tool}）为止：{over}", f'"{name}" ended with {last} ({tool}): {over}')
            head += say("，后面的步骤用不着了。", "; the steps after it are not needed.") if lines[-1][1] < len(s["steps"]) else say("。", ".")
        shown = lines if len(lines) <= 14 else [*lines[:4], None, *lines[-8:]]
        return "\n".join([head, *(f"  {x[0]}.{x[1]} {x[2]}" if x else say("  ……", "  …") for x in shown)]), pages, not stop


def _fill(v, values: dict, kind: dict, name: str = ""):
    """`kind`: the JSON schema of this argument. ValueError, with words for the player, if it wants a number and gets none."""
    if isinstance(v, str) and "{" in v and values:
        hole = v
        if v[0] == "{" and v[-1] == "}" and v[1:-1] in values:
            v = values[v[1:-1]]  # keeps a number a number
        else:
            for k, x in values.items():
                v = v.replace("{" + k + "}", str(x))
        return _fill(v, {}, kind, say(f"{name}（{hole}）", f"{name} ({hole})"))
    if kind.get("type") in ("number", "integer"):
        return _number(v, kind["type"] == "integer", name)
    if kind.get("type") == "string" and isinstance(v, (int, float)):
        return str(v)  # the key 3
    if isinstance(v, dict):
        return {k: _fill(x, values, kind.get("properties", {}).get(k, {}), k) for k, x in v.items()}
    if isinstance(v, list):
        return [_fill(x, values, kind.get("items", {}), name) for x in v]
    return v


def _number(v, whole: bool, name: str) -> float:
    """Players also write "-35" for -35."""
    try:
        n = math.nan if isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        n = math.nan
    if not math.isfinite(n) or whole and n % 1:
        raise ValueError(say(f"{name}要填{'整数' if whole else '数字'}，现在是“{v}”", f'{name} has to be {"a whole number" if whole else "a number"}, but it is "{v}"'))
    return n if n % 1 else int(n)


def repeated(signs: list[str], times: int = 3) -> int:
    """How long is the series of actions that the player has just done `times` times in a row? 0: none."""
    for k in range(2, 6):
        part = signs[-k:]
        if len(signs) >= k * times and all(signs[len(signs) - k * (j + 1) : len(signs) - k * j] == part for j in range(times)):
            return 0 if len(set(part)) == 1 else k
    return 0
