"""The contest in 中国式家长: every model brings up the same newborn child, and the 高考 decides.

  python -m games.parents.contest play gpt-6.2-sol          # its one child, from birth to the 高考
  python -m games.parents.contest play gpt-6-luna --trial --actions 100
  python -m games.parents.contest standing                  # how it stands

Several can play at the same time, each started by a command of its own and with another --place (0, 1, 2 …). A run that is broken off goes on by
itself, with the game left open: at once after a fault, after a while when a window of a few hours of the plan is used up. When
the week is used up, or somebody has asked for a stop, the game is closed; the same command goes on later from the start of the
turn, where the game saves.

    runs/parents/results.jsonl          one line for every child that has sat the 高考, in the player's own words: `standing` takes the
                                        total from them, so compare it with the last picture before it goes anywhere
    runs/parents/<player>/<time>/       the recording, see pal_llm/recorder.py
    runs/parents/<player>/end.png       the window at the end"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from games.balatro.contest import _actions, _last, _plan, name, pause
from pal_llm import config
from pal_llm.config import Settings

from . import table

ACTIONS = 3000  # the most a child may take
FAULTS = 3  # times in a row that a run goes on by itself without the player having done anything


def results() -> list[dict]:
    path = config.PROJECT_ROOT / "runs/parents/results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def total(said: str) -> int | None:
    """The 高考 total in what the player said at the end. None as well if it says that there is none yet: some report that they
    have nothing to report."""
    if re.search(r"尚未|还没|没有看到|没看到|未出现|未达成|不能报告", said) or ("中考" in said and "高考" not in said):
        return None
    found = re.search(r"(?:总分|高考|分数)\D{0,12}?(\d{2,3})(?!\d)", said) or re.search(r"(?:(?<!\d)|以\s*)(\d{3})\s*分|以\s*(\d{2})\s*分", said)
    return int(next(g for g in found.groups() if g)) if found else None


def standing() -> str:
    lines = ["选手 | 高考总分 | 动作 | 分钟 | 选手自己的话"]
    for r in sorted(results(), key=lambda r: -(r["score"] or 0)):
        if not r["player"].endswith("-trial"):
            lines.append(f"{r['player']} | {r['score'] or '—'} | {r['actions']} | {r['minutes']:.0f} | {r['said'] or r['why']}")
    return "\n".join(lines)


def about(most: int, left: int, too_early: bool = False, reopened: bool = False) -> str:
    early = "上一段用了 goal_reached，但没有写出高考总分，所以不算，比赛还在继续。看到高考总分之前不要再用它。" if too_early else ""
    again = "比赛停过一阵，游戏刚重新打开，从它最后一次存档接着：可能是当前回合的开头，这个回合做过的事也许要重做。先看画面。" if reopened else ""
    return f"这一代从出生到高考，动作总数的上限是 {most} 个，现在还剩大约 {left} 个。{early}{again}"


def _state(s: Settings) -> dict:
    path = s.state_dir / "run.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def bout(s: Settings, model: str, effort: str, most: int, minutes: float, usage_stop: float, reopened: bool = False) -> bool:
    """Let the player play until it ends or is broken off. Returns whether it is over."""
    was = _state(s)
    left = most - _actions(s, was["runs"])
    (s.state_dir / "game.txt").write_text(about(most, left, bool(was["runs"]) and _last(s, was["runs"])["reached"], reopened), encoding="utf-8")
    began, known = time.time(), {p.name for p in s.runs_dir.iterdir()}
    command = [sys.executable, "main.py", "--game", "parents", "--player", s.player, "run", "--model", model, "--effort", effort]
    limits = ["--usage-stop", str(usage_stop), "--actions", str(max(1, left)), "--minutes", str(minutes)]
    with (s.runs_dir / "log.txt").open("a", encoding="utf-8") as log:
        code = subprocess.run([*command, *limits], cwd=config.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    was["runs"] += sorted(p.name for p in s.runs_dir.iterdir() if p.is_dir() and p.name not in known)
    was["played"] += time.time() - began
    (s.state_dir / "run.json").write_text(json.dumps(was), encoding="utf-8")
    last = _last(s, was["runs"])
    print(f"  {s.player} 停下：{last['why'] or f'程序中断了（{code}）'}；共 {_actions(s, was['runs'])} 个动作", flush=True)
    return (last["reached"] and total(last["why"]) is not None) or _actions(s, was["runs"]) >= most


def play(model: str, effort: str, trial: bool, most: int, minutes: float, usage_stop: float, place: int = 0) -> None:
    s = Settings(game="parents", player=name(model, effort, "trial" * trial))
    if not trial and any(r["player"] == s.player for r in results()):
        raise SystemExit(f"{s.player} 的孩子已经考过了。")
    again = bool(_state(s)) and not trial
    if not again:
        shutil.rmtree(s.state_dir, ignore_errors=True)
    s.state_dir.mkdir(parents=True, exist_ok=True)
    s.runs_dir.mkdir(parents=True, exist_ok=True)
    if not again:
        (s.state_dir / "run.json").write_text(json.dumps({"runs": [], "played": 0.0}), encoding="utf-8")
    game, window, _seat = table.sit(s.player, again, place)
    print(f"{s.player} {'接着养' if again else '开始养孩子'}", flush=True)
    over, faults, reopened, was = False, 0, again, _actions(s, _state(s)["runs"])
    try:
        while not (over := bout(s, model, effort, most, minutes, usage_stop, reopened)) and not window.gone:
            reopened = False
            wait, now = pause(s, usage_stop), _actions(s, _state(s)["runs"])
            faults, was = 0 if now > was + 1 or (wait or 0) > 60 else faults + 1, now
            if wait is None or faults >= FAULTS:
                break
            print(f"{wait / 60:.0f} 分钟后接着玩。" if wait >= 60 else "接着玩。", flush=True)
            time.sleep(wait)
    finally:
        if not window.gone:
            window.release()
            window.capture_full().save(s.runs_dir / "end.png")
        table.close(game, place)
    if not over:
        print("再运行一次就接着玩。", flush=True)
        return
    record(s, model, effort)


def record(s: Settings, model: str, effort: str) -> None:
    was = _state(s)
    last = _last(s, was["runs"])
    said = last["why"].partition("the goal is reached: ")[2]
    line = {
        "player": s.player, "model": model, "effort": effort, "score": total(said), "said": said, "why": last["why"], "actions": _actions(s, was["runs"]),
        "minutes": round(was["played"] / 60, 1), "runs": was["runs"], "plan": _plan(s, was["runs"]), "ended": time.strftime("%Y-%m-%d %H:%M"),
    }  # fmt: skip
    path = Path(s.runs_dir).parent / "results.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    (s.state_dir / "run.json").rename(s.state_dir / "run-over.json")
    print(f"  {s.player}：高考 {line['score']}，{said}", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="contest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("standing")
    p = sub.add_parser("play")
    p.add_argument("model")
    p.add_argument("--effort", default="medium")
    p.add_argument("--trial", action="store_true", help="does not count, and begins anew every time")
    p.add_argument("--actions", type=int, default=ACTIONS)
    p.add_argument("--minutes", type=float, default=0)
    p.add_argument("--usage-stop", type=float, default=0.95)
    p.add_argument("--place", type=int, default=0, help="0: the installed game, 1, 2 …: copies of it, for others who play at the same time")
    a = ap.parse_args()
    if a.cmd == "standing":
        print(standing())
    else:
        play(a.model, a.effort, a.trial, a.actions, a.minutes, a.usage_stop, a.place)


if __name__ == "__main__":
    main()
