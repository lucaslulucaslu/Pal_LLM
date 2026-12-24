"""Play for hours while the engineer looks after the tools.

The player plays in stretches, each a program of its own. The engineer works on a copy at the same time; what it has
finished is swapped in between two stretches. If the player fares clearly worse with it than before, it is taken back."""

from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from pal_llm.config import Settings
from pal_llm.probes import FAILED
from pal_llm.problems import Problems

from .agent import hand_over, work
from .job import Workshop, health
from .lab import read

ENOUGH = 60  # actions before a stretch says anything about the tools
FEW = 5  # failures in a stretch that are nothing to look into
NOTHING = {"actions": 0, "failed": 0.0, "broken": 0.0}


def worse(before: dict, after: dict) -> bool:
    """Clearly more went wrong, not just a bit of bad luck."""
    if min(before["actions"], after["actions"]) < ENOUGH:
        return False
    return any(after[k] > 2 * before[k] and after[k] - before[k] > 4 for k in ("failed", "broken"))


def stretch(project: Path, runs: Path, first: list[str], options: list[str]) -> Path | None:
    """One stretch of play. Returns the folder of its recording."""
    old = set(runs.glob("*/steps.jsonl"))
    subprocess.run([sys.executable, str(project / "main.py"), *first, "run", *options], cwd=project, check=False)
    new = sorted(set(runs.glob("*/steps.jsonl")) - old)
    return new[-1].parent if new else None


def what_failed(run: Path) -> str:
    """For a look at what the player did not complain about: it often finds a way round a fault and says nothing."""
    events = read(run / "steps.jsonl")
    asked = {e["n"]: e for e in events if e["type"] == "call"}
    bad = [e for e in events if e["type"] == "result" and (e.get("error") or any(w in (e.get("result") or "") for w in FAILED))]
    if len(bad) < FEW:
        return ""
    lines = [f"[{e['n']}] t={e['t']:.0f} {e['tool']}（{asked.get(e['n'], {}).get('args', {}).get('why', '')[:40]}）→ {(e.get('error') or e['result'])[:90]}" for e in bad[:: max(1, len(bad) // 30)][:30]]
    return f"玩家没有留话。这一段里有 {len(bad)} 个动作工具说没办成，下面是其中 {len(lines)} 个。看看有没有程序的毛病。\n  " + "\n  ".join(lines)


def ending(run: Path) -> str:
    """Why the stretch ended: "time" if it simply was up, "" if the program broke down, else what the player gave as the reason."""
    stops = [e for e in read(run / "steps.jsonl") if e["type"] == "stop"]
    return ("time" if stops[-1].get("as_planned") else stops[-1]["why"]) if stops else ""


def season(s: Settings, project: Path, hours: float, minutes: float, first: list[str] = (), options: list[str] = ()) -> None:
    end = time.time() + 3600 * hours
    before: dict | None = None  # how the stretch before the change went
    trial: Workshop | None = None  # the change that has to prove itself
    job: Future | None = None  # the engineer at work
    with ThreadPoolExecutor(1) as engineer:
        while time.time() < end:
            told = _problems(s)
            if job is None and told.open():
                job = engineer.submit(work, s, project, told.open(), past=told.closed())
            run = stretch(project, s.runs_dir, first, ["--minutes", f"{min(minutes, max(5.0, (end - time.time()) / 60)):g}", *options])
            why, now = (ending(run), health(run, FAILED)) if run else ("", NOTHING)
            say(f"这一段：{now['actions']} 个动作，每百个里工具没办成 {now['failed']:g} 次，玩家说不对劲 {now['broken']:g} 次。")
            if trial and (not why or worse(before, now)):
                trouble = f"之前 {before}，现在 {now}" if why else "程序中途坏了"
                say(f"换上改动以后反而更糟（{trouble}），退回原来的程序：{'、'.join(trial.back())}")
                _problems(s).add("broken", f"上次的改动让工具变差了（{trouble}），已经退回。改动在 {trial.dir.name}。", run=run.name if run else "", t=0, n=0)
                trial = None
            elif not why:
                say("程序中途坏了，不是工程师的改动引起的，停下。")
                break
            elif now["actions"] >= ENOUGH:
                trial = None  # good enough to stay
            if why not in ("", "time"):
                say(f"停下：{why}")
                break
            if job and job.done():
                if new := hand_over_from(job, _problems(s)):
                    trial, before = new, now
                job = None
            if job is None and run and not _problems(s).open() and (text := what_failed(run)):
                _problems(s).add("check", text, run=run.name, t=0, n=0, by="season")
        if job:
            say("等工程师做完手上的事……")
            hand_over_from(job, _problems(s))


def say(text: str) -> None:
    print(f"\n🔁 {text}", flush=True)


def _problems(s: Settings) -> Problems:
    """Read again each time: the player adds to them while it plays."""
    return Problems(s.state_dir / "problems.jsonl")


def hand_over_from(job: Future, problems: Problems) -> Workshop | None:
    try:
        return hand_over(*job.result(), problems)
    except Exception as e:  # connection trouble: the messages stay open for the next time
        print(f"🔧 工程师的工作中断了：{type(e).__name__}: {e}", flush=True)
        return None
