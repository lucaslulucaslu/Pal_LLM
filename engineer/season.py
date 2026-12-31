"""Play for hours while the engineer looks after the tools.

The player plays in stretches, each a program of its own. The engineer works on a copy at the same time; what it has
finished is swapped in between two stretches. If it breaks the program, it is taken back. If the tools the player had before
fail clearly more often with it, somebody who looks at the change and at what failed decides whether it has to go.

Work comes from the player's messages, from faults the engineer meets on the way, and from a look at what failed when nobody
complained. In a game that is still new it is also asked, in turn with that look, which tool would help most."""

from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from pal_llm import games
from pal_llm.config import Settings
from pal_llm.problems import Problems

from . import lab, records
from .agent import hand_over, work
from .job import Workshop, health
from .judge import spoiled
from .lab import read

ENOUGH = 60  # actions before a stretch says anything about the tools
FEW = 5  # failures in a stretch that are nothing to look into
REST = 2  # stretches without the question for a new tool after the engineer has said that none is needed
TOO_SHORT = 20  # actions from which nobody can tell what tool would help
NOTHING = {"actions": 0, "failed": 0.0, "broken": 0.0}


def worse(before: Path, after: Path, failed: tuple[str, ...]) -> bool:
    """Did clearly more go wrong in the second run, not just a bit of bad luck? Only the tools of both count: a new one may
    well report what an old one never said, such as a walk that ends at a wall."""
    both = tools_of(before) & tools_of(after)
    before, after = health(before, failed, both), health(after, failed, both)
    if min(before["actions"], after["actions"]) < ENOUGH:
        return False
    return any(after[k] > 2 * before[k] and after[k] - before[k] > 4 for k in ("failed", "broken"))


def stretch(project: Path, runs: Path, first: list[str], options: list[str]) -> Path | None:
    """One stretch of play. Returns the folder of its recording."""
    old = set(runs.glob("*/steps.jsonl"))
    subprocess.run([sys.executable, str(project / "main.py"), *first, "run", *options], cwd=project, check=False)
    new = sorted(set(runs.glob("*/steps.jsonl")) - old)
    if not new:
        return None
    run = new[-1].parent
    try:
        records.move(run, project / "workshop" / "records" / runs.name / run.name)
    except OSError as e:  # no reason to stop playing
        say(f"这一段的会话记录没有搬成，还留在 {records.folder(run)}：{e}")
    return run


def tools_of(run: Path) -> set[str]:
    return {t for e in read(run / "steps.jsonl") if e["type"] == "run" for t in e.get("tools", {})}


def what_to_build(run: Path, before: Path | None) -> str:
    """For a game whose tools are still being built: how the last stretch went, and what became of the newest tools."""
    lab.RUNS = run.parent
    text = lab.usage(run.name)
    new = tools_of(run) - tools_of(before) if before else set()
    if new:
        text += f"\n  这一段新换上的工具：{'、'.join(sorted(new))}。先看看玩家用没用、用得怎么样；没用上或者不好用，就先弄清为什么。"
    return (
        "没有别的事等着。看看玩家的动作花在哪里、哪里看不清或者总出错，挑一件最能帮上忙的工具做出来或者改好。只做一件，做到能用。"
        "如果现在没有值得做的，就说没有。\n" + text
    )


def failures(run: Path, failed: tuple[str, ...], most: int = 15) -> tuple[int, int, list[str]]:
    """How many actions failed, how many of them because the program itself broke, and a line for up to `most` of either kind."""
    events = read(run / "steps.jsonl")
    asked = {e["n"]: e for e in events if e["type"] == "call"}
    bad = [e for e in events if e["type"] == "result" and (e.get("error") or e.get("ok") is False or any(w in (e.get("result") or "") for w in failed))]
    broke = [e for e in bad if e.get("error")]  # the program itself: one is enough
    shown = broke[:most] + [e for e in bad if e not in broke][:: max(1, (len(bad) - len(broke)) // most)][:most]
    lines = [f"[{e['n']}] t={e['t']:.0f} {e['tool']}（{asked.get(e['n'], {}).get('args', {}).get('why', '')[:40]}）→ {(e.get('error') or e['result'])[:90]}" for e in shown]
    return len(bad), len(broke), lines


def what_failed(run: Path, failed: tuple[str, ...]) -> str:
    """For a look at what the player did not complain about: it often finds a way round a fault and says nothing."""
    bad, broke, lines = failures(run, failed)
    if bad < FEW and not broke:
        return ""
    crashed = f"其中 {broke} 个是程序自己出错（排在最前面），这一定要查。" if broke else ""
    return f"玩家没有留话。这一段里有 {bad} 个动作工具说没办成，下面是其中 {len(lines)} 个。{crashed}看看有没有程序的毛病。\n  " + "\n  ".join(lines)


def used(run: Path, failed: tuple[str, ...]) -> str:
    """How often was each tool used, and how often did it say that it had not done it?"""
    count: dict[str, list[int]] = {}
    for e in read(run / "steps.jsonl"):
        if e["type"] == "result":
            n = count.setdefault(e["tool"], [0, 0])
            n[0] += 1
            n[1] += bool(e.get("error")) or e.get("ok") is False or any(w in (e.get("result") or "") for w in failed)
    return "，".join(f"{k} {n} 次（{bad} 次没办成）" for k, (n, bad) in sorted(count.items(), key=lambda x: -x[1][0]))


def checked_last(problems: Problems) -> bool:
    """Was the last thing asked of the engineer here a look at what failed? Some tools honestly fail dozens of times in every
    stretch, such as a step towards somebody still out of reach, and nobody would ever ask for a new tool."""
    asked = [x["kind"] for x in problems.items if x.get("by") == "season"]
    return asked[-1:] == ["check"]


def what_broke(run: Path, known: list[dict]) -> str:
    """Errors of the program itself, for a stretch after which something else waits already: the player may have got round them
    without a word. An error like one in a `known` message is not told again."""
    broke = [e for e in read(run / "steps.jsonl") if e["type"] == "result" and e.get("error")]
    new = {e["n"] for e in broke if not any(e["tool"] in x["text"] and e["error"].split(":")[0] in x["text"] for x in known)}
    lines = [x for x in failures(run, ())[2][: len(broke)] if int(x[1:].split("]")[0]) in new]
    return f"这一段里有 {len(new)} 个动作是程序自己出错，玩家不一定提过。查出原因，改好。\n  " + "\n  ".join(lines) if new else ""


def blame(s: Settings, change: Workshop, before: Path, run: Path, failed: tuple[str, ...]) -> tuple[bool, str]:
    """More failed after this change: must it go?"""
    said = [f"[{e['n']}] t={e['t']:.0f} 玩家给工程师留话：{e['args'].get('text', '')}" for e in read(run / "steps.jsonl") if e["type"] == "call" and e["tool"] == "tell_engineer"]
    return spoiled(s, change.diff(), used(before, failed), used(run, failed), "\n".join(failures(run, failed, 50)[2] + said))


def ending(run: Path) -> str:
    """Why the stretch ended: "time" if it simply was up, "" if the program broke down, else what the player gave as the reason."""
    stops = [e for e in read(run / "steps.jsonl") if e["type"] == "stop"]
    return ("time" if stops[-1].get("as_planned") else stops[-1]["why"]) if stops else ""


def season(s: Settings, project: Path, hours: float, minutes: float, first: list[str] = (), options: list[str] = ()) -> None:
    game = games.load(s.game)
    failed = game.kit().failed
    end = time.time() + 3600 * hours
    earlier: Path | None = None  # the stretch before this one
    wanted = rest = 0  # the last request for a new tool; stretches in which nobody makes one
    before: Path | None = None  # the stretch before the change
    trial: Workshop | None = None  # the change that has to prove itself
    job: Future | None = None  # the engineer at work
    with ThreadPoolExecutor(1) as engineer:
        while time.time() < end:
            told = _problems(s)
            if job is None and told.open():
                job = engineer.submit(work, s, project, told.open(), past=told.closed())
            run = stretch(project, s.runs_dir, first, ["--minutes", f"{min(minutes, max(5.0, (end - time.time()) / 60)):g}", *options])
            why, now = (ending(run), health(run, failed)) if run else ("", NOTHING)
            say(f"这一段：{now['actions']} 个动作，每百个里工具没办成 {now['failed']:g} 次，玩家说不对劲 {now['broken']:g} 次。")
            guilty, reason = trial and not why, ""
            if trial and why and worse(before, run, failed):
                guilty, reason = blame(s, trial, before, run, failed)
                if not guilty:
                    say(f"换上改动以后没办成的多了，但不用退回：{reason}")
            if guilty:
                trouble = reason if why else "程序中途坏了"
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
                new = hand_over_from(job, _problems(s))
                if new:
                    trial, before = new, run
                if any(x["id"] == wanted and x["state"] == "declined" for x in _problems(s).closed()):
                    rest, wanted = REST + 1, 0
                job = None
            rest = max(0, rest - 1)
            waiting = _problems(s).open()
            if job or waiting:
                if run and (text := what_broke(run, told.open() + waiting)):
                    _problems(s).add("check", text, run=run.name, t=0, n=0, by="season")
            elif run:
                build = game.grow and not rest and now["actions"] >= TOO_SHORT
                turn = build and checked_last(_problems(s)) and not failures(run, failed)[1]  # not another look before that
                if not turn and (text := what_failed(run, failed)):
                    _problems(s).add("check", text, run=run.name, t=0, n=0, by="season")
                elif build:
                    wanted = _problems(s).add("build", what_to_build(run, earlier), run=run.name, t=0, n=0, by="season")
            earlier = run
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
