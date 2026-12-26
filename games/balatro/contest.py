"""The contest in 小丑牌: every model plays the same runs, one after the other, and the referee writes the score sheet.

  python -m games.balatro.contest play gpt-6-luna --games 3            # three runs; what it has noted down goes with it
  python -m games.balatro.contest play gpt-6-luna --games 3 --fresh    # … without: every run is its first
  python -m games.balatro.contest play gpt-6-luna --games 5 --climb    # five tries; after a win one stake higher every time, until it loses
  python -m games.balatro.contest play gpt-6.3-astra --climb --from 6  # a stronger one takes up the run another has lost: run 6, purple stake
  python -m games.balatro.contest standing                             # how it stands

Several can play at the same time, each started by a command of its own and with another --place. A run that is broken off goes
on by itself from the same place: at once after a fault, after a while when a window of a few hours of the plan is used up. When
it is the week that is used up, or somebody has asked for a stop, it goes on when the command is given again.

    runs/balatro/results.jsonl                  one line for every run that has come to its end
    runs/balatro/<player>/<time>/               the recording, see pal_llm/recorder.py
    runs/balatro/<player>/game-<n>.jsonl        the score sheet: how the run stood after every step"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time

from pal_llm import config
from pal_llm.config import Settings

from . import table
from .referee import Referee

SEEDS = "XP4E5GU2 3VD353LG 7VEKKM6D QZUA7J1Q D1MLGM4P MGJ77A16 ZWEEXD88 8MZSDET3 KFXWCLMK HN4NMZYT".split()  # drawn by lot
AFTER = 90.0  # s a player may still act after a run that is won, before it is ended
FAULTS = 3  # times in a row that a run goes on by itself without the player having done anything
PAUSE = 20 * 60.0  # s until the next look at the plan


def name(model: str, effort: str, *more: str) -> str:
    return "-".join([re.sub(r"[^a-z0-9.-]", "-", model.lower()), effort, *filter(None, more)])


def one(player: str, model: str, effort: str, seed: str, n: int, of: int, fresh: bool, place: int, actions: int, minutes: float, usage_stop: float, stake: int = 1, climbed: bool = True) -> str:
    """Play run `n` to its end. Returns the outcome, "" if it was broken off."""
    s = Settings(game="balatro", player=player)
    s.state_dir.mkdir(parents=True, exist_ok=True)
    s.runs_dir.mkdir(parents=True, exist_ok=True)
    under_way = s.state_dir / "run.json"
    was = json.loads(under_way.read_text(encoding="utf-8")) if under_way.exists() else {}
    again = was.get("n") == n
    if not again:
        was = {"n": n, "seed": seed, "runs": [], "played": 0.0}
        _clear(s, fresh)
    (s.state_dir / "game.txt").write_text(about(n, of, stake, climbed), encoding="utf-8")
    game, window, save = table.deal(player, seed, place, again, stake)
    began, known = time.time(), {p.name for p in s.runs_dir.iterdir()}
    referee = Referee(save, s.runs_dir / f"game-{n:02d}.jsonl").start()
    command = [sys.executable, "main.py", "--game", "balatro", "--player", player, "run", "--model", model, "--effort", effort]
    limits = ["--usage-stop", str(usage_stop), "--actions", str(max(1, actions - _actions(s, was["runs"]))), "--minutes", str(minutes)]
    try:
        with (s.runs_dir / f"game-{n:02d}.log").open("a", encoding="utf-8") as log:
            agent = subprocess.Popen([*command, *limits], cwd=config.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
            over = 0.0
            while agent.poll() is None:
                time.sleep(0.5)
                if referee.outcome and not over:
                    over = time.time()
                    print(f"  {player} 第 {n} 局：{referee.outcome}，底注 {referee.last['ante']}，回合 {referee.last['round']}", flush=True)
                if over and time.time() - over > (AFTER if referee.outcome == "won" else 0):
                    (s.state_dir / "stop").touch()  # it writes its notes, then ends
                    over = float("inf")
    finally:
        referee.stop()
        with_picture = window.capture_full() if not window.gone else None
        table.close(game)
    was["runs"] += sorted(p.name for p in s.runs_dir.iterdir() if p.is_dir() and p.name not in known)
    was["played"] += time.time() - began
    last = _last(s, was["runs"])
    outcome = referee.outcome or ("won" if last.get("reached") and referee.last["ante"] >= 8 and referee.last["boss"] else "")
    used_up = _actions(s, was["runs"]) >= actions
    if not outcome and not used_up:
        under_way.write_text(json.dumps(was), encoding="utf-8")
        print(f"  {player} 第 {n} 局停在半路：{last['why'] or f'程序中断了（{agent.returncode}）'}。", flush=True)
        return ""
    if with_picture:
        with_picture.save(s.runs_dir / f"game-{n:02d}.png")
    result = {
        "player": player, "model": model, "effort": effort, "fresh": fresh, "n": n, "seed": seed, "outcome": outcome or "too many actions", "back": referee.back,
        "actions": _actions(s, was["runs"]), "minutes": round(was["played"] / 60, 1), "runs": was["runs"], "plan": _plan(s, was["runs"]), **{k: v for k, v in referee.last.items() if k not in ("seed", "won", "state")},
    }  # fmt: skip
    with (s.runs_dir.parent / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    under_way.unlink(missing_ok=True)
    return result["outcome"]


def about(n: int, of: int, stake: int, climbed: bool = True) -> str:
    """What the player is told of this run: what the game says of the stake to whoever begins one."""
    if stake == 1:
        return f"这是第 {n} 局，共 {of} 局。"
    more = "；".join(f"{name}：{what}" for name, what in table.STAKES[1:stake])
    why = f"这是第 {n} 局。上一局你通关了，所以这一局难度高一级：" if climbed else "这一局从较高的难度开始："
    return f"{why}赌注是{table.STAKES[stake - 1][0]}，八级里的第 {stake} 级。比白注多出来的有——{more}。"


def rung(player: str) -> int:
    """The stake of this player's next run when it climbs: one higher after every win. 0: it has lost after a win, or there is
    none higher."""
    mine = [r for r in results() if r["player"] == player]
    if not any(r["outcome"] == "won" for r in mine):
        return 1
    stake = mine[-1].get("stake", 1)
    return stake + 1 if mine[-1]["outcome"] == "won" and stake < len(table.STAKES) else 0


def _clear(s: Settings, fresh: bool) -> None:
    """What does not go on to the next run: everything, or only what was about the last one."""
    if fresh:
        shutil.rmtree(s.state_dir)
        s.state_dir.mkdir()
        return
    (s.state_dir / "handover.txt").unlink(missing_ok=True)
    if (path := s.state_dir / "journal.json").exists():
        notes = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**notes, "run": ""}, ensure_ascii=False, indent=1), encoding="utf-8")


def _steps(s: Settings, runs: list[str]):
    for run in runs:
        for line in (s.runs_dir / run / "steps.jsonl").read_text(encoding="utf-8").splitlines():
            yield json.loads(line)


def _actions(s: Settings, runs: list[str]) -> int:
    return sum(e["type"] == "call" for e in _steps(s, runs))


def _plan(s: Settings, runs: list[str]) -> dict[str, float]:
    """How much of each window of the subscription was used meanwhile, whoever used it. A window that began anew counts from 0."""
    used: dict[str, float] = {}
    for run in runs:
        was: dict[str, float] = {}
        for e in _steps(s, [run]):
            if e["type"] == "usage":
                for k, v in e["plan"].items():
                    used[k] = used.get(k, 0) + max(0, v - was.get(k, v) if v >= was.get(k, v) else v)
                    was[k] = v
    return {k: round(v, 4) for k, v in used.items()}


def _last(s: Settings, runs: list[str]) -> dict:
    """Why the last recording ended."""
    why = next((e["why"] for e in reversed(list(_steps(s, runs[-1:]))) if e["type"] == "stop"), "")
    return {"why": why, "reached": why.startswith("the goal is reached")}


def pause(s: Settings, usage_stop: float) -> float | None:
    """How long to wait before a run that was broken off goes on. None: not by itself."""
    runs = json.loads((s.state_dir / "run.json").read_text(encoding="utf-8"))["runs"][-1:]
    why, plan = _last(s, runs)["why"], next((e["plan"] for e in reversed(list(_steps(s, runs))) if e["type"] == "usage"), {})
    if any(v >= usage_stop and re.search("seven|week|month", k) for k, v in plan.items()) or why.startswith("asked") or "minutes are up" in why:
        return None
    return PAUSE if why.startswith("the plan limit") or why.startswith("plan usage") else 5.0


def done(player: str) -> int:
    """The number of this player's last run that is over. Whoever has taken up a later run has left some out."""
    return max((r["n"] for r in results() if r["player"] == player), default=0)


def results() -> list[dict]:
    path = config.PROJECT_ROOT / "runs/balatro/results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def standing() -> str:
    by: dict[str, list[dict]] = {}
    for r in results():
        if r["player"].endswith("-trial"):
            continue
        by.setdefault(r["player"], []).append(r)
    lines = ["选手 | 局数 | 胜 | 首胜 | 通关的最高赌注 | 各局赌注底注-回合 | 平均回合 | 每局动作 | 每局分钟"]
    top = lambda rs: max((r.get("stake", 1) for r in rs if r["outcome"] == "won"), default=0)  # noqa: E731
    order = lambda rs: (-top(rs), -sum(r["outcome"] == "won" for r in rs), -sum(r["round"] for r in rs) / len(rs))  # noqa: E731
    for player, rs in sorted(by.items(), key=lambda x: order(x[1])):
        won = [r["n"] for r in rs if r["outcome"] == "won"]
        each = " ".join(("✓" if r["outcome"] == "won" else "") + f"{table.STAKES[r.get('stake', 1) - 1][0][0]}{r['ante']}-{r['round']}" for r in rs)
        best = table.STAKES[top(rs) - 1][0] if top(rs) else "—"
        mean = lambda k, rs=rs: sum(r[k] for r in rs) / len(rs)  # noqa: E731
        lines.append(f"{player} | {len(rs)} | {len(won)} | {min(won, default='—')} | {best} | {each} | {mean('round'):.1f} | {mean('actions'):.0f} | {mean('minutes'):.0f}")
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="contest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("standing")
    sub.add_parser("prepare", help="let the game begin the runs of all seeds, so that nobody has to wait for it later")
    p = sub.add_parser("play")
    p.add_argument("model")
    p.add_argument("--effort", default="medium")
    p.add_argument("--games", type=int, default=len(SEEDS), help="up to this run")
    p.add_argument("--of", type=int, default=0, help="how many runs the player is told there are, if the others come later")
    p.add_argument("--fresh", action="store_true", help="nothing noted down goes on to the next run")
    p.add_argument("--climb", action="store_true", help="after a win the next run is one stake higher, until one is lost; --games: tries at the lowest stake")
    p.add_argument("--from", dest="start", type=int, default=0, metavar="N", help="with --climb: leave out the runs before run N, which is played at stake N, as by whoever has won all before it")
    p.add_argument("--until-won", action="store_true", help="no more runs after the first win")
    p.add_argument("--trial", metavar="SEED", help="not part of the contest: a run of another seed, under a name of its own")
    p.add_argument("--place", type=int, default=0, help="0, 1, 2 …: windows lie a little apart")
    p.add_argument("--actions", type=int, default=900, help="the most a run may take")
    p.add_argument("--minutes", type=float, default=0, help="for a trial: break off after this time")
    p.add_argument("--usage-stop", type=float, default=0.8)
    a = ap.parse_args()
    if a.cmd == "standing":
        print(standing())
    elif a.cmd == "prepare":
        for i, seed in enumerate(SEEDS):
            print(table.prepare(seed), flush=True)
            if 0 < i < len(table.STAKES):  # for whoever wins every time from the first run on
                print(table.prepare(seed, i + 1), flush=True)
    else:
        player, seeds = name(a.model, a.effort, "fresh" * a.fresh, "trial" * bool(a.trial)), SEEDS
        if a.trial:
            seeds = [a.trial] * a.games
            if a.trial in SEEDS:
                raise SystemExit("这个种子是正式比赛的，试玩请换一个。")
        if (config.PROJECT_ROOT / "state/balatro" / f"{player}.wait").exists() and not a.start:
            raise SystemExit(f"{player} 先不上场：等着挑战别人输掉的那一局（--from）。")
        for n in range(max(done(player) + 1, a.start), len(seeds) + 1):
            challenge = a.climb and n == a.start
            stake = n if challenge else rung(player) if a.climb else 1
            if not stake or (stake == 1 and n > a.games):
                break
            print(f"{player} 第 {n} 局开始，{table.STAKES[stake - 1][0]}", flush=True)
            s, faults, was = Settings(game="balatro", player=player), 0, 0
            while not (outcome := one(player, a.model, a.effort, seeds[n - 1], n, max(a.of, a.games), a.fresh, a.place, a.actions, a.minutes, a.usage_stop, stake, not challenge)):
                wait, now = pause(s, a.usage_stop), _actions(s, json.loads((s.state_dir / "run.json").read_text(encoding="utf-8"))["runs"])
                faults, was = 0 if now > was + 1 or wait == PAUSE else faults + 1, now
                if wait is None or faults >= FAULTS:
                    print("再运行一次就接着玩。", flush=True)
                    return
                print(f"{wait / 60:.0f} 分钟后接着玩。" if wait >= 60 else "接着玩。", flush=True)
                time.sleep(wait)
            if outcome == "won" and a.until_won:
                break


if __name__ == "__main__":
    main()
