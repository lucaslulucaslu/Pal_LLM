"""Command line.

  uv run pal-llm check                   # is everything there that a run needs?
  uv run pal-llm run                     # play on the Claude subscription until 80% of a plan window is used
  uv run pal-llm run --minutes 20        # … for 20 minutes
  uv run pal-llm stop                    # end the current run properly (the model writes its handover first)
  uv run pal-llm video                   # make a video of the latest run
  uv run pal-llm engineer                # an engineer model works through what the player has reported about its tools
  uv run pal-llm season --hours 8        # play for hours while the engineer looks after the tools
  uv run pal-llm dark                    # monitors off, game and recording go on
  uv run pal-llm snap                    # save what the model would see now
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import PROJECT_ROOT, Settings


def cmd_check(a, s: Settings) -> None:
    from .check import check

    sys.exit(0 if check(s) else 1)


def cmd_run(a, s: Settings) -> None:
    from . import agent

    agent.run(s)


def cmd_stop(a, s: Settings) -> None:
    (s.state_dir / "stop").touch()
    print("已通知正在运行的那一局：做完手上的动作、写好交接就停。")


def cmd_snap(a, s: Settings) -> None:
    from .game import Game
    from .screen import GameWindow
    from .world import World

    g = Game(GameWindow(s.window_title), World(s.state_dir / "areas"))
    out = s.runs_dir / "snaps" / f"{time.strftime('%Y%m%d-%H%M%S')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    g.picture().save(out)
    print(g.world.describe())
    print(f"Saved {out}")


def cmd_dark(a, s: Settings) -> None:
    from .monitors import dark

    dark(s.state_dir / "dark.log")


def cmd_engineer(a, s: Settings) -> None:
    from engineer.agent import hand_over, work

    from .problems import Problems

    problems = Problems(s.state_dir / "problems.jsonl")
    if a.note:
        problems.add(a.kind, a.note, run=a.run or max((p.parent.name for p in s.runs_dir.glob("*/game.mkv")), default=""), t=a.at, n=0)
    if not problems.open():
        print("没有要处理的留言。")
        return
    hand_over(*work(s, PROJECT_ROOT, problems.open(), a.minutes, problems.closed()), problems)


def cmd_season(a, s: Settings) -> None:
    from engineer.season import season

    same = ["--auth", s.auth, "--model", s.model, "--effort", s.effort, "--usage-stop", str(s.usage_stop)]
    season(s, PROJECT_ROOT, a.hours, a.minutes, ["--window", s.window_title], same)


def cmd_video(a, s: Settings) -> None:
    from .video import render

    folders = a.runs or [max(p.parent for p in s.runs_dir.glob("*/game.mkv"))]
    first, _, last = (a.steps or "1-").partition("-")
    out = a.out or folders[-1] / "video.mp4"
    began = time.time()
    seconds = render(folders, out, int(first or 1), int(last or 10**9))
    print(f"{out}  ({seconds / 60:.1f} 分钟，生成用了 {(time.time() - began) / 60:.1f} 分钟)")


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    s = Settings()
    ap = argparse.ArgumentParser(prog="pal-llm", description="Vision-only Claude agent for 仙剑奇侠传")
    efforts = ["low", "medium", "high", "xhigh", "max"]
    ap.add_argument("--window", dest="window_title", default=s.window_title, help="window title prefix")
    sub = ap.add_subparsers(dest="cmd", required=True)

    claude = argparse.ArgumentParser(add_help=False)  # options of every command that talks to the model
    claude.add_argument("--auth", choices=["subscription", "api"], default=s.auth)
    claude.add_argument("--model", default=s.model)
    claude.add_argument("--usage-stop", type=float, default=s.usage_stop, help="stop at this share of a plan window (0-1)")

    p = sub.add_parser("check", parents=[claude], help="is everything there that a run needs?")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("run", parents=[claude], help="play the game")
    p.add_argument("--effort", choices=efforts, default=s.effort)
    p.add_argument("--actions", dest="max_actions", type=int, default=0, help="stop after this many actions")
    p.add_argument("--minutes", dest="max_minutes", type=float, default=0.0, help="stop after this many minutes")
    p.add_argument("--session-actions", type=int, default=s.session_actions, help="actions per conversation")
    p.add_argument("--no-record", dest="record", action="store_false", help="do not keep video material")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("stop", help="end the current run after the action in progress")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("engineer", parents=[claude], help="let the engineer work through what the player has reported")
    p.add_argument("--effort", dest="engineer_effort", choices=efforts, default=s.engineer_effort)
    p.add_argument("--note", help="report something yourself first")
    p.add_argument("--kind", choices=["broken", "wish"], default="broken")
    p.add_argument("--run", help="the recording it is about (default: the latest)")
    p.add_argument("--at", type=float, default=0, help="second in that recording")
    p.add_argument("--minutes", type=float, default=60, help="how long the engineer may work")
    p.set_defaults(func=cmd_engineer)

    p = sub.add_parser("season", parents=[claude], help="play for hours while the engineer looks after the tools")
    p.add_argument("--effort", choices=efforts, default=s.effort, help="of the player")
    p.add_argument("--engineer-effort", choices=efforts, default=s.engineer_effort)
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--minutes", type=float, default=60, help="length of one stretch of play")
    p.set_defaults(func=cmd_season)

    p = sub.add_parser("snap", help="save the picture the model would see")
    p.set_defaults(func=cmd_snap)

    p = sub.add_parser("video", help="make a video from recorded runs")
    p.add_argument("runs", nargs="*", type=Path, help="run folders in order (default: the latest)")
    p.add_argument("--out", type=Path)
    p.add_argument("--steps", help="only these actions of each run, e.g. 10-30")
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("dark", help="switch the monitors off until the mouse or keyboard is touched")
    p.set_defaults(func=cmd_dark)

    a = ap.parse_args(argv)
    for k, v in vars(a).items():
        if hasattr(s, k):
            setattr(s, k, v)
    a.func(a, s)


if __name__ == "__main__":
    main()
