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
  uv run pal-llm new my_game --name 某游戏 --window "Some Game"   # a game the program has never seen
  uv run pal-llm --game my_game season   # … and play it
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from . import games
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
    from .screen import GameWindow

    info = games.load(s.game)
    kind = info.kit()
    kit = kind(GameWindow(s.window_title or info.window, kind.native, info.input), info, s.state_dir)
    out = s.runs_dir / "snaps" / f"{time.strftime('%Y%m%d-%H%M%S')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    kit.picture().save(out)
    print(kit.opening())
    print(f"Saved {out}")


def cmd_new(a, s: Settings) -> None:
    info = games.create(a.id, a.name, a.window, a.goal, a.start, a.input)
    print(f"登记好了：{info.folder}\n先打开游戏，再运行：uv run pal-llm --game {info.id} check")


def cmd_backup(a, s: Settings) -> None:
    """A copy of the player's own saved games, before anybody else plays."""
    folder = Path(os.path.expandvars(games.load(s.game).saves))
    if not str(folder) or not folder.is_dir():
        raise SystemExit(f"games/{s.game}/game.toml 里的 saves 没有写，或者不是一个文件夹：{folder}")
    to = PROJECT_ROOT / "workshop" / "saves" / s.game / time.strftime("%Y%m%d-%H%M%S")
    shutil.copytree(folder, to)
    print(f"存档已复制到 {to}")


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
    season(s, PROJECT_ROOT, a.hours, a.minutes, ["--game", s.game, *(["--window", s.window_title] if s.window_title else [])], same)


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
    argv = sys.argv[1:] if argv is None else argv
    which = argparse.ArgumentParser(add_help=False)
    which.add_argument("--game", default=Settings().game, metavar="GAME", help=f"one of: {', '.join(games.known())}")
    s = Settings(game=which.parse_known_args(argv)[0].game)
    ap = argparse.ArgumentParser(prog="pal-llm", description="Claude plays computer games by looking at the screen", parents=[which])
    efforts = ["low", "medium", "high", "xhigh", "max"]
    ap.add_argument("--window", dest="window_title", default=s.window_title, help="window title prefix, if not the one in game.toml")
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
    p.add_argument("--kind", choices=["broken", "wish", "build"], default="broken")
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

    p = sub.add_parser("new", help="a folder in games/ for a game the program has never seen")
    p.add_argument("id", help="short name of its folder: small letters, digits, _")
    p.add_argument("--name", required=True, help="what the game is called")
    p.add_argument("--window", dest="window", required=True, help="how the title of its window begins")
    p.add_argument("--goal", default="通关")
    p.add_argument("--start", default="", help="how to begin a new game, if there is anything to be careful about")
    p.add_argument("--input", choices=["background", "borrow", "front"], default="background", help="how keys and mouse reach the game, see controls.py")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("backup", help="copy the game's saves (game.toml: saves) before a run")
    p.set_defaults(func=cmd_backup)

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
