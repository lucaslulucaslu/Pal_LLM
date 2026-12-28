"""A second copy of the recordings, on another drive (PAL_RECORDINGS in .env), such as one in the network.

A run always records onto this PC: a network that drops out would break the recording. When it is over, a program of its own
copies what is not there yet, so the next run need not wait, and what could not be copied is caught up on the next time.
Nothing is ever deleted, neither here nor there: the engineer needs the recordings on this PC."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from .config import PROJECT_ROOT, Settings


def finished(runs: Path, upto: str = "") -> list[Path]:
    """Folders with a recording, oldest first. `upto`: the last one to take; a later one may still be going on."""
    return [d for d in sorted(p.parent for p in runs.glob("*/game.mkv")) if not upto or d.name <= upto]


def _same(a: Path, b: Path) -> bool:
    if not b.exists():
        return False
    x, y = a.stat(), b.stat()
    return x.st_size == y.st_size and abs(x.st_mtime - y.st_mtime) <= 2  # some drives only count in steps of 2 s


def copy_run(run: Path, to: Path) -> int:
    """Copy what is missing or different. Returns how many files that were."""
    n = 0
    for file in sorted(p for p in run.rglob("*") if p.is_file()):
        there = to / file.relative_to(run)
        if _same(file, there):
            continue
        there.parent.mkdir(parents=True, exist_ok=True)
        part = there.with_name(there.name + ".part")  # half a file never has the name of a whole one
        shutil.copy2(file, part)
        if part.stat().st_size != file.stat().st_size:
            raise OSError(f"{part}: 没有复制完整")
        os.replace(part, there)
        n += 1
    return n


@contextmanager
def _one_at_a_time():
    """Windows gives it back when the program that has it dies."""
    k = ctypes.WinDLL("kernel32")
    k.CreateMutexW.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k.CreateMutexW(None, False, "pal_llm_archive"))
    k.WaitForSingleObject(h, 0xFFFFFFFF)
    try:
        yield
    finally:
        k.ReleaseMutex(h)
        k.CloseHandle(h)


def archive(s: Settings, upto: str = "", say: Callable[[str], None] = print) -> bool:
    """Copy all finished recordings of this game. Returns whether all of them are there now."""
    base = Path(s.recordings)
    if not base.is_dir():  # not made here: a drive that is away must not turn into a folder on this PC
        say(f"✗ 找不到存录像的文件夹：{base}。录像还在 {s.runs_dir}，下次再复制。")
        return False
    well = True
    with _one_at_a_time():
        for run in finished(s.runs_dir, upto):
            to = base / s.game / s.player / run.name
            try:
                if n := copy_run(run, to):
                    say(f"✓ {run.name}：复制了 {n} 个文件到 {to}")
            except OSError as e:
                well = False
                say(f"✗ {run.name} 没有复制完，下次再接着来：{e}")
    return well


def start(s: Settings, upto: str) -> None:
    """Copy in the background, after a run. What it says goes into archive.log, next to the recordings."""
    if not s.recordings:
        return
    who = ["--game", s.game, *(["--player", s.player] if s.player else [])]
    try:
        with (s.runs_dir / "archive.log").open("a", encoding="utf-8") as log:
            subprocess.Popen(
                [sys.executable, "-X", "utf8", str(PROJECT_ROOT / "main.py"), *who, "archive", "--upto", upto],
                cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            )  # fmt: skip
        print(f"录像正在后台复制到 {s.recordings}", flush=True)
    except OSError as e:  # the run itself went well
        print(f"!! 录像没能开始复制：{e}", flush=True)
