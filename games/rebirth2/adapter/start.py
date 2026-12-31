"""Start 《重生2我独自逆袭》 so that it can be played in the background: python games/rebirth2/adapter/start.py "folder of the game"

It is played from a copy that stands beside the game and goes by a name of its own, so that its saved games and settings are its
own and yours are never touched. The files of the copy are hard links: it takes no room. It is silent, the recording hears it all
the same, and does not keep the focus."""

from __future__ import annotations

import ctypes as C
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pygetwindow as gw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from pal_llm import sound  # noqa: E402

NAME, TITLE = "重生2我独自逆袭", "重生2我独自逆甲"  # the game's own name, and the one of the copy, as in game.toml: just as long
FOLDER = "rebirth2"  # version.dll does its work only below a folder with this word in its name
DATA = f"{NAME}_Data"
NAMED = f"{DATA}/globalgamemanagers", f"{DATA}/app.info"  # the files that hold the name
LEFT_OUT = "BackUpThisFolder", "DoNotShip"  # what the game's makers have left lying about
ID = "3816120"  # at Steam


def copy(game: Path, to: Path, title: str = TITLE) -> int:
    """How many files the copy has."""
    old, new = NAME.encode(), title.encode()
    if len(old) != len(new):
        raise ValueError("the new name has to be as long as the old one")
    n = 0
    for p in game.rglob("*"):
        rel = p.relative_to(game)
        if not p.is_file() or any(x in rel.parts[0] for x in LEFT_OUT):
            continue
        (to / rel).parent.mkdir(parents=True, exist_ok=True)
        if rel.as_posix() in NAMED:
            b = p.read_bytes()
            if b.count(old) != 1:
                raise SystemExit(f"{rel} 和我们用的不是同一个版本，分身做不了。")
            (to / rel).write_bytes(b.replace(old, new))
        else:
            os.link(p, to / rel)
        n += 1
    (to / "steam_appid.txt").write_text(ID)
    return n


def make(game: Path, to: Path, title: str = TITLE) -> None:
    """All of the copy or nothing."""
    half = to.with_name(to.name + "_half")
    if half.exists():
        shutil.rmtree(half)  # only links and our own files: the game itself stays
    try:
        n = copy(game, half, title)
    except BaseException:
        shutil.rmtree(half, ignore_errors=True)
        raise
    half.rename(to)
    print(f"做好了分身：{to}，{n} 个文件，不另占地方。")


def windows(title: str) -> list:
    return [w for w in gw.getAllWindows() if w.title.startswith(title)]


def main(game: Path, title: str = TITLE, folder: str = FOLDER, seconds: float = 25) -> int:
    u = C.windll.user32
    C.windll.shcore.SetProcessDpiAwareness(2)
    if not (game / DATA).is_dir():
        raise SystemExit(f"{game} 里没有 {DATA}：请写游戏所在的文件夹。")
    if windows(title):
        raise SystemExit("分身已经开着。")
    dll = HERE / "version.dll"
    if not dll.exists():
        raise SystemExit("还没有 version.dll：先运行这个文件夹里的 build.bat。")
    to = game.with_name(folder)
    if not to.exists():
        make(game, to, title)
    shutil.copy2(dll, to / dll.name)

    front = u.GetForegroundWindow()
    size = ["-screen-fullscreen", "0", "-screen-width", "1920", "-screen-height", "1080"]
    p = subprocess.Popen([str(to / f"{NAME}.exe"), *size], cwd=to, creationflags=0x8 | 0x200)
    sound.com_here()
    end = time.monotonic() + seconds
    while time.monotonic() < end and p.poll() is None:
        for x in sound.sliders(p.pid):
            sound.move(x, sound.SILENT, False)
        if front and any(w._hWnd == u.GetForegroundWindow() for w in windows(title)):
            u.SetForegroundWindow(front)
        time.sleep(0.05)
    if p.poll() is not None or not windows(title):
        raise SystemExit("没有看到游戏的窗口。Steam 开着吗？")
    return p.pid


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print("开好了，进程号", main(Path(sys.argv[1])))
