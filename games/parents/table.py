"""The table the players of 中国式家长 (Chinese Parents) sit at. Nothing in here is told to them.

Everybody gets the same: a window of the same size and the same newborn child, saved before the first lesson. There are several
places. At place 0 the installed game is played: its folder of saved games is lent to the player and is put back afterwards, so
those of whoever owns the game are never touched. The game keeps its files in one place for the whole PC, found by its name, so
each further place has a copy of the game that goes by another name. The copy takes no room: its files are the installed ones
(hard links), but for the two that hold the name. The cursor is shared, see pal_llm/controls.py.

    state/parents/_start/Save/       the newborn child, made once by hand, see README.md
    state/parents/_files/<player>/   the saved games of this player
    state/parents/_files/_owner/     those of the owner, while a player sits at place 0
    state/parents/_games/<place>/    the copies of the game"""

from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import hashlib
import os
import shutil
import subprocess
import time
import winreg
from pathlib import Path

import numpy as np

from games.balatro.table import _screen, fix_size
from pal_llm import config, sound
from pal_llm.controls import Hands
from pal_llm.screen import GameWindow, SingleInstance

STEAM_ID = "736190"
NAME = "chineseparentsgame"
FILES = Path(os.environ["USERPROFILE"]) / "AppData/LocalLow/moyuwan"
PREFS = r"Software\moyuwan"
NAMED = "game_Data/globalgamemanagers", "game_Data/app.info"  # the files that hold the name, once each
# in a window, 1920 x 1080, in Chinese; the numbers belong to the names, Unity makes them
OURS = {"Resolution_Window_h2447894456": 1, "Resolution_Index_h2702613802": 0, "Screenmanager Fullscreen mode_h3630240806": 3, "LOCAL_LANGU_INDEX_h551679623": 1}
THEIRS = {"Resolution_Window_h2447894456": 0, "Screenmanager Fullscreen mode_h3630240806": 1}  # as the game has it from the start
MENU = {"start": (180, 296), "first": (640, 243), "go": (745, 503), "lessons": (740, 471)}  # in a picture of 1280 x 720
OPENING = 30.0  # s the game may take until its title is there

_u = C.windll.user32


def called(place: int) -> str:
    """The name of the game at this place: always of the same length, as the files demand."""
    return NAME if not place else f"{NAME[:-1]}{place}"


def saves_at(place: int) -> Path:
    return FILES / called(place) / "Save"


def folder() -> Path:
    return config.PROJECT_ROOT / "state/parents"


def game_folder() -> Path:
    """Where Steam has installed the game."""
    import re

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
        steam = Path(winreg.QueryValueEx(key, "SteamPath")[0])
    for path in re.findall(r'"path"\s+"(.+?)"', (steam / "steamapps/libraryfolders.vdf").read_text(encoding="utf-8")):
        found = Path(path.replace("\\\\", "\\")) / "steamapps/common/ChineseParent"
        if (found / "game.exe").exists():
            return found
    raise SystemExit("没有找到中国式家长：Steam 里装了吗？")


def game_at(place: int) -> Path:
    """The game to be started for this place. A copy is made when there is none yet, or when Steam has brought a new version."""
    game = game_folder()
    if not place:
        return game
    copy, version = folder() / "_games" / str(place), hashlib.sha256((game / NAMED[0]).read_bytes()).hexdigest()
    made = copy / "made_from.txt"
    if made.exists() and made.read_text() == version:
        return copy
    shutil.rmtree(copy, ignore_errors=True)
    for path in (p for p in game.rglob("*") if p.is_file()):
        to = copy / path.relative_to(game)
        to.parent.mkdir(parents=True, exist_ok=True)
        if path.relative_to(game).as_posix() in NAMED:
            b = path.read_bytes()
            if b.count(NAME.encode()) != 1:
                raise SystemExit(f"{path} 里的名字和以前不一样，分身的办法要重新核对，见 games/parents/table.py。")
            to.write_bytes(b.replace(NAME.encode(), called(place).encode()))
        else:
            os.link(path, to)
    made.write_text(version)
    return copy


# --- saved games ------------------------------------------------------------------------------
def lend(player: str, again: bool, saves: Path | None = None, place: int = 0) -> None:
    """Put this player's saved games where the game looks for them. `again`: as the player has left them; else a newborn child."""
    saves, files = saves or saves_at(place), folder() / "_files"
    give_back(saves, place)
    mine = files / player
    if not (again and mine.exists()):
        shutil.rmtree(mine, ignore_errors=True)
        shutil.copytree(folder() / "_start/Save", mine)
    if saves.exists():
        shutil.move(saves, files / _mark("_owner", place))
    saves.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(mine, saves)
    (files / _mark("_sits_here.txt", place)).write_text(player, encoding="utf-8")  # from here on what lies there is the player's


def _mark(name: str, place: int) -> str:
    return f"{name}-{place}" if place else name


def give_back(saves: Path | None = None, place: int = 0) -> None:
    """Keep what the player has saved, and put the owner's back. Also after a run that was cut off: nothing is lost."""
    saves, files = saves or saves_at(place), folder() / "_files"
    files.mkdir(parents=True, exist_ok=True)
    sits, owner = files / _mark("_sits_here.txt", place), files / _mark("_owner", place)
    if sits.exists():
        mine, fresh = files / sits.read_text(encoding="utf-8"), files / _mark("_new", place)
        if saves.exists() and any(saves.iterdir()):
            shutil.rmtree(fresh, ignore_errors=True)
            shutil.copytree(saves, fresh)
            shutil.rmtree(mine, ignore_errors=True)
            fresh.rename(mine)
        shutil.rmtree(saves, ignore_errors=True)
        sits.unlink()
    if owner.exists():
        if saves.exists():
            raise SystemExit(f"{saves} 和 {owner} 都在，不知道哪个是你的存档，请先看一看。")
        shutil.move(owner, saves)


# --- the window -------------------------------------------------------------------------------
def _prefs(values: dict[str, int], place: int = 0) -> None:
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"{PREFS}\{called(place)}") as key:
        for name, v in values.items():
            winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, v)


def _windows(pid: int) -> list[int]:
    out = []

    @C.WINFUNCTYPE(C.c_bool, C.c_void_p, C.c_void_p)
    def each(h, _):
        q, name = W.DWORD(), C.create_unicode_buffer(64)
        _u.GetWindowThreadProcessId(C.c_void_p(h), C.byref(q))
        _u.GetClassNameW(C.c_void_p(h), name, 64)
        if q.value == pid and name.value == "UnityWndClass" and _u.IsWindowVisible(C.c_void_p(h)):
            out.append(h)
        return True

    _u.EnumWindows(each, 0)
    return out


def launch(title: str, place: int = 0) -> tuple[subprocess.Popen, GameWindow]:
    """The game in a window with this title, on the screen furthest to the right, without the focus and not to be heard."""
    game, front = game_at(place), _u.GetForegroundWindow()
    _prefs(OURS, place)
    shown = subprocess.STARTUPINFO()
    shown.dwFlags, shown.wShowWindow = 1, 4  # shown, but not made the active one
    env = {**os.environ, "SteamAppId": STEAM_ID, "SteamGameId": STEAM_ID}
    p = subprocess.Popen([str(game / "game.exe")], cwd=game, env=env, startupinfo=shown, creationflags=0x8 | 0x200 | 0x01000000)  # it outlives us
    sound.com_here()
    (x, y), hwnd, since, woken, quiet, end = _screen(), 0, time.time(), 0.0, False, time.time() + OPENING
    x, y = x + 60 + 50 * place, y + 40 + 45 * place
    while time.time() < end and (not hwnd or not quiet or time.time() - since < 6):  # it sets its size anew after a while
        if p.poll() is not None:
            raise SystemExit("中国式家长自己关掉了。Steam 开着、登录着吗？")
        for h in _windows(p.pid):
            if h != hwnd:
                hwnd, since = h, time.time()
            r = W.RECT()
            _u.GetWindowRect(C.c_void_p(h), C.byref(r))
            if (r.left, r.top) != (x, y):
                _u.SetWindowPos(C.c_void_p(h), 0, x, y, 0, 0, 0x1 | 0x4 | 0x10)
            fix_size(h)
            if _u.GetForegroundWindow() == h and front:
                _u.SetForegroundWindow(C.c_void_p(front))
            if time.time() - woken > 1:  # it does not go on loading unless it takes itself for the active window
                Hands(h).wake()
                woken = time.time()
        for slider in sound.sliders(p.pid):
            sound.move(slider, sound.SILENT, False)
            quiet = True
        time.sleep(0.05)
    if not hwnd:
        raise SystemExit("中国式家长的窗口没有出来。")
    _u.SetWindowTextW(C.c_void_p(hwnd), title)
    time.sleep(0.3)
    return p, GameWindow(title, method="borrow")


def close(p: subprocess.Popen, place: int = 0) -> None:
    p.terminate()
    p.wait(10)
    time.sleep(0.5)  # for its files to be let go
    give_back(place=place)
    if not place:
        _prefs(THEIRS)


def _bright(w: GameWindow, x: int, y: int) -> float:
    f = w.capture()
    k = f.shape[1] / 1280
    a, b = round(y * k), round(x * k)
    return float(f[a - 4 : a + 4, b - 50 : b + 50].max())


def _until(w: GameWindow, there, why: str, seconds: float = OPENING) -> None:
    end = time.time() + seconds
    while not there():
        if time.time() > end:
            w.capture_full().save(folder() / "last.png")
            raise RuntimeError(why)
        time.sleep(0.3)


def _click(w: GameWindow, what: str, wait: float = 1.2) -> None:
    """Until something comes of it: a click may be lost while the user moves the mouse."""
    before = w.capture().astype(int)
    k = before.shape[1] / 1280
    for _ in range(4):
        w.click(MENU[what][0] * k, MENU[what][1] * k)
        time.sleep(wait)
        if (np.abs(w.capture() - before) > 12).mean() > 0.1:
            return
    raise RuntimeError(f"按钮点了没有反应：{what}")


def sit(player: str, again: bool = False, place: int = 0) -> tuple[subprocess.Popen, GameWindow, SingleInstance]:
    """This player's window with the child in it. `again`: as the game saved it at the end of the last turn. Returns the game,
    the window, and the seat, which is taken as long as somebody holds on to it."""
    seat = SingleInstance("pal_llm_parents_table" + (f"_{place}" if place else ""))
    lend(player, again, place=place)
    try:
        p, w = launch(f"中国式家长 · {player}", place)
    except BaseException:
        give_back(place=place)
        raise
    try:
        _until(w, lambda: _bright(w, *MENU["start"]) > 200, "标题画面没有出来。")
        time.sleep(1.5)
        _click(w, "start")
        _click(w, "first")
        _click(w, "go", 6)
        if not again:  # the game asks whether to leave out its lessons; everybody gets them
            _click(w, "lessons", 3)
    except BaseException:
        close(p, place)
        raise
    return p, w, seat
