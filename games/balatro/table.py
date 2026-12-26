"""The table the players of 小丑牌 (Balatro) sit at. Nothing in here is told to them.

Everybody gets the same: a window of the same size, a profile in which everything is unlocked and nothing has been played yet,
and the same run, begun by the game itself from a seed and saved before the first choice. Each player has a folder for the
game's files, so several can play side by side, and the saves of whoever owns the game are never touched.

    state/balatro/_start/            the profile, and one saved run for each seed: made once by `prepare`
    state/balatro/_files/<player>/   what the game of this player reads and writes"""

from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import hashlib
import os
import re
import shutil
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

from pal_llm import config, sound
from pal_llm.screen import GameWindow

STEAM_ID = "2379780"
SETTINGS = {
    "language": "zh_CN", "profile": 1, "tutorial_complete": True, "GAMESPEED": 4, "crashreports": False,
    "screenshake": 0, "reduced_motion": True,  # nothing moves by itself, so a picture that stands still is a game that waits
    "SOUND": {"volume": 50, "music_volume": 100, "game_sounds_volume": 100},
    "GRAPHICS": {"texture_scaling": 2, "crt": 0, "shadows": "On", "bloom": 1},
    "WINDOW": {"vsync": 1, "screenmode": "Windowed", "selected_display": 1, "display_names": {1: "1"}, "DISPLAYS": {1: {"screen_res": {"w": 1920, "h": 1080}}}},
}  # fmt: skip
INSIDE = 1920, 1080  # px of every window
EDGES = 0x40000 | 0x10000  # WS_THICKFRAME, WS_MAXIMIZEBOX
MENU = {"play": (372, 620), "profile": (146, 640), "unlock": (810, 455), "seeded": (454, 554), "seed": (608, 498), "begin": (636, 553), "stake": (866, 411)}  # in a picture of 1280 x 720
# the stakes, from the easiest to the hardest, in the words the game has for them; each also has what the ones before it have
STAKES = (
    ("白注", "基础难度"), ("红注", "小盲注没有奖励金"), ("绿注", "底注提升时，过关需求分数的增速更快"), ("黑注", "商店可能会出现永恒小丑牌（无法卖出或摧毁）"),
    ("蓝注", "弃牌次数-1"), ("紫注", "底注提升时，过关需求分数的增速更快"), ("橙注", "商店可能会出现易腐小丑牌（经过5回合后被削弱）"), ("金注", "商店可能会出现租用小丑牌（售价为$1，每回合花费$3）"),
)  # fmt: skip
OPENING = 12.0  # s the game may take until its window is there

# SDL, on hearing that the cursor has left the window, looks up where the real one is and puts the game's cursor there. It
# hears that after every message of ours. In our copy of the library this one jump is always taken, so the cursor stays where
# we put it, and the user's own mouse is left alone. SDL loads the copy by itself when SDL_DYNAMIC_API names it.
SDL = "5ed623e3c310cf522645cb6588f30404e6ba6cdaf6219095a827a28d576603eb"  # SHA-256 of the SDL 2.28.5 that comes with the game
JUMP, WAS, NOW = 0xE7D28, b"\x75\x6e", b"\xeb\x6e"  # jne → jmp

_u = C.windll.user32


# --- the game's files -----------------------------------------------------------------------
def game_folder() -> Path:
    """Where Steam has installed the game."""
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
        steam = Path(winreg.QueryValueEx(key, "SteamPath")[0])
    for path in re.findall(r'"path"\s+"(.+?)"', (steam / "steamapps/libraryfolders.vdf").read_text(encoding="utf-8")):
        folder = Path(path.replace("\\\\", "\\")) / "steamapps/common/Balatro"
        if (folder / "Balatro.exe").exists():
            return folder
    raise SystemExit("没有找到小丑牌：Steam 里装了 Balatro 吗？")


def our_sdl(game: Path, to: Path) -> Path:
    b = bytearray((game / "SDL2.dll").read_bytes())
    if hashlib.sha256(b).hexdigest() != SDL or b[JUMP : JUMP + 2] != WAS:
        raise SystemExit("小丑牌带的 SDL2.dll 换了版本，后台鼠标的办法要重新核对，见 games/balatro/table.py。")
    b[JUMP : JUMP + 2] = NOW
    if not to.exists() or to.read_bytes() != b:
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(b)
    return to


def packed(text: str) -> bytes:
    c = zlib.compressobj(1, zlib.DEFLATED, -15)
    return c.compress(text.encode()) + c.flush()


def lua(v) -> str:
    if isinstance(v, dict):
        return "{" + "".join(f"[{lua(k)}]={lua(x)}," for k, x in v.items()) + "}"
    return {True: "true", False: "false"}[v] if isinstance(v, bool) else f'"{v}"' if isinstance(v, str) else repr(v)


def start_folder() -> Path:
    return config.PROJECT_ROOT / "state/balatro/_start"


# --- the window -----------------------------------------------------------------------------
def _windows(pid: int) -> list[int]:
    out = []

    @C.WINFUNCTYPE(C.c_bool, C.c_void_p, C.c_void_p)
    def each(h, _):
        q, name = W.DWORD(), C.create_unicode_buffer(64)
        _u.GetWindowThreadProcessId(C.c_void_p(h), C.byref(q))
        _u.GetClassNameW(C.c_void_p(h), name, 64)
        if q.value == pid and name.value == "SDL_app" and _u.IsWindowVisible(C.c_void_p(h)):
            out.append(h)
        return True

    _u.EnumWindows(each, 0)
    return out


def _screen() -> tuple[int, int]:
    """The corner of the screen furthest to the right, so that the user's main one stays free."""
    corners = []

    @C.WINFUNCTYPE(C.c_bool, C.c_void_p, C.c_void_p, C.POINTER(W.RECT), C.c_void_p)
    def each(_, __, r, ___):
        corners.append((r[0].left, r[0].top))
        return True

    _u.EnumDisplayMonitors(None, None, each, 0)
    return max(corners)


def launch(files: Path, title: str, place: int = 0) -> tuple[subprocess.Popen, GameWindow]:
    """The game with this folder for its files, in a window with this title that never takes the focus, and not to be heard.
    `place`: windows of several players lie a little apart."""
    game, front = game_folder(), _u.GetForegroundWindow()
    env = {
        **os.environ, "APPDATA": str(files), "SteamAppId": STEAM_ID, "SteamGameId": STEAM_ID, "SDL_DYNAMIC_API": str(our_sdl(game, start_folder() / "SDL2.dll")),
        "SDL_WINDOW_NO_ACTIVATION_WHEN_SHOWN": "1", "SDL_WINDOWS_DPI_AWARENESS": "permonitorv2",
        "SDL_MOUSE_AUTO_CAPTURE": "0",  # else, while its window is the one in front, a click takes the real cursor in, and is lost
    }  # fmt: skip
    p = subprocess.Popen([str(game / "Balatro.exe")], cwd=game, env=env, creationflags=0x8 | 0x200 | 0x01000000)  # it outlives us
    sound.com_here()
    x, y = _screen()
    x, y, known, since, quiet = x + 60 + 50 * place, y + 40 + 45 * place, 0, time.time(), False
    end = time.time() + OPENING
    while time.time() < end and (time.time() - since < 2 or not known or not quiet):  # it opens a second window in place of the first
        if p.poll() is not None:
            raise SystemExit("小丑牌自己关掉了。Steam 开着、登录着吗？")
        for h in _windows(p.pid):
            if h != known:
                known, since = h, time.time()
                _u.SetWindowPos(C.c_void_p(h), 0, x, y, 0, 0, 0x1 | 0x4 | 0x10)
            if _u.GetForegroundWindow() == h and front:
                _u.SetForegroundWindow(C.c_void_p(front))
        for slider in sound.sliders(p.pid):
            sound.move(slider, sound.SILENT, False)
            quiet = True
        time.sleep(0.05)
    if not known:
        raise SystemExit("小丑牌的窗口没有出来。")
    fix_size(known)
    _u.SetWindowTextW(C.c_void_p(known), title)
    time.sleep(0.5)
    return p, GameWindow(title)


def fix_size(hwnd: int) -> bool:
    """Give the window its size, and take away the edges and the button to change it: dragged against the edge of the screen it
    would fill half of it, with everything in another place for the player. Returns whether there was anything to do."""
    h, outer, inner = C.c_void_p(hwnd), W.RECT(), W.RECT()
    _u.GetClientRect(h, C.byref(inner))
    style = _u.GetWindowLongW(h, -16)
    if (inner.right, inner.bottom) == INSIDE and not style & EDGES:
        return False
    if _u.IsZoomed(h):
        _u.ShowWindow(h, 4)  # as it was before, without the focus
    _u.SetWindowLongW(h, -16, style & ~EDGES)
    _u.SetWindowPos(h, 0, 0, 0, 0, 0, 0x1 | 0x2 | 0x4 | 0x10 | 0x20)  # only the frame has changed
    _u.GetWindowRect(h, C.byref(outer))
    _u.GetClientRect(h, C.byref(inner))
    _u.SetWindowPos(h, 0, 0, 0, INSIDE[0] + outer.right - outer.left - inner.right, INSIDE[1] + outer.bottom - outer.top - inner.bottom, 0x2 | 0x4 | 0x10)
    return True


def close(p: subprocess.Popen) -> None:
    p.terminate()
    p.wait(10)


def _click(w: GameWindow, what: str | tuple[int, int], wait: float = 1.0) -> None:
    x, y = MENU[what] if isinstance(what, str) else what
    k = w.capture().shape[1] / 1280
    w.click(x * k, y * k)
    time.sleep(wait)


def _until(what, seconds: float, why: str) -> None:
    end = time.time() + seconds
    while not what():
        if time.time() > end:
            raise RuntimeError(why)
        time.sleep(0.1)


def _menu(w: GameWindow) -> None:
    """Wait for the title screen: the blue button to play is there, bright, and nothing is moving any more."""

    def there() -> bool:
        f = w.capture()
        x, y = (round(v * f.shape[1] / 1280) for v in (290, 652))
        return tuple(f[y, x] // 16) == (0, 9, 15) and bool((np.abs(f.astype(int) - before) > 8).mean() < 0.0005)

    for _ in range(100):
        if _ % 20 == 0:  # the user's mouse may happen to lie on the button, which is darker then
            k = w.capture().shape[1] / 1280
            w.point(640 * k, 12 * k, 0.1)
        before = w.capture()
        time.sleep(0.15)
        if there():
            time.sleep(0.5)
            return
        w.tap("esc") if _ == 6 else None  # the title comes flying in; any key ends that
    raise RuntimeError("标题画面没有出来。")


# --- the same start for everybody -------------------------------------------------------------
def prepare(seed: str, stake: int = 1) -> Path:
    """The profile and the run of this seed at this stake (1 to 8), once and for all. Returns the saved run."""
    from .referee import read

    base = start_folder()
    run = base / "runs" / (f"{seed}.jkr" if stake == 1 else f"{seed}-{stake}.jkr")
    if run.exists():
        return run
    files = base / f"work-{os.getpid()}"  # two contests may be at this at the same time
    shutil.rmtree(files, ignore_errors=True)
    mine = files / "Balatro"
    (mine / "1").mkdir(parents=True)
    (mine / "settings.jkr").write_bytes(packed("return " + lua(SETTINGS)))
    ready = (base / "profile/profile.jkr").exists()
    if ready:
        shutil.copytree(base / "profile", mine / "1", dirs_exist_ok=True)
    p, w = launch(files, f"Balatro · _start {os.getpid()}")
    try:
        _menu(w)
        if not ready:
            _click(w, "profile")
            _click(w, "unlock")  # asks whether one is sure
            _click(w, "unlock", 2)
            if b'["all_unlocked"]=true' not in zlib.decompress((mine / "1/profile.jkr").read_bytes(), -15):
                raise RuntimeError("解锁全部没有成功。")
            shutil.copytree(mine / "1", base / "profile")
            w.tap("esc")
            time.sleep(1)
        _click(w, "play")
        _click(w, "seeded")
        for _ in range(stake - 1):
            _click(w, "stake", 0.6)
        _click(w, "seed", 0.4)
        for c in seed.lower():
            w.tap(c)
        time.sleep(0.4)
        w.tap("enter")
        time.sleep(0.4)
        _click(w, "begin")
        save = mine / "1/save.jkr"
        _until(save.exists, 10, "这一局没有开始。")
        time.sleep(1.5)
        now = read(save)
        if (got := (now["seed"], now["stake"])) != (seed, stake):
            raise RuntimeError(f"种子或赌注没有选对：要的是 {seed}、{stake}，游戏里是 {got}。")
        run.parent.mkdir(exist_ok=True)
        shutil.copy(save, run)
    finally:
        w.capture_full().save(base / "last.png")
        close(p)
        shutil.rmtree(files, ignore_errors=True)
    return run


def deal(player: str, seed: str, place: int = 0, again: bool = False, stake: int = 1) -> tuple[subprocess.Popen, GameWindow, Path]:
    """This player's window, with the run of this seed on the table. `again`: with the run as the player has left it, after a
    break. Returns the game, the window and the file the run is saved in."""
    files = config.PROJECT_ROOT / "state/balatro/_files" / player
    mine = files / "Balatro"
    if not (again and (mine / "1/save.jkr").exists()):
        run = prepare(seed, stake)
        shutil.rmtree(files, ignore_errors=True)
        shutil.copytree(start_folder() / "profile", mine / "1")
        shutil.copy(run, mine / "1/save.jkr")
    (mine / "settings.jkr").write_bytes(packed("return " + lua(SETTINGS)))
    p, w = launch(files, f"Balatro · {player}", place)
    try:
        _menu(w)
        _click(w, "play")
        _click(w, "begin", 3)  # with a saved run this is the button to go on with it
    except BaseException:
        close(p)
        raise
    return p, w, mine / "1/save.jkr"
