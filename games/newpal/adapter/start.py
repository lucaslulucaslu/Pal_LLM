"""Start 新仙剑奇侠传 so that it can be played in the background: python games/newpal/adapter/start.py "folder of the game"

It is given its own SDL2.dll with one jump changed and a few instructions added (written into this folder, the game's files stay
as they are), a window of 640x480, which is all the game draws, and a title of its own. It is silent, the recording hears it all
the same, and does not take the focus."""

from __future__ import annotations

import ctypes as C
import hashlib
import os
import struct
import subprocess
import sys
import time
from ctypes import wintypes as W
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from pal_llm import sound  # noqa: E402

TITLE = "NewPAL 新仙剑"  # as in game.toml; the game's own title is also the beginning of the titles of web pages about it
SIZE = 640, 480
KNOWN = "6510202682a42c85928267e17746d88e972b062c99a4e01b750483954c59ddc8"  # SDL 2.0.9, 32 bits, as it comes with the game
AT, WAS = 0xB57F2, bytes.fromhex("8d54245c891424ff15a458a46c")  # when the pointer leaves the window: ask GetCursorPos where it is
NOW = b"\xe9" + (0x6C9F5A5D - (0x6C9F63F2 + 5)).to_bytes(4, "little", signed=True)  # instead: go on with what comes after it

# The game opens its font again and again and never closes it, 2.7 times a minute. With the usual limit of 512 files it could save no
# more after three hours, without a word, and 17 minutes later it crashed. So when SDL is loaded, and before it begins (at 0x1332), our
# copy lets the game have 8192 files, the most Windows allows. These instructions go behind the end of its image:
END, ROOM = 0x113000, 0x308  # where that is, and where its header has room for one more section
MORE = b"".join((
    bytes.fromhex("837c240801 7535"),  # only when it is loaded into the program, else on to the last jump
    bytes.fromhex("60 e800000000 5b"),  # keep all registers; ebx = where we are, 0x11300D
    bytes.fromhex("8d8334000000 50 ff93a726ffff"),  # GetModuleHandleW("ucrtbase.dll"), whose address SDL keeps at 0x1056B4
    bytes.fromhex("85c0 741c"),  # not there: leave it
    bytes.fromhex("8d8b4e000000 51 50 ff93af26ffff"),  # GetProcAddress(it, "_setmaxstdio"), kept at 0x1056BC
    bytes.fromhex("85c0 740a"),
    bytes.fromhex("6800200000 ffd0 83c404"),  # _setmaxstdio(8192)
    bytes.fromhex("61 e9f1e2eeff"),  # the registers back, and on to 0x1332
    "ucrtbase.dll\0".encode("utf-16le"), b"_setmaxstdio\0",
))  # fmt: skip


def own_sdl(game: Path, to: Path) -> Path:
    """A copy of the game's SDL2.dll that leaves the pointer in the game where our clicks have put it, and lets the game have more
    files open."""
    b = bytearray((game / "SDL2.dll").read_bytes())
    if hashlib.sha256(b).hexdigest() != KNOWN or b[AT : AT + len(WAS)] != WAS:
        raise SystemExit("SDL2.dll 和我们用的不是同一个版本，没有改。")
    b[AT : AT + len(NOW)] = NOW
    head = struct.unpack_from("<I", b, 0x3C)[0]
    b[ROOM : ROOM + 40] = struct.pack("<8sIIIIIIHHI", b".more", len(MORE), END, 512, len(b), 0, 0, 0, 0, 0x60000020)
    b += MORE.ljust(512, b"\0")
    struct.pack_into("<H", b, head + 6, struct.unpack_from("<H", b, head + 6)[0] + 1)  # one section more
    struct.pack_into("<I", b, head + 24 + 16, END)  # it begins there
    struct.pack_into("<I", b, head + 24 + 56, END + 0x1000)
    to.write_bytes(b)
    return to


def windows(pid: int) -> list[int]:
    u, found = C.windll.user32, []

    @C.WINFUNCTYPE(C.c_bool, C.c_void_p, C.c_void_p)
    def each(h, _):
        owner = W.DWORD()
        u.GetWindowThreadProcessId(C.c_void_p(h), C.byref(owner))
        if owner.value == pid and u.IsWindowVisible(C.c_void_p(h)):
            found.append(h)
        return True

    u.EnumWindows(each, 0)
    return found


def fit(h: int, width: int, height: int) -> None:
    """Make the inside of the window this large. 0x400: without asking the game, which holds its size fast."""
    u, o, i = C.windll.user32, W.RECT(), W.RECT()
    u.GetWindowRect(C.c_void_p(h), C.byref(o))
    u.GetClientRect(C.c_void_p(h), C.byref(i))
    if (i.right, i.bottom) != (width, height):
        u.SetWindowPos(C.c_void_p(h), 0, 0, 0, width + o.right - o.left - i.right, height + o.bottom - o.top - i.bottom, 0x2 | 0x4 | 0x10 | 0x400)


def start(game: Path, seconds: float = 8) -> int:
    u = C.windll.user32
    C.windll.shcore.SetProcessDpiAwareness(2)
    front = u.GetForegroundWindow()
    env = {
        **os.environ, "SteamAppId": "695630", "SteamGameId": "695630", "SDL_DYNAMIC_API": str(own_sdl(game, HERE / "SDL2_cursor.dll")),
        "SDL_WINDOW_NO_ACTIVATION_WHEN_SHOWN": "1", "SDL_MOUSE_AUTO_CAPTURE": "0", "SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS": "0", "__COMPAT_LAYER": "HighDpiAware",
    }  # fmt: skip
    p = subprocess.Popen([str(game / "NewPAL_Release.exe")], cwd=game, env=env, creationflags=0x8 | 0x200)
    sound.com_here()
    end = time.time() + seconds
    while time.time() < end and p.poll() is None:
        for h in windows(p.pid):
            fit(h, *SIZE)
            u.SetWindowTextW(C.c_void_p(h), TITLE)
            if h == u.GetForegroundWindow() and front:
                u.SetForegroundWindow(C.c_void_p(front))
        for s in sound.sliders(p.pid):
            sound.move(s, sound.SILENT, False)
        time.sleep(0.05)
    if p.poll() is not None:
        raise SystemExit("游戏自己关掉了。Steam 开着吗？")
    return p.pid


if __name__ == "__main__":
    print("开好了，进程号", start(Path(sys.argv[1])))
