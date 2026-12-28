"""A small sign over the corner of the game while we hold it still, so that whoever watches can tell the player's thinking from
a computer that has got stuck: a picture that stops without the sign is a real fault.

It is a window of its own, in a program of its own, so it is not in the recording, which has only what the game itself draws.
Clicks go through it, and it never becomes the active window. It ends when its input closes, so also when our program is killed.

    sign.py <window> <text>     then lines on its input: 1 = held, 0 = goes on"""

from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import subprocess
import sys
import threading
import time
from pathlib import Path

DELAY = 0.15  # s; shorter stops would only make it flicker


class Sign:
    """Our end of it. Nothing that goes wrong here may trouble the game."""

    def __init__(self, hwnd: int, text: str):
        self._p = subprocess.Popen([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), str(hwnd), text], stdin=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)

    def show(self, held: bool) -> None:
        try:
            self._p.stdin.write(b"1\n" if held else b"0\n")
            self._p.stdin.flush()
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        try:
            self._p.stdin.close()
            self._p.wait(timeout=5)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self._p.kill()


class _Class(C.Structure):
    _fields_ = [("style", W.UINT), ("proc", C.c_void_p), ("more", C.c_int), ("extra", C.c_int), ("instance", C.c_void_p), ("icon", C.c_void_p),
                ("cursor", C.c_void_p), ("brush", C.c_void_p), ("menu", W.LPCWSTR), ("name", W.LPCWSTR)]  # fmt: skip


class _Paint(C.Structure):
    _fields_ = [("dc", C.c_void_p), ("erase", W.BOOL), ("rect", W.RECT), ("restore", W.BOOL), ("update", W.BOOL), ("reserved", C.c_ubyte * 32)]


def main() -> None:
    """Made by hand: the window of a toolkit becomes the active one when it is created, and the game would no longer be in front."""
    p, hwnd, text = C.c_void_p, int(sys.argv[1]), sys.argv[2]
    C.windll.shcore.SetProcessDpiAwareness(2)
    u, g = C.WinDLL("user32"), C.WinDLL("gdi32")
    for f in (u.CreateWindowExW, u.DefWindowProcW, u.BeginPaint, u.GetDC, g.CreateSolidBrush, g.CreateFontW, g.SelectObject):
        f.restype = p
    u.DefWindowProcW.argtypes = [p, W.UINT, C.c_size_t, C.c_ssize_t]
    u.DefWindowProcW.restype = C.c_ssize_t
    font: list[int | None] = [None]
    since: list[float | None] = [None]  # when the game was last held; None: it goes on
    over = threading.Event()

    def listen() -> None:
        for line in sys.stdin:
            since[0] = time.monotonic() if line.strip() == "1" else None
        over.set()

    def answer(h, message, w, l):
        if message == 0x0F:  # WM_PAINT
            s, r = _Paint(), W.RECT()
            dc = p(u.BeginPaint(p(h), C.byref(s)))
            u.GetClientRect(p(h), C.byref(r))
            g.SelectObject(dc, p(font[0]))
            g.SetBkMode(dc, 1)
            g.SetTextColor(dc, 0x6AD7FF)  # BGR
            u.DrawTextW(dc, text, -1, C.byref(r), 0x1 | 0x4 | 0x20)  # in the middle, one line
            u.EndPaint(p(h), C.byref(s))
            return 0
        return 3 if message == 0x21 else u.DefWindowProcW(h, message, w, l)  # a click: do not activate

    proc = C.WINFUNCTYPE(C.c_ssize_t, p, W.UINT, C.c_size_t, C.c_ssize_t)(answer)
    kind = _Class(proc=C.cast(proc, p), brush=g.CreateSolidBrush(0x1C1414), name="pal_llm_sign")
    u.RegisterClassW(C.byref(kind))
    # above all others, clicks go through, not in the task bar, layered, never active
    own = p(u.CreateWindowExW(0x8 | 0x20 | 0x80 | 0x80000 | 0x8000000, kind.name, text, 0x80000000, 0, 0, 10, 10, None, None, None, None))
    u.SetLayeredWindowAttributes(own, 0, 225, 2)
    threading.Thread(target=listen, daemon=True).start()
    shown, message = False, W.MSG()
    while not over.is_set():
        while u.PeekMessageW(C.byref(message), None, 0, 0, 1):
            u.DispatchMessageW(C.byref(message))
        t = since[0]
        want = t is not None and time.monotonic() - t >= DELAY and u.GetForegroundWindow() == hwnd
        if want and not shown:
            r, corner, size = W.RECT(), W.POINT(0, 0), W.SIZE()
            u.GetClientRect(p(hwnd), C.byref(r))
            u.ClientToScreen(p(hwnd), C.byref(corner))
            if font[0]:
                g.DeleteObject(p(font[0]))
            high = max(14, r.bottom // 45)
            font[0] = g.CreateFontW(-high, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI")
            dc = p(u.GetDC(None))
            was = p(g.SelectObject(dc, p(font[0])))
            g.GetTextExtentPoint32W(dc, text, len(text), C.byref(size))
            g.SelectObject(dc, was)
            u.ReleaseDC(None, dc)
            u.SetWindowPos(own, p(-1), corner.x + high, corner.y + high, size.cx + 2 * high, size.cy + high, 0x10 | 0x40)  # not activated, shown
            u.InvalidateRect(own, None, True)
        elif shown and not want:
            u.ShowWindow(own, 0)
        shown = want
        time.sleep(0.02)
    u.DestroyWindow(own)


if __name__ == "__main__":
    main()
