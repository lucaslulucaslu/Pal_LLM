"""The real game window: pictures, and with many games keys and mouse as well, work while other windows cover it. Only
minimising it is not possible."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time
from collections.abc import Callable

import numpy as np
import pygetwindow as gw
from PIL import Image

from .controls import METHODS

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32


def _make_dpi_aware() -> None:
    # Without this, coordinates are wrong on scaled (125%/150%) displays.
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor aware
    except Exception:
        try:
            _user32.SetProcessDPIAware()
        except Exception:
            pass


_make_dpi_aware()


class AlreadyRunning(RuntimeError):
    pass


class SingleInstance:
    """Two agents pressing keys in the same game ruin each other's run, so allow only one."""

    def __init__(self, name: str = "pal_llm_agent"):
        self._h = _kernel32.CreateMutexW(None, True, name)
        if _kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            raise AlreadyRunning("Another pal-llm process is already controlling the game.")


class _BitmapInfo(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("w", wt.LONG), ("h", wt.LONG), ("planes", wt.WORD), ("bits", wt.WORD),
                ("rest", wt.DWORD * 6), ("colours", wt.DWORD * 3)]  # fmt: skip


_gdi32 = ctypes.windll.gdi32
for _f in (_user32.GetDC, _gdi32.CreateCompatibleDC, _gdi32.CreateDIBSection, _gdi32.SelectObject):
    _f.restype = ctypes.c_void_p


_user32.PrintWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.UINT]


def _grab(hwnd: int, w: int, h: int) -> np.ndarray:
    """What the window itself shows, whatever lies on top of it: height x width x 4, BGRA."""
    p = ctypes.c_void_p
    screen = p(_user32.GetDC(None))
    mem = p(_gdi32.CreateCompatibleDC(screen))
    info, bits = _BitmapInfo(40, w, -h, 1, 32), p()
    bmp = p(_gdi32.CreateDIBSection(screen, ctypes.byref(info), 0, ctypes.byref(bits), None, 0))
    old = p(_gdi32.SelectObject(mem, bmp))
    try:
        if not _user32.PrintWindow(hwnd, mem, 1 | 2):  # PW_CLIENTONLY | PW_RENDERFULLCONTENT
            raise RuntimeError("Capturing the game window failed.")
        _gdi32.GdiFlush()
        buf = (ctypes.c_ubyte * (w * h * 4)).from_address(bits.value)
        return np.frombuffer(buf, np.uint8).reshape(h, w, 4).copy()
    finally:
        _gdi32.SelectObject(mem, old)
        _gdi32.DeleteObject(bmp)
        _gdi32.DeleteDC(mem)
        _user32.ReleaseDC(None, screen)


class Hold:
    """Stops a process as a whole and lets it go on: it notices nothing, and its music goes on at the very same note.

    The "state change" objects of Windows 11: should this program die, Windows lets the other go on by itself.
    """

    def __init__(self, pid: int):
        _kernel32.OpenProcess.restype = ctypes.c_void_p
        self._process, self._change = ctypes.c_void_p(_kernel32.OpenProcess(0x0800 | 0x0200, False, pid)), ctypes.c_void_p()
        self._ask("NtCreateProcessStateChange", ctypes.byref(self._change), 0x001F0001, None, self._process, ctypes.c_uint64(0))

    @staticmethod
    def _ask(what: str, *args) -> None:
        if status := getattr(ctypes.windll.ntdll, what)(*args):
            raise RuntimeError(f"The game cannot be held still ({what}: 0x{status & 0xFFFFFFFF:08X}).")

    def set(self, still: bool) -> None:
        self._ask("NtChangeProcessState", self._change, self._process, 0 if still else 1, None, ctypes.c_size_t(0), ctypes.c_uint64(0))


class GameWindow:
    def __init__(self, title_prefix: str, native: Callable[[Image.Image], np.ndarray] = np.asarray, method: str = "background"):
        """`native`: makes a frame of the window's picture, see Kit.native. `method`: one of controls.METHODS."""
        matches = [w for w in gw.getAllWindows() if w.title.startswith(title_prefix)]
        if not matches:
            titles = sorted({w.title for w in gw.getAllWindows() if w.title.strip()})
            raise RuntimeError(f"No window title starts with {title_prefix!r}. Open windows: {titles[:30]}")
        self._win = matches[0]
        self.hwnd = self._win._hWnd
        pid = ctypes.c_ulong()
        _user32.GetWindowThreadProcessId(self.hwnd, ctypes.byref(pid))
        self.pid = pid.value
        self.hands, self._native = METHODS[method](self.hwnd), native
        self._hold = Hold(self.pid)
        self._still: np.ndarray | None = None  # the picture while the game is held, as `film` has it
        self.hands.game = self
        self.sign = None  # tells whoever watches that the game is held, see sign.py
        self._eye = threading.RLock()  # a held game does not answer: nobody may be asking for a picture then

    @property
    def title(self) -> str:
        return self._win.title

    @property
    def gone(self) -> bool:
        """Has the game closed its window? Some do so after the ending."""
        return not _user32.IsWindow(self.hwnd)

    # --- capture ---------------------------------------------------------
    def _size(self) -> tuple[int, int]:
        """Client size in the game's own pixels; Windows enlarges the window on scaled displays."""
        rect, x, y = wt.RECT(), wt.UINT(), wt.UINT()
        if not _user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            raise RuntimeError("The game window is gone.")
        monitor = ctypes.c_void_p(_user32.MonitorFromWindow(self.hwnd, 2))  # nearest
        ctypes.windll.shcore.GetDpiForMonitor(monitor, 0, ctypes.byref(x), ctypes.byref(y))
        scale = min(1.0, _user32.GetDpiForWindow(self.hwnd) / (x.value or 96))
        return round(rect.right * scale), round(rect.bottom * scale)

    def _unminimise(self) -> None:
        """A minimised window draws nothing: put it back behind the others, without taking the focus."""
        print("（游戏窗口被最小化了，已放回其他窗口后面。可以盖住它，但不要最小化。）", flush=True)
        _user32.ShowWindow(self.hwnd, 4)  # SW_SHOWNOACTIVATE
        _user32.SetWindowPos(self.hwnd, 1, 0, 0, 0, 0, 0x1 | 0x2 | 0x10)  # bottom; same size and place
        time.sleep(0.5)

    # --- holding the game still --------------------------------------------
    @property
    def held(self) -> bool:
        return self._still is not None

    def hold(self) -> None:
        with self._eye:
            if self._still is None:
                f = self.film()
                self._hold.set(True)
                self._still = f
                if self.sign:
                    self.sign.show(True)

    def release(self) -> None:
        with self._eye:
            if self._still is not None:
                self._hold.set(False)
                self._still = None
                if self.sign:
                    self.sign.show(False)

    def film(self) -> np.ndarray:
        """The window's picture just as Windows hands it over, in BGRA: the quickest way to it. Not to be written to."""
        self.hands.look()
        with self._eye:
            if self._still is not None:
                return self._still
            if _user32.IsIconic(self.hwnd):
                self._unminimise()
            return _grab(self.hwnd, *self._size())

    def capture_full(self) -> Image.Image:
        return Image.fromarray(self.film()[..., 2::-1].copy())

    def capture(self) -> np.ndarray:
        """The current picture as a frame of this game."""
        return self._native(self.capture_full())

    # --- keys and mouse ------------------------------------------------------
    def _ready(self) -> None:
        """Before every key and click."""
        if self.hands.stay:
            self.hands.leave_to_user()
        self.release()
        self.hands.wake()

    def tap(self, key: str, ms: int = 60) -> None:
        """Press and let go. "shift+w": both together."""
        self._ready()
        down = []
        try:
            for k in key.split("+"):
                self.hands.down(k)
                down.append(k)
            time.sleep(ms / 1000)
        finally:
            for k in reversed(down):
                self.hands.up(k)

    def key_down(self, key: str) -> None:
        self._ready()
        self.hands.down(key)

    def key_up(self, key: str) -> None:
        self.hands.up(key)

    def type(self, text: str) -> None:
        self._ready()
        self.hands.type(text)

    def _own(self, x: float, y: float) -> tuple[int, int]:
        """A position in the frame as one in the window."""
        rect, (h, w) = wt.RECT(), self.capture().shape[:2]
        _user32.GetClientRect(self.hwnd, ctypes.byref(rect))
        return int((x + 0.5) * rect.right / w), int((y + 0.5) * rect.bottom / h)

    def click(self, x: float, y: float, button: str = "left", seconds: float = 0) -> None:
        """`seconds`: hold the button that long. Usually a click is as short as the game allows."""
        self._ready()
        p = self._own(x, y)
        was = self.hands.reach(*p)
        time.sleep(self.hands.settle)
        self.hands.button(button, *p, True)
        time.sleep(seconds or self.hands.brief)
        self.hands.button(button, *p, False)
        time.sleep(self.hands.brief)  # a cursor that is gone before the game looks at the button again means: changed my mind
        self.hands.back(was)

    def point(self, x: float, y: float, seconds: float = 0.5) -> np.ndarray:
        """Only the cursor. Returns the picture after that time: if the cursor is the user's, it does not stay there."""
        self._ready()
        was = self.hands.reach(*self._own(x, y))
        time.sleep(seconds)
        try:
            return self.capture()
        finally:
            self.hands.back(was)

    def drag(self, a: tuple[float, float], b: tuple[float, float], button: str = "left", seconds: float = 0.5) -> None:
        self._ready()
        (x, y), (x2, y2), n = self._own(*a), self._own(*b), 12
        was = self.hands.reach(x, y)
        time.sleep(0.08)
        self.hands.button(button, x, y, True)
        for i in range(1, n + 1):
            time.sleep(seconds / n)
            self.hands.slide(button, round(x + (x2 - x) * i / n), round(y + (y2 - y) * i / n))
        time.sleep(0.08)
        self.hands.button(button, x2, y2, False)
        time.sleep(0.03)
        self.hands.back(was)

    def scroll(self, x: float, y: float, notches: int) -> None:
        self._ready()
        p = self._own(x, y)
        was = self.hands.reach(*p)
        time.sleep(0.05)
        for _ in range(abs(notches)):
            self.hands.wheel(*p, notches > 0)
            time.sleep(0.05)
        self.hands.back(was)

    def sleep(self, seconds: float) -> None:
        self.hands.refresh()
        if not self.hands.stay:
            time.sleep(seconds)
            return
        end = self.now() + seconds
        while (rest := end - self.now()) > 0:
            self.hands.leave_to_user()
            time.sleep(min(0.1, rest))

    def now(self) -> float:
        """The clock of the tools. It stands still while the game has to because it is not in front."""
        return time.monotonic() - self.hands.away
