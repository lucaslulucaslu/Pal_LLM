"""The real game window: pictures and keys work while other windows cover it. Only minimising it is not possible."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time

import numpy as np
import pygetwindow as gw
from PIL import Image

from .controls import Keyboard
from .vision import to_native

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
    """What the window itself shows, whatever lies on top of it."""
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
        return np.frombuffer(buf, np.uint8).reshape(h, w, 4)[..., 2::-1].copy()  # BGRA → RGB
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
    def __init__(self, title_prefix: str):
        matches = [w for w in gw.getAllWindows() if w.title.startswith(title_prefix)]
        if not matches:
            titles = sorted({w.title for w in gw.getAllWindows() if w.title.strip()})
            raise RuntimeError(f"No window title starts with {title_prefix!r}. Open windows: {titles[:30]}")
        self._win = matches[0]
        self.hwnd = self._win._hWnd
        pid = ctypes.c_ulong()
        _user32.GetWindowThreadProcessId(self.hwnd, ctypes.byref(pid))
        self.pid = pid.value
        self.keys = Keyboard(self.hwnd)
        self._hold = Hold(self.pid)
        self._still: np.ndarray | None = None  # the picture while the game is held
        self._eye = threading.RLock()  # a held game does not answer: nobody may be asking for a picture then

    @property
    def title(self) -> str:
        return self._win.title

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
                f = np.asarray(self.capture_full())
                self._hold.set(True)
                self._still = f

    def release(self) -> None:
        with self._eye:
            if self._still is not None:
                self._hold.set(False)
                self._still = None

    def capture_full(self) -> Image.Image:
        with self._eye:
            if self._still is not None:
                return Image.fromarray(self._still)
            if _user32.IsIconic(self.hwnd):
                self._unminimise()
            return Image.fromarray(_grab(self.hwnd, *self._size()))

    def capture(self) -> np.ndarray:
        """Current frame at the game's own 320x200 resolution."""
        return to_native(self.capture_full())

    # --- keys ------------------------------------------------------------
    def tap(self, key: str, ms: int = 60) -> None:
        self.release()
        self.keys.down(key)
        try:
            time.sleep(ms / 1000)
        finally:
            self.keys.up(key)

    def key_down(self, key: str) -> None:
        self.release()
        self.keys.down(key)

    def key_up(self, key: str) -> None:
        self.keys.up(key)

    def sleep(self, seconds: float) -> None:
        self.keys.refresh()
        time.sleep(seconds)

    def now(self) -> float:
        return time.monotonic()
