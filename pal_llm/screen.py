"""Find the game window and capture exactly its client area (no title bar/borders)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

import pygetwindow as gw
from PIL import Image, ImageGrab

_user32 = ctypes.windll.user32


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


class GameWindow:
    def __init__(self, title_prefix: str):
        self.title_prefix = title_prefix
        self._win = self._find()

    def _find(self):
        matches = [w for w in gw.getAllWindows() if w.title.startswith(self.title_prefix)]
        if not matches:
            titles = sorted({w.title for w in gw.getAllWindows() if w.title.strip()})
            raise RuntimeError(
                f"No window title starts with {self.title_prefix!r}. "
                f"Open windows: {titles[:30]}"
            )
        return matches[0]

    @property
    def title(self) -> str:
        return self._win.title

    def client_bbox(self) -> tuple[int, int, int, int]:
        hwnd = self._win._hWnd
        rect = wt.RECT()
        _user32.GetClientRect(hwnd, ctypes.byref(rect))
        pt = wt.POINT(0, 0)
        _user32.ClientToScreen(hwnd, ctypes.byref(pt))
        return (pt.x, pt.y, pt.x + rect.right, pt.y + rect.bottom)

    def focus(self) -> None:
        try:
            if self._win.isMinimized:
                self._win.restore()
            self._win.activate()
        except Exception:
            # activate() can raise even when it succeeded; fall back to Win32
            _user32.SetForegroundWindow(self._win._hWnd)

    def capture(self) -> Image.Image:
        if self._win.isMinimized:
            self._win.restore()
        img = ImageGrab.grab(bbox=self.client_bbox(), all_screens=True)
        return img.convert("RGB")
