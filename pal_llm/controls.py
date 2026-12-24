"""Keys sent straight to the game's window, so they reach it (and only it) while the user works in another one."""

from __future__ import annotations

import ctypes
import time

ARROWS = ("up", "right", "down", "left")
# Letters are the game's own battle shortcuts: a=auto, r=repeat, d=defend, e=use item, w=throw, q=flee, f=force, s=status
KEYS = ARROWS + ("space", "enter", "esc", "a", "r", "d", "e", "w", "q", "f", "s", "pageup", "pagedown")

_EXTENDED = 1 << 24
# name → (virtual key, scan code); SDL games go by the scan code
_CODES = {
    "up": (0x26, 0x48 << 16 | _EXTENDED), "down": (0x28, 0x50 << 16 | _EXTENDED),
    "left": (0x25, 0x4B << 16 | _EXTENDED), "right": (0x27, 0x4D << 16 | _EXTENDED),
    "pageup": (0x21, 0x49 << 16 | _EXTENDED), "pagedown": (0x22, 0x51 << 16 | _EXTENDED),
    "space": (0x20, 0x39 << 16), "enter": (0x0D, 0x1C << 16), "esc": (0x1B, 0x01 << 16),
    "a": (0x41, 0x1E << 16), "s": (0x53, 0x1F << 16), "d": (0x44, 0x20 << 16), "f": (0x46, 0x21 << 16),
    "q": (0x51, 0x10 << 16), "w": (0x57, 0x11 << 16), "e": (0x45, 0x12 << 16), "r": (0x52, 0x13 << 16),
}  # fmt: skip
_WM_KEYDOWN, _WM_KEYUP = 0x100, 0x101
_post = ctypes.windll.user32.PostMessageW
_post.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]


class Keyboard:
    REPEAT = 0.1  # s

    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        self._held: dict[str, float] = {}  # key → when it was last sent

    def _send(self, message: int, key: str, flags: int = 0) -> None:
        vk, scan = _CODES[key]
        if not _post(self.hwnd, message, vk, 1 | scan | flags):
            raise RuntimeError("The game window does not take keys (closed?).")

    def down(self, key: str) -> None:
        self._send(_WM_KEYDOWN, key)
        self._held[key] = time.monotonic()

    def up(self, key: str) -> None:
        self._held.pop(key, None)
        self._send(_WM_KEYUP, key, 3 << 30)

    def refresh(self) -> None:
        """Repeat held keys like a real keyboard. The game lets go of every key when its window loses the focus."""
        now = time.monotonic()
        for key, at in list(self._held.items()):
            if now - at >= self.REPEAT:
                self.down(key)
