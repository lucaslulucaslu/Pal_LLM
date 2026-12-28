"""Keys and mouse of a game's window.

`Hands` sends everything straight to the window, so it reaches the game (and only the game) while the user works in another
one. Some games also want to see the real cursor: `borrow` puts it over the window for the moment of a click and back again,
when the user has left the mouse alone for a while. It is always given back, with whatever way the user has moved it meanwhile.
Nothing is borrowed while the user plays something that fills a screen or keeps the cursor to itself: the game waits.
Several games of ours may be borrowing: only one has the cursor at a time.
A game that Windows has told that it is no longer the active one may shut its ears, wholly or to some buttons only: `wake`
tells it that it is active again. Nothing changes for the user, whose own window stays in front.
`stay` is for games that do some things only while they really are in front: ours then plays only while it is, and stands still
when the user goes to another window.
`FrontHands` is for games that take nothing but the real keyboard and mouse; the game then has to be in front all the time."""

from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import time

_EXT = 1 << 24  # flag of the keys that later keyboards have twice
# name → (virtual key, scan code); some games go by the one, some by the other
KEYS: dict[str, tuple[int, int]] = {
    "up": (0x26, 0x48 << 16 | _EXT), "down": (0x28, 0x50 << 16 | _EXT), "left": (0x25, 0x4B << 16 | _EXT), "right": (0x27, 0x4D << 16 | _EXT),
    "space": (0x20, 0x39 << 16), "enter": (0x0D, 0x1C << 16), "esc": (0x1B, 0x01 << 16), "tab": (0x09, 0x0F << 16), "backspace": (0x08, 0x0E << 16),
    "shift": (0x10, 0x2A << 16), "ctrl": (0x11, 0x1D << 16), "alt": (0x12, 0x38 << 16),
    "pageup": (0x21, 0x49 << 16 | _EXT), "pagedown": (0x22, 0x51 << 16 | _EXT), "home": (0x24, 0x47 << 16 | _EXT), "end": (0x23, 0x4F << 16 | _EXT),
    "insert": (0x2D, 0x52 << 16 | _EXT), "delete": (0x2E, 0x53 << 16 | _EXT),
    **{c: (0x30 + (i + 1) % 10, (2 + i) << 16) for i, c in enumerate("1234567890")},
    **{c: (ord(c.upper()), s << 16) for row, first in (("qwertyuiop", 0x10), ("asdfghjkl", 0x1E), ("zxcvbnm", 0x2C)) for s, c in enumerate(row, first)},
    **{f"f{i}": (0x6F + i, (0x3A + i if i < 11 else 0x4C + i) << 16) for i in range(1, 13)},
    "minus": (0xBD, 0x0C << 16), "equals": (0xBB, 0x0D << 16), "comma": (0xBC, 0x33 << 16), "period": (0xBE, 0x34 << 16), "slash": (0xBF, 0x35 << 16),
    "semicolon": (0xBA, 0x27 << 16), "quote": (0xDE, 0x28 << 16), "backquote": (0xC0, 0x29 << 16), "bracketleft": (0xDB, 0x1A << 16), "bracketright": (0xDD, 0x1B << 16),
}  # fmt: skip
BUTTONS = {"left": (0x201, 0x202, 1, 0x02), "right": (0x204, 0x205, 2, 0x08), "middle": (0x207, 0x208, 0x10, 0x20)}  # messages down and up, flag, SendInput flag
AWAKE = (0x1C, 1), (0x06, 1), (0x07, 0)  # what Windows says to a window it activates: WM_ACTIVATEAPP, WM_ACTIVATE, WM_SETFOCUS
WM_KEYDOWN, WM_KEYUP, WM_CHAR, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_MOUSEACTIVATE = 0x100, 0x101, 0x102, 0x200, 0x20A, 0x21

WAITS = "（你在用全屏的程序，先不借鼠标，等你用完再接着玩。）"

_u = C.windll.user32
_post = C.WinDLL("user32").PostMessageW
_post.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_ssize_t]


ASIDE = "（游戏不在最前面，先停住。点一下游戏窗口就接着玩。）"
RETURN = 60  # s without a touch after which a game that has to stay in front comes back by itself, such as after a pop-up
AWAY = 300  # s without a touch of mouse and keyboard: nobody is playing, whatever is on the screen


class _Turn:
    """Whose turn it is with the cursor, among all our programs on this PC. Windows gives it back when one of them dies."""

    NAME = "pal_llm_cursor"
    WITHIN = 5000  # ms; nobody needs it for longer, so after that something is wrong, and waiting would not help

    def __init__(self):
        k = C.windll.kernel32
        k.CreateMutexW.restype = C.c_void_p
        self._k, self._h, self._held = k, C.c_void_p(k.CreateMutexW(None, False, self.NAME)), False

    def take(self) -> None:
        self._held = self._k.WaitForSingleObject(self._h, self.WITHIN) in (0, 0x80)  # free, or left behind by one that died

    def give(self) -> None:
        if self._held:
            self._held = False
            self._k.ReleaseMutex(self._h)


class _Monitor(C.Structure):
    _fields_ = [("size", W.DWORD), ("screen", W.RECT), ("work", W.RECT), ("flags", W.DWORD)]


class _LastInput(C.Structure):
    _fields_ = [("size", W.UINT), ("tick", W.DWORD)]


def _now() -> int:
    return C.windll.kernel32.GetTickCount()


_ours = (-1, -1)  # when Windows took a key of `_bring` for the user's, and when the user had really touched something before


def _last_input() -> int:
    last = _LastInput(C.sizeof(_LastInput))
    _u.GetLastInputInfo(C.byref(last))
    return _ours[1] if last.tick == _ours[0] else last.tick


def untouched() -> float:
    """Seconds since the user last touched mouse or keyboard."""
    return (_now() - _last_input()) % 2**32 / 1000


def foreground() -> int:
    return _u.GetForegroundWindow() or 0


def _bring(hwnd: int) -> bool:
    """Windows lets only the program with the latest input do so: hence the release of a key that no keyboard has."""
    global _ours
    i, before, last = _Input(type=1), _last_input(), _LastInput(C.sizeof(_LastInput))
    i.u.key = _Key(0xFF, 0, 0x2, 0, 0)
    _u.SendInput(1, C.byref(i), C.sizeof(_Input))
    _u.GetLastInputInfo(C.byref(last))
    _ours = (last.tick, before)
    _u.SetForegroundWindow(C.c_void_p(hwnd))
    for _ in range(20):
        if foreground() == hwnd:
            return True
        time.sleep(0.02)
    return False


def user_plays(own: int) -> bool:
    """Is the user in a game of their own (or a film): something that fills a screen, or keeps the cursor inside its window?"""
    if untouched() > AWAY:
        return False
    r = W.RECT()
    _u.GetClipCursor(C.byref(r))
    if r.right - r.left < _u.GetSystemMetrics(78) or r.bottom - r.top < _u.GetSystemMetrics(79):  # less than all screens together
        return True
    h = _u.GetForegroundWindow()
    if h in (None, 0, own) or _u.IsZoomed(C.c_void_p(h)):
        return False
    name, m = C.create_unicode_buffer(64), _Monitor(C.sizeof(_Monitor))
    _u.GetClassNameW(C.c_void_p(h), name, 64)
    if name.value in ("Progman", "WorkerW"):  # the desktop itself
        return False
    _u.GetWindowRect(C.c_void_p(h), C.byref(r))
    _u.GetMonitorInfoW(C.c_void_p(_u.MonitorFromWindow(C.c_void_p(h), 2)), C.byref(m))
    s = m.screen
    return r.left <= s.left and r.top <= s.top and r.right >= s.right and r.bottom >= s.bottom


class Hands:
    """Positions are the window's own pixels, counted from the corner of its picture."""

    REPEAT = 0.1  # s

    def __init__(self, hwnd: int, borrow: bool = False, stay: bool = False):
        self.hwnd, self.borrow, self.stay = hwnd, borrow, stay
        self.game = None  # the GameWindow, which can hold the game while it is not in front
        self.away = 0.0  # s for which it was not
        self.absences: list[tuple[float, float]] = []  # from when to when it was not (time.perf_counter)
        # s for the game to notice what the cursor is on, and s a click takes: short while the cursor is the user's
        self.settle, self.brief = (0.02, 0.04) if borrow else (0.08, 0.08)
        self._held: dict[str, float] = {}  # key → when it was last sent
        self._awake = False  # does the game take itself for the active one?
        self._lent = (0, 0)  # where we have put the user's cursor
        self.waited = 0.0  # s spent on waiting for the user
        self.disturbed = False  # has the user pressed a button while the cursor was on our game?
        self._turn = _Turn() if borrow else None

    def look(self) -> None:
        """Call often. A window that was really in front hears from Windows when it no longer is."""
        if _u.GetForegroundWindow() == self.hwnd:
            self._awake = False

    def wake(self) -> None:
        """Call before keys and clicks."""
        self.look()
        if self._awake or _u.GetForegroundWindow() == self.hwnd:
            return
        for message, w in AWAKE:
            self._send(message, w, 0)
        time.sleep(0.05)
        self._awake = True

    def _send(self, message: int, w: int, l: int) -> None:
        if not _post(self.hwnd, message, w, l):
            raise RuntimeError("The game window does not take keys (closed?).")

    # --- keys ------------------------------------------------------------------
    def down(self, key: str) -> None:
        vk, scan = KEYS[key]
        self._send(WM_KEYDOWN, vk, 1 | scan | (1 << 30 if key in self._held else 0))
        self._held[key] = time.monotonic()

    def up(self, key: str) -> None:
        vk, scan = KEYS[key]
        self._held.pop(key, None)
        self._send(WM_KEYUP, vk, 1 | scan | 3 << 30)

    def refresh(self) -> None:
        """Repeat held keys like a real keyboard. Many games let go of every key when their window loses the focus."""
        if self._held:
            self.wake()
        now = time.monotonic()
        for key, at in list(self._held.items()):
            if now - at >= self.REPEAT:
                self.down(key)

    def type(self, text: str) -> None:
        for c in text:
            self._send(WM_CHAR, ord(c), 1)
            time.sleep(0.03)

    # --- mouse -----------------------------------------------------------------
    def _screen(self, x: int, y: int) -> tuple[int, int]:
        p = W.POINT(x, y)
        _u.ClientToScreen(C.c_void_p(self.hwnd), C.byref(p))
        return p.x, p.y

    def _at(self, x: int, y: int) -> int:
        return (y & 0xFFFF) << 16 | x & 0xFFFF

    def reach(self, x: int, y: int) -> tuple[int, int] | None:
        """Take the cursor there. Returns where it was, for `back`."""
        was = None
        if self.borrow:
            was = self._my_turn()
            self._place(x, y)
        self._send(WM_MOUSEMOVE, 0, self._at(x, y))
        return was

    def _place(self, x: int, y: int) -> None:
        self._lent = self._screen(x, y)
        _u.SetCursorPos(*self._lent)

    @staticmethod
    def _cursor() -> tuple[int, int]:
        p = W.POINT()
        _u.GetCursorPos(C.byref(p))
        return p.x, p.y

    def leave_to_user(self) -> bool:
        """Wait as long as the user plays a game of their own, if ours needs their cursor. Returns whether they did."""
        if self.stay and foreground() != self.hwnd:
            self._aside()
            return True
        if not self.borrow or not user_plays(self.hwnd):
            return False
        print(WAITS, flush=True)
        since = time.monotonic()
        while user_plays(self.hwnd):
            time.sleep(1)
        self.waited += time.monotonic() - since
        return True

    def _aside(self) -> None:
        """Hold the game until it is in front again. A game that is held cannot come to the front, not even when the user clicks
        on it: Windows waits for its answer, and until then no window is in front, or a stand-in for the game is. Then it is let go
        for a moment. If that was not it (a locked screen looks the same), the next try comes later."""
        print(ASIDE, flush=True)
        game, since, pause, again = self.game, time.perf_counter(), 1.0, 0.0
        held = game.held
        game.hold()
        while foreground() != self.hwnd and _u.IsWindow(C.c_void_p(self.hwnd)):
            front, now = foreground(), time.perf_counter()
            called = front == 0 or _u.HungWindowFromGhostWindow(C.c_void_p(front)) == self.hwnd
            if not called and untouched() <= RETURN:
                pause = 1.0
            elif now >= again:
                game.release()
                if not called:
                    _bring(self.hwnd)
                until = time.perf_counter() + 0.6
                while foreground() != self.hwnd and time.perf_counter() < until:
                    time.sleep(0.02)
                if foreground() != self.hwnd:
                    game.hold()
                    again, pause = time.perf_counter() + pause, min(60.0, 2 * pause)
            time.sleep(0.05)
        (game.hold if held else game.release)()
        gone = time.perf_counter() - since
        self.absences.append((since, since + gone))
        self.waited += gone
        self.away += gone

    def come_forward(self) -> None:
        """At the beginning of a run, which the user has just started from another window."""
        if self.stay and foreground() != self.hwnd:
            _bring(self.hwnd)

    def _my_turn(self, still: float = 0.6, most: float = 30.0) -> tuple[int, int]:
        """Wait until the user leaves the mouse alone for a moment, and holds no button. Returns where the cursor is."""
        start = since = time.monotonic()
        was = None
        while True:
            if self.leave_to_user():
                start, was = time.monotonic(), None
            p, now = self._cursor(), time.monotonic()
            if p != was or any(_u.GetAsyncKeyState(b) & 0x8000 for b in (1, 2, 4)):
                was, since = p, now
            if now - since >= still or now - start > most:
                self._turn.take()
                p = self._cursor()
                if p != was and now - start <= most:  # another game has just had it, or the user has moved it
                    self._turn.give()
                    continue
                was = p  # not an older place: the way back is counted from here
                self.waited += max(0.0, now - start - still)
                return was
            time.sleep(0.01)

    def back(self, was: tuple[int, int] | None) -> None:
        if was:  # the user may have started to move it
            p = self._cursor()
            self.disturbed |= any(_u.GetAsyncKeyState(b) for b in (1, 2, 4))  # not 0: down, or was down since we asked last
            _u.SetCursorPos(was[0] + p[0] - self._lent[0], was[1] + p[1] - self._lent[1])
            self._turn.give()

    def button(self, button: str, x: int, y: int, down: bool) -> None:
        press, release, flag, _ = BUTTONS[button]
        self._send(press if down else release, flag if down else 0, self._at(x, y))

    def slide(self, button: str, x: int, y: int) -> None:
        """Move with this button held."""
        if self.borrow:
            self._place(x, y)
        self._send(WM_MOUSEMOVE, BUTTONS[button][2], self._at(x, y))

    def wheel(self, x: int, y: int, up: bool) -> None:
        self._send(WM_MOUSEWHEEL, ((120 if up else -120) & 0xFFFF) << 16, self._at(*self._screen(x, y)))


class _Key(C.Structure):
    _fields_ = [("vk", W.WORD), ("scan", W.WORD), ("flags", W.DWORD), ("time", W.DWORD), ("extra", C.c_size_t)]


class _Mouse(C.Structure):
    _fields_ = [("x", W.LONG), ("y", W.LONG), ("data", W.DWORD), ("flags", W.DWORD), ("time", W.DWORD), ("extra", C.c_size_t)]


class _Input(C.Structure):
    class _Either(C.Union):
        _fields_ = [("key", _Key), ("mouse", _Mouse)]

    _fields_ = [("type", W.DWORD), ("u", _Either)]


class FrontHands(Hands):
    """The real keyboard and mouse. Refuses to act when another window is in front: the user may be typing there."""

    def wake(self) -> None:
        pass  # it really is in front

    def _put(self, i: _Input) -> None:
        if _u.GetForegroundWindow() != self.hwnd:
            self._to_front()
        _u.SendInput(1, C.byref(i), C.sizeof(_Input))

    def _to_front(self) -> None:
        _u.SetForegroundWindow(C.c_void_p(self.hwnd))
        time.sleep(0.2)
        if _u.GetForegroundWindow() != self.hwnd:
            raise RuntimeError("The game is not in front, and Windows does not let it be brought there. Click on its window once.")

    def _key(self, key: str, flags: int) -> None:
        scan = KEYS[key][1]
        i = _Input(type=1)
        i.u.key = _Key(0, scan >> 16 & 0xFF, 0x8 | flags | (0x1 if scan & _EXT else 0), 0, 0)
        self._put(i)

    def down(self, key: str) -> None:
        self._key(key, 0)
        self._held[key] = time.monotonic()

    def up(self, key: str) -> None:
        self._held.pop(key, None)
        self._key(key, 0x2)

    def type(self, text: str) -> None:
        for c in text:
            for flags in (0x4, 0x4 | 0x2):
                i = _Input(type=1)
                i.u.key = _Key(0, ord(c), flags, 0, 0)
                self._put(i)
            time.sleep(0.03)

    def _click(self, flags: int, data: int = 0) -> None:
        i = _Input(type=0)
        i.u.mouse = _Mouse(0, 0, data & 0xFFFFFFFF, flags, 0, 0)
        self._put(i)

    def reach(self, x: int, y: int) -> None:
        _u.SetCursorPos(*self._screen(x, y))
        self._click(0x1)  # a move by nothing, so that the game notices

    def button(self, button: str, x: int, y: int, down: bool) -> None:
        self._click(BUTTONS[button][3] * (1 if down else 2))

    def slide(self, button: str, x: int, y: int) -> None:
        self.reach(x, y)

    def wheel(self, x: int, y: int, up: bool) -> None:
        self._click(0x800, 120 if up else -120)


METHODS = {
    "background": lambda hwnd: Hands(hwnd),
    "borrow": lambda hwnd: Hands(hwnd, borrow=True),
    "stay": lambda hwnd: Hands(hwnd, borrow=True, stay=True),
    "front": lambda hwnd: FrontHands(hwnd),
}
