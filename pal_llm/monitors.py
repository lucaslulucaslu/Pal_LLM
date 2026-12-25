"""Dark monitors while the game goes on.

Once Windows itself switches the screens off it stops drawing windows, and every picture we take is the last one again.
So the monitors get the order to sleep over their own cable (DDC/CI): Windows notices nothing and goes on drawing.
"""

from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import time
from collections import deque
from pathlib import Path

POWER, ON, STANDBY = 0xD6, 1, 4  # the monitor's own power setting
_user32, _kernel32 = C.windll.user32, C.windll.kernel32


class _Physical(C.Structure):
    _fields_ = [("handle", C.c_void_p), ("name", C.c_wchar * 128)]


class _LastInput(C.Structure):
    _fields_ = [("size", W.UINT), ("tick", W.DWORD)]


class _Guid(C.Structure):
    _fields_ = [("a", C.c_uint32), ("b", C.c_uint16), ("c", C.c_uint16), ("d", C.c_ubyte * 8)]


class _Setting(C.Structure):
    _fields_ = [("id", _Guid), ("size", W.DWORD), ("value", W.DWORD)]


_Told = C.WINFUNCTYPE(W.ULONG, C.c_void_p, W.ULONG, C.POINTER(_Setting))


class _Subscriber(C.Structure):
    _fields_ = [("call", _Told), ("context", C.c_void_p)]


def keep_awake() -> None:
    """No sleep and no dark screens by Windows for as long as the calling thread lives."""
    _kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)  # CONTINUOUS | SYSTEM_REQUIRED | DISPLAY_REQUIRED


def order(power: int) -> int:
    """Send the power order to every monitor; returns how many took it."""
    dxva2, done = C.windll.dxva2, 0

    @C.WINFUNCTYPE(W.BOOL, C.c_void_p, C.c_void_p, C.c_void_p, W.LPARAM)
    def each(screen, _dc, _rect, _):
        nonlocal done
        n = W.DWORD()
        if dxva2.GetNumberOfPhysicalMonitorsFromHMONITOR(C.c_void_p(screen), C.byref(n)) and n.value:
            found = (_Physical * n.value)()
            if dxva2.GetPhysicalMonitorsFromHMONITOR(C.c_void_p(screen), n, found):
                done += sum(bool(dxva2.SetVCPFeature(C.c_void_p(m.handle), C.c_ubyte(POWER), W.DWORD(power))) for m in found)
                dxva2.DestroyPhysicalMonitors(n, found)
        return 1

    _user32.EnumDisplayMonitors(None, None, each, 0)
    return done


def count() -> int:
    return _user32.GetSystemMetrics(80)


def last_input() -> int:
    """When somebody last touched the mouse or keyboard. Keys sent to the game window do not count."""
    info = _LastInput(C.sizeof(_LastInput))
    _user32.GetLastInputInfo(C.byref(info))
    return info.tick


def _cursor() -> tuple[int, int]:
    p = W.POINT()
    _user32.GetCursorPos(C.byref(p))
    return p.x, p.y


def _keys_down() -> set[int]:
    """The keys and mouse buttons that are down, by Windows' number for them."""
    return {v for v in range(1, 255) if _user32.GetAsyncKeyState(v) & 0x8000}


def wait_for_somebody(calm: float = 2.0, busy: float = 15.0, far: int = 250, within: float = 1.0) -> str:
    """Until a key is pressed or the mouse is really moved. A knock on the table is neither. Returns what it was."""
    began = quiet = time.monotonic()
    tick = last_input()
    while time.monotonic() - quiet < calm:  # the hand that started this is still leaving the mouse
        time.sleep(0.05)
        if last_input() != tick:
            tick, quiet = last_input(), time.monotonic()
        if quiet - began > busy:
            return f"关屏后 {busy:.0f} 秒里一直有人在用"
    trail, tick, was = deque(), last_input(), _cursor()
    stuck = _keys_down()  # nobody is there: some mouse and keyboard programs press a key like F22 and never let go of it
    while True:
        time.sleep(0.02)
        down = _keys_down()
        if new := down - stuck:
            return f"按了键盘或鼠标键（{'、'.join(f'0x{v:02X}' for v in sorted(new))}）"
        stuck = down
        now, at = time.monotonic(), _cursor()
        if max(abs(at[k] - was[k]) for k in (0, 1)) > far:  # in one jump: a program, such as the click of a game that wants the cursor
            trail.clear()
        elif last_input() != tick:
            trail.append((now, at))
        tick, was = last_input(), at
        while trail and now - trail[0][0] > within:
            trail.popleft()
        if trail and max(abs(at[k] - p[k]) for _, p in trail for k in (0, 1)) > far:
            return "移动了鼠标"


def dark(log: Path | None = None, delay: float = 3.0) -> None:
    """All monitors off until somebody is there again."""
    keep_awake()
    print(f"{delay:.0f} 秒后关屏，游戏和录制照常。按任意键或明显移动鼠标就亮回来；要是没亮，按显示器的电源键。", flush=True)
    time.sleep(delay)
    began, took = time.strftime("%m-%d %H:%M:%S"), order(STANDBY)
    if took < count():
        print(f"{count()} 台显示器里只有 {took} 台听从命令，其余的请按电源键关。", flush=True)
    why = "程序中断"
    try:
        why = wait_for_somebody()
    finally:  # whatever happens: nobody may be left in the dark
        for _ in range(3):  # a monitor that is just waking up may miss the first order
            if order(ON) >= count():
                break
            time.sleep(1)
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{began} 关屏，{time.strftime('%m-%d %H:%M:%S')} 点亮：{why}\n")


_subscriber = None  # must live as long as Windows may call it


def stay_lit() -> None:
    """Should Windows switch the screens off after all, switch them on again: nothing can be recorded meanwhile."""
    global _subscriber
    if _subscriber:
        return

    def told(_context, _kind, setting) -> int:
        if setting and setting.contents.value == 0:
            print("（Windows 关了屏幕，这样录不到画面，已重新点亮。想关屏请用“关显示器”。）", flush=True)
            _user32.mouse_event(1, 1, 0, 0, 0)
            _user32.mouse_event(1, -1, 0, 0, 0)
        return 0

    _subscriber = _Subscriber(_Told(told), None)
    display = _Guid(0x6FE69556, 0x704A, 0x47A0, (C.c_ubyte * 8)(0x8F, 0x24, 0xC2, 0x8D, 0x93, 0x6F, 0xDA, 0x47))
    C.windll.powrprof.PowerSettingRegisterNotification(C.byref(display), 2, C.byref(_subscriber), C.byref(C.c_void_p()))
