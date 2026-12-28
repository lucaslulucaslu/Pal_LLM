"""Record the sound of one program, and only that one, without hearing it.

Windows hands out the sound of a single process (WASAPI process loopback), but after its slider in the
volume mixer: a muted program records as silence. So the slider goes down to a level nobody can hear and the
recording is amplified by the same factor. The audio engine works in 32-bit floats, so nothing is lost.
Some games have sound that does not obey the slider, and amplified it would be a roar: `aloud` in game.toml leaves the slider
alone and records what is played, as loud as it is.

    runs/<time>/sound.mka     FLAC; timestamps on the same clock as game.mkv
"""

from __future__ import annotations

import ctypes as C
import os
import threading
import time
import uuid
from ctypes import wintypes as W
from fractions import Fraction
from pathlib import Path

import av

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy sets aside 600 MB for its threads otherwise
import numpy as np  # noqa: E402

RATE = 48000
SILENT = 0.001  # -60 dB on the program's slider


class GUID(C.Structure):
    _fields_ = [("raw", C.c_ubyte * 16)]

    def __init__(self, text: str):
        super().__init__((C.c_ubyte * 16)(*uuid.UUID(text).bytes_le))


UNKNOWN = "00000000-0000-0000-c000-000000000046"
AGILE = "94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90"
DONE = "41d949ab-9862-444a-80f6-c261334da5eb"
CLIENT = "1cb9ad4c-dbfa-4c32-b178-c2f568a703b2"
CAPTURE = "c8adbd64-e71e-48a0-a4de-185c395cd317"
ENUMERATOR, ENUMERATOR_CLASS = "a95664d2-9614-4f35-a746-de8db63617e6", "bcde0395-e52f-467c-8e3d-c4579291692e"
SESSIONS = "77aa99a0-1bd6-484f-8bc7-2c654c9a9b6f"
SESSION = "bfb7ff88-7239-4fc9-8fa2-07c950be9c6d"
SLIDER = "87ce5498-68d6-44e5-9215-6da47ef883d8"


def _check(hr: int, what: str) -> None:
    if hr < 0:
        raise OSError(f"{what}: 0x{hr & 0xFFFFFFFF:08X}")


class Com:
    """A COM interface pointer; methods are called by their place in the table."""

    def __init__(self, p: C.c_void_p):
        self.p = p

    def __call__(self, index: int, what: str, *args) -> None:
        table = C.cast(self.p, C.POINTER(C.POINTER(C.c_void_p)))[0]
        kinds = [type(a) if isinstance(a, C._SimpleCData) else C.c_void_p for a in args]
        f = C.WINFUNCTYPE(C.c_long, C.c_void_p, *kinds)(table[index])
        _check(f(self.p, *[a if isinstance(a, C._SimpleCData) else C.cast(a, C.c_void_p) for a in args]), what)

    def get(self, index: int, what: str, *args) -> Com:
        """Call a method whose last argument receives an interface."""
        out = C.c_void_p()
        self(index, what, *args, C.byref(out))
        return Com(out)

    def query(self, iid: str) -> Com:
        return self.get(0, "QueryInterface", C.byref(GUID(iid)))

    def __del__(self):
        if self.p:
            try:
                self(2, "Release")
            except Exception:  # the interpreter is shutting down
                pass


class _Done:
    """The object Windows calls when the capture client is ready."""

    def __init__(self):
        self.ready = threading.Event()
        known = {bytes(GUID(i).raw) for i in (UNKNOWN, AGILE, DONE)}
        query_t = C.WINFUNCTYPE(C.c_long, C.c_void_p, C.POINTER(C.c_ubyte * 16), C.POINTER(C.c_void_p))
        count_t = C.WINFUNCTYPE(C.c_ulong, C.c_void_p)
        call_t = C.WINFUNCTYPE(C.c_long, C.c_void_p, C.c_void_p)

        def query(this, iid, out):
            ok = bytes(iid[0]) in known
            out[0] = this if ok else None
            return 0 if ok else -2147467262  # E_NOINTERFACE

        def call(this, op):
            self.ready.set()
            return 0

        # Kept as attributes: they must outlive the call.
        self._calls = query_t(query), count_t(lambda this: 2), count_t(lambda this: 1), call_t(call)
        self._table = (C.c_void_p * 4)(*[C.cast(f, C.c_void_p) for f in self._calls])
        self._object = C.c_void_p(C.addressof(self._table))
        self.p = C.c_void_p(C.addressof(self._object))


class _Format(C.Structure):
    _pack_ = 1
    _fields_ = [("tag", W.WORD), ("channels", W.WORD), ("rate", W.DWORD), ("bytes", W.DWORD), ("block", W.WORD), ("bits", W.WORD), ("extra", W.WORD)]


class _Target(C.Structure):
    _fields_ = [("kind", C.c_int), ("pid", W.DWORD), ("mode", C.c_int)]


class _Variant(C.Structure):
    _fields_ = [("vt", C.c_ushort), ("pad", C.c_ushort * 3), ("size", C.c_ulong), ("data", C.c_void_p)]


def com_here() -> None:
    C.windll.ole32.CoInitializeEx(None, 0)


def sliders(pid: int) -> list[Com]:
    """The program's sliders in the volume mixer, one for each output device it uses."""
    out, p = [], C.c_void_p()
    _check(C.windll.ole32.CoCreateInstance(C.byref(GUID(ENUMERATOR_CLASS)), None, 23, C.byref(GUID(ENUMERATOR)), C.byref(p)), "device list")
    devices, n = Com(p).get(3, "devices", C.c_int(0), C.c_ulong(1)), C.c_uint()
    devices(3, "device count", C.byref(n))
    for i in range(n.value):
        found = devices.get(4, "device", C.c_uint(i)).get(3, "mixer", C.byref(GUID(SESSIONS)), C.c_ulong(23), C.c_void_p()).get(5, "mixer entries")
        count = C.c_int()
        found(3, "mixer entry count", C.byref(count))
        for k in range(count.value):
            entry, owner = found.get(4, "mixer entry", C.c_int(k)).query(SESSION), C.c_ulong()
            entry(14, "owner", C.byref(owner))
            if owner.value == pid:
                out.append(entry.query(SLIDER))
    return out


def read(slider: Com) -> tuple[float, bool]:
    level, mute = C.c_float(), C.c_int()
    slider(4, "read volume", C.byref(level))
    slider(6, "read mute", C.byref(mute))
    return level.value, bool(mute.value)


def move(slider: Com, level: float, mute: bool) -> None:
    slider(3, "set volume", C.c_float(level), C.c_void_p())
    slider(5, "set mute", C.c_int(mute), C.c_void_p())


class Tap:
    """The sound of one process as float samples with the time each packet was made (time.perf_counter)."""

    def __init__(self, pid: int):
        target = _Target(1, pid, 0)  # process loopback, child processes included
        variant = _Variant(vt=65, size=C.sizeof(target), data=C.addressof(target))
        done, op = _Done(), C.c_void_p()
        _check(C.windll.mmdevapi.ActivateAudioInterfaceAsync(C.c_wchar_p("VAD\\Process_Loopback"), C.byref(GUID(CLIENT)), C.byref(variant), done.p, C.byref(op)), "process sound")
        if not done.ready.wait(5):
            raise OSError("process sound: no answer from Windows")
        hr, p = C.c_long(), C.c_void_p()
        Com(op)(3, "process sound", C.byref(hr), C.byref(p))
        _check(hr.value, "process sound")
        self._client = Com(p)
        fmt = _Format(3, 2, RATE, RATE * 8, 8, 32, 0)
        flags = 0x00020000 | 0x80000000 | 0x08000000  # loopback, convert to this format
        self._client(3, "sound format", C.c_int(0), C.c_ulong(flags), C.c_longlong(20_000_000), C.c_longlong(0), C.byref(fmt), C.c_void_p())
        self._capture = self._client.get(14, "sound capture", C.byref(GUID(CAPTURE)))
        self._client(10, "start sound")

    def packets(self):
        """Everything that has come in since the last call: (time, samples x 2)."""
        while True:
            n = C.c_uint()
            self._capture(5, "next packet", C.byref(n))
            if not n.value:
                return
            data, flags, pos, made = C.c_void_p(), C.c_ulong(), C.c_ulonglong(), C.c_ulonglong()
            self._capture(3, "packet", C.byref(data), C.byref(n), C.byref(flags), C.byref(pos), C.byref(made))
            x = np.zeros((n.value, 2), np.float32)
            if not flags.value & 2 and data.value:
                C.memmove(x.ctypes.data, data, x.nbytes)
            self._capture(4, "packet done", n)
            yield made.value / 1e7, x

    def close(self) -> None:
        self._client(11, "stop sound")


class Track:
    """sound.mka. Sample n belongs to second n / RATE of the recording's clock, whatever was lost on the way."""

    SLACK = RATE // 100

    def __init__(self, path: Path, t0: float):
        self._out = av.open(str(path), "w", options={"cluster_time_limit": "2000"})
        self._stream = self._out.add_stream("flac", rate=RATE, layout="stereo", format="s16")
        self.t0, self.n, self.missing = t0, 0, 0

    def add(self, made: float, x: np.ndarray) -> None:
        late = round((made - self.t0) * RATE) - self.n
        if late > self.SLACK:
            if self.n:
                self.missing += late
            while late > 0:
                k = min(late, RATE)
                self._write(np.zeros((k, 2), np.float32))
                late -= k
        elif late < -self.SLACK:
            x = x[-late:]
        self._write(x)

    def _write(self, x: np.ndarray) -> None:
        if len(x):
            data = (np.clip(x, -1, 1) * 32767).round().astype(np.int16)
            frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s16", layout="stereo")
            frame.sample_rate, frame.pts, frame.time_base = RATE, self.n, Fraction(1, RATE)
            self._out.mux(self._stream.encode(frame))
            self.n += len(x)

    def close(self) -> None:
        self._out.mux(self._stream.encode(None))
        self._out.close()


def record(pid: int, path: Path, t0: float, ended: threading.Event, aloud: bool = False) -> None:
    com_here()
    C.windll.kernel32.SetPriorityClass(C.c_void_p(-1), 0x80)  # Windows keeps unread sound for only 30 ms
    held, lock = [], threading.Lock()
    tap = Tap(pid)

    def listen() -> None:
        nonlocal tap
        com_here()
        while not ended.is_set():
            try:
                tap = tap or Tap(pid)
                for packet in tap.packets():
                    with lock:
                        held.append(packet)
            except OSError as e:  # start again; the track fills the gap with silence
                if tap:
                    print(f"（声音断了，正在重新接上：{e}）", flush=True)
                tap = None
                ended.wait(2)
            time.sleep(0.005)

    def look() -> float:
        """The slider's level. A muted program cannot be recorded, so it is made inaudible instead."""
        if aloud:
            return 1.0
        level = 0.0
        for s in sliders(pid):
            v, mute = read(s)
            if mute or v < SILENT / 2:
                move(s, SILENT, False)
                v = SILENT
            level = max(level, v)
        return level or SILENT

    first = [] if aloud else [(s, read(s)) for s in sliders(pid)]
    for s, _ in first:
        move(s, SILENT, False)
    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    track, before = Track(path, t0), 1.0 if aloud else SILENT
    try:
        while True:
            last = ended.wait(0.5)
            with lock:
                new, held[:] = held[:], []
            now = look()
            # Somebody moved the slider: half a second too quiet is better than a roar.
            level = max(before, now)
            for made, x in new:
                track.add(made, x / level)
            before = now
            if last:
                break
    finally:
        listener.join(2)
        track.close()
        for s, (level, mute) in first:
            move(s, level, mute)
        if track.missing > RATE:
            print(f"（声音漏了 {track.missing / RATE:.1f} 秒，已用静音补上）", flush=True)


def main() -> None:
    """sound.py <process id> <file> <time 0 of the recording> [aloud]; ends when its input closes."""
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    ended = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.read(), ended.set()), daemon=True).start()
    try:
        record(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), ended, "aloud" in sys.argv[4:])
    except Exception as e:  # the picture and the game go on without sound
        print(f"\n!! 声音没有录（游戏和画面继续）：{type(e).__name__}: {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
