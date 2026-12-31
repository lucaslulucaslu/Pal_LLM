"""The window of a game that is made of films, and its recording.

The usual recorder takes 20 pictures a second of 1280 x 720. Here every picture the window shows is taken as Windows hands it out
(Windows.Graphics.Capture), at its full size and with the time at which it was shown, and the graphics card packs it. The same
pictures serve the player, and a guard looks at each of them: what has to be answered quickly stops the game within a
few hundredths of a second, before the player even knows of it.

    runs/<game>/<time>/game.mkv     1920 x 1080, every new picture with its own time
    runs/<game>/<time>/sound.mka    see listen.py; sound.jsonl: whatever went wrong with it
    steps.jsonl, type "held"        when the game stood still, to the millisecond: what a video leaves out"""

from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import av
import numpy as np
from PIL import Image

from games.rebirth2 import signs
from pal_llm.recorder import RunLog
from pal_llm.screen import GameWindow

US = Fraction(1, 1_000_000)
AGAIN = 0.3  # s without a sign before the same one counts as new
FADE = 0.5  # s until the words of a choice can be read: the line is there before them
SAME = 40  # px: a sign further away than this from the last one is another one
STRIKES = 3  # times the same dot is clicked, if it does not go away
AFTER = 0.25  # s that a click has to make it go away
MANY = 150, 0.08  # the same for what has to be clicked again and again
FADES = 0.6  # s that a dot is still there after it was hit
SOON = 0.03  # s: a click that has to be timed is given away this long before


class Sign(NamedTuple):
    """Something that wants an answer: what, where (px of the picture), and how long it has to be there before it is told."""

    word: str
    x: int = 0
    y: int = 0
    wait: float = FADE


def _inside(hwnd: int) -> tuple[int, int, int, int]:
    """Where the inside of the window lies in a picture of all of it: x, y, width, height."""
    outer, inner, p = W.RECT(), W.RECT(), W.POINT()
    C.windll.dwmapi.DwmGetWindowAttribute(C.c_void_p(hwnd), 9, C.byref(outer), 16)
    C.windll.user32.GetClientRect(C.c_void_p(hwnd), C.byref(inner))
    C.windll.user32.ClientToScreen(C.c_void_p(hwnd), C.byref(p))
    return max(0, p.x - outer.left), max(0, p.y - outer.top), inner.right, inner.bottom


class Guard:
    """Tells when something new has to be answered. `look`: a picture → what is there, None if nothing."""

    def __init__(self, look: Callable[[np.ndarray], Sign | None]):
        self.look, self.on = look, False
        self._known, self._last, self._since, self._told = Sign(""), -1e9, 0.0, False

    def sees(self, t: float, f: np.ndarray) -> str:
        """The word, once, when it has been there long enough to be read. What the player has been told of is not told again."""
        sign, was = self.look(f), self._known
        if not sign:
            return ""
        if sign.word != was.word or abs(sign.x - was.x) + abs(sign.y - was.y) > SAME or t - self._last > AGAIN:
            self._known, self._since, self._told = sign, t, False
        self._last = t
        if self.on and not self._told and t - self._since >= sign.wait:
            self._told = True
            return sign.word
        return ""

    def goes_on(self, since: float, now: float) -> None:
        """The game was held from `since` to `now`: what was there then is still there."""
        if since - self._last < AGAIN:
            self._last, self._since = now, self._since + now - since


class Striker:
    """Clicks every dot and presses the key of every arrow by itself, as long as the player wants it to: there is a second at most
    for each, and the player needs several to think. `where`: a picture → x, y and the key, or None ("": it has to be clicked, signs.MANY: again and again)."""

    def __init__(self, stage: Stage, where: Callable[[np.ndarray], tuple[int, int, str] | None], bar: Callable[[np.ndarray], signs.Bar | None] | None = None):
        self.stage, self.where, self.bar, self.on = stage, where, bar, False
        self.hits: list[dict] = []  # since the player last asked: at, x, y, clicks, seen (when it was last there)
        self._now: dict | None = None
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, name="striker", daemon=True).start()

    def sees(self, t: float, f: np.ndarray) -> None:
        if not self.on:
            return
        if not (d := self.where(f)):
            if self.bar and (b := self.bar(f)):
                self._slides(t, b)
            return
        (x, y, key), now = d, self._now
        if key == signs.MANY and any(h["key"] != key and t - h["seen"] < FADES and abs(x - h["x"]) + abs(y - h["y"]) <= SAME for h in self.hits[-3:]):
            return  # a dot that was hit takes the same colour while it goes
        if now is None or key != now["key"] or abs(x - now["x"]) + abs(y - now["y"]) > SAME or t - now["seen"] > AGAIN:
            self._now = now = {"at": t, "x": x, "y": y, "key": key, "clicks": 0, "seen": t, "next": t}
            self.hits.append(now)
        now["seen"] = t
        strikes, after = MANY if key == signs.MANY else (STRIKES, AFTER)
        if t >= now["next"] and now["clicks"] < strikes:
            now["clicks"], now["next"] = now["clicks"] + 1, t + after
            self._q.put(now)

    def busy(self) -> bool:
        """Is something there now that it answers?"""
        now = self._now
        return self.on and now is not None and time.perf_counter() - now["seen"] < AGAIN

    def _slides(self, t: float, b: signs.Bar) -> None:
        """The marker of a bar: from where it was seen, when will it be in the middle of the part on which a click counts?"""
        now = self._now
        if now is None or now["key"] != signs.SLIDE or b.marker < now["path"][-1][1] - 5 or t - now["seen"] > AGAIN:
            self._now = now = {"at": t, "x": (b.left + b.right) // 2, "y": b.y, "key": signs.SLIDE, "clicks": 0, "seen": t, "path": []}
            self.hits.append(now)
        elif t - now["seen"] > 0.1:  # the game was held: its clock and ours have parted
            now["path"] = []
        now["seen"], now["end"] = t, b.marker
        now["path"] = path = [*now["path"], (t, b.marker)][-12:]
        if now["clicks"] or len(path) < 4 or path[-1][0] - path[0][0] < 0.04:
            return
        speed = np.polyfit(*np.subtract(path, path[-1]).T, 1)[0]
        if speed > 100 and b.marker < b.right:
            when = time.perf_counter() + (now["x"] - b.marker) / speed - self.stage.lag
            if when - time.perf_counter() < SOON:  # there may be no better picture before that
                now["clicks"], now["when"], now["speed"] = 1, when, round(float(speed))
                self._q.put(now)

    def _loop(self) -> None:
        while True:
            d, s = self._q.get(), self.stage
            if d["key"] == signs.SLIDE and not s.held:
                time.sleep(max(0.0, d["when"] - time.perf_counter()))
            if s.held:
                d["clicks"], d["next"] = d["clicks"] - 1, 0.0  # nobody would feel it: once more when the game goes on
                continue
            h, w = s.newest[1].shape[:2]
            s.quick("" if d["key"] in (signs.MANY, signs.SLIDE) else d["key"], d["x"] * 1280 / w - 0.5, d["y"] * 720 / h - 0.5)
            if s.log:
                s.log.write("strike", x=d["x"], y=d["y"], key=d["key"], late=round(time.perf_counter() - d["at"], 3), clicks=d["clicks"])


class Stage(GameWindow):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.newest: tuple[float, np.ndarray] | None = None  # time.perf_counter(), BGRA
        self.film: Film | None = None
        self.note: Callable[..., None] = lambda *a, **k: None  # RunLog.write, once there is a recording
        self.guard: Guard | None = None
        self.striker: Striker | None = None
        self.lag = 0.05  # s from a picture to the click that answers it; Kit.grab corrects it by what it sees
        self.log: RunLog | None = None  # of the recording, if there is one
        self.caught = ""  # what the guard has stopped the game for
        self.came = 0
        self._small = self._size_seen = self._since = None
        self._listen()

    # --- pictures --------------------------------------------------------------
    def _listen(self) -> None:
        try:
            from windows_capture import WindowsCapture
        except ImportError:  # only this game needs it: it is not one of the program's libraries
            raise SystemExit("还缺取画面用的 windows-capture。请这样开始玩：uv run --with windows-capture python -m games.rebirth2.play") from None
        for what, value in ((33, 1), (34, 0xFFFFFFFE)):  # Windows 11 rounds a window's corners, also in its pictures; and no border
            C.windll.dwmapi.DwmSetWindowAttribute(C.c_void_p(self.hwnd), what, C.byref(C.c_uint(value)), 4)
        c = WindowsCapture(cursor_capture=False, draw_border=False, minimum_update_interval=1, window_hwnd=self.hwnd)
        c.frame_handler, c.closed_handler = self._arrived, lambda: None
        self._control = c.start_free_threaded()
        end = time.monotonic() + 5
        while self.newest is None:
            if time.monotonic() > end:
                raise RuntimeError("Windows hands out no pictures of the game's window.")
            time.sleep(0.02)

    def _arrived(self, frame, control) -> None:
        self.came, self._bringer = self.came + 1, threading.get_ident()
        if self._size_seen != (frame.width, frame.height):
            self._size_seen, self._corner = (frame.width, frame.height), _inside(self.hwnd)
        x, y, w, h = self._corner
        a, t = frame.frame_buffer[y : y + h, x : x + w], frame.timespan / 1e7
        small = a[::3, ::4, 1].copy()
        if self._small is not None and small.shape == self._small.shape and np.array_equal(small, self._small):
            return
        self._small, f = small, a.copy()
        self.newest = (t, f)
        if self.film:
            self.film.add(t, f)
        self.hands.look()
        if self.striker and not self.held:
            self.striker.sees(t, f)
        if self.guard and not self.held and (word := self.guard.sees(t, f)):
            self.caught = word
            self.hold()

    def _picture(self) -> Image.Image:
        f = self.newest[1]
        return Image.frombuffer("RGB", (f.shape[1], f.shape[0]), np.ascontiguousarray(f).tobytes(), "raw", "BGRX", 0, 1)

    def capture_full(self) -> Image.Image:
        self.hands.look()
        if self._still is not None:
            return Image.fromarray(self._still)
        if C.windll.user32.IsIconic(self.hwnd):
            self._unminimise()
        return self._picture()

    # --- holding -----------------------------------------------------------------
    def hold(self) -> None:
        with self._eye:
            if self._still is None:
                began = time.perf_counter()
                self._hold.set(True)
                if threading.get_ident() != self._bringer:  # who brings the pictures must not wait for the next one
                    time.sleep(0.03)  # the last picture is still on its way
                self._still = np.asarray(self._picture())
                self._since = began

    def release(self) -> None:
        with self._eye:
            if self._still is not None:
                self.caught = ""
                if self.guard:
                    self.guard.goes_on(self._since, time.perf_counter())
                self._still = None
                self._hold.set(False)
                # Windows may have put the game in front for a blink, when the user closed something else: since then it takes
                # itself for left alone, and no click counts. Said again before the next click or key, it does no harm.
                self.hands._awake = False
                self.note("held", since=self._since, until=time.perf_counter(), front=C.windll.user32.GetForegroundWindow() == self.hwnd)

    def quick(self, key: str, x: float | None, y: float | None) -> None:
        """One key or click, as short as the game notices it, without looking whether the game still stands still."""
        self.hands.wake()
        if key:
            self.hands.down(key)
            time.sleep(0.025)
            self.hands.up(key)
            return
        f = self.newest[1]
        p = int((x + 0.5) * f.shape[1] / 1280), int((y + 0.5) * f.shape[0] / 720)
        self.hands.reach(*p)
        self.hands.button("left", *p, True)
        time.sleep(0.025)
        self.hands.button("left", *p, False)

    def sleep(self, seconds: float) -> None:
        """Wakes up at once when the guard has stopped the game."""
        self.hands.refresh()
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0 and not self.caught:
            time.sleep(min(0.02, left))


class Film:
    """Pictures in, game.mkv out."""

    def __init__(self, path: Path, t0: float):
        self.path, self.t0, self.n, self.lost, self.error = path, t0, 0, 0, None
        self._q: queue.Queue = queue.Queue(maxsize=40)  # 8 MB each; the encoder takes its time to begin
        self._thread = threading.Thread(target=self._loop, name="film", daemon=True)
        self._thread.start()

    def add(self, t: float, f: np.ndarray) -> None:
        try:
            self._q.put_nowait((t - self.t0, f))
        except queue.Full:
            self.lost += 1

    def _loop(self) -> None:
        try:
            with av.open(str(self.path), "w", options={"cluster_time_limit": "2000"}) as out:
                stream, last = None, -1
                while (item := self._q.get()) is not None:
                    t, f = item
                    if stream is None:
                        h, w = f.shape[0] // 2 * 2, f.shape[1] // 2 * 2
                        how = {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "19", "b": "0", "maxrate": "60M", "bufsize": "120M", "bf": "0", "g": "120", "spatial-aq": "1"}
                        stream = out.add_stream("h264_nvenc", rate=60, options=how)
                        c = stream.codec_context
                        c.width, c.height, c.pix_fmt = w, h, "nv12"
                        c.color_range, c.colorspace, c.color_primaries, c.color_trc = 1, 1, 1, 1
                        stream.time_base = c.time_base = US
                    if f.shape[0] < h or f.shape[1] < w or t < 0:
                        continue
                    v = av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:h, :w]), format="bgra").reformat(format="nv12", dst_colorspace="ITU709", dst_color_range="MPEG")
                    v.pts, v.time_base = max(last + 1, round(t * 1e6)), US
                    last = v.pts
                    out.mux(stream.encode(v))
                    self.n += 1
                if stream:
                    out.mux(stream.encode(None))
        except Exception as e:  # a broken recording must not end the game, but whoever watches has to know
            self.error = f"{type(e).__name__}: {e}"

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(30)


class Recorder:
    """In place of pal_llm.recorder.Recorder."""

    def __init__(self, window: Stage, kit, log: RunLog):
        self.window, self.kit, self.log = window, kit, log
        self._sound: subprocess.Popen | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        w, log = self.window, self.log
        script = Path(__file__).with_name("listen.py")
        self._sound = subprocess.Popen([sys.executable, str(script), str(w.pid), str(log.dir / "sound.mka"), repr(log.t0)], stdin=subprocess.PIPE)
        w.log = log
        w.film = Film(log.dir / "game.mkv", log.t0)
        w.film.add(*w.newest)  # nothing new may come for a while
        # front: was the game in front of everything, with the user's own cursor at work in it?
        w.note = lambda type, since, until, front: log.write(type, t=since - log.t0, until=round(until - log.t0, 4), front=front)
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        """Say so, once, when picture or sound is no longer recorded."""
        told, film = set(), self.window.film
        while not self._stop.wait(5):
            sound = self._sound.poll()
            for bad, what in ((film.error, f"画面：{film.error}"), (film.lost > 30, f"画面漏了 {film.lost} 张"), (sound is not None, f"声音程序停了（{sound}）")):
                if bad and what[:3] not in told:
                    told.add(what[:3])
                    self.log.write("error", text=f"recorder: {what}")
                    print(f"\n!! 录制出了问题（游戏继续）：{what}", flush=True)

    def stop(self) -> None:
        self._stop.set()
        film, self.window.film = self.window.film, None
        if film:
            film.close()
            self.log.write("film", pictures=film.n, lost=film.lost, error=film.error)
        if self._sound:
            self._sound.stdin.close()
            self._sound.wait(timeout=20)
