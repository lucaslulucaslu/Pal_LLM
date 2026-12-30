"""What a run leaves behind: every game frame, everything said, the map as it grows, the journal.

The engineer looks into it to find out what went wrong.
Knows nothing about the particular game: a window to capture, and a kit that may know where the hero is.

    runs/<game>/<time>/game.mkv      frames as the kit makes them, with real timestamps; without loss for pixel graphics
    runs/<game>/<time>/film.mkv      the same in the size of the window, for videos, if the kit wants it (Kit.film)
    runs/<game>/<time>/sound.mka     the game's sound on the same clock (see sound.py)
    runs/<game>/<time>/steps.jsonl   events; "t" is seconds on the same clock as the frames
    runs/<game>/<time>/maps/*.png    the map around the hero, if the kit draws one
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

MS = Fraction(1, 1000)


class RunLog:
    """runs/<time>/: steps.jsonl and every picture the model saw."""

    def __init__(self, runs_dir: Path):
        self.dir = runs_dir / time.strftime("%Y%m%d-%H%M%S")
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._f = (self.dir / "steps.jsonl").open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self.t0 = time.perf_counter()
        self.write("start", time=time.strftime("%Y-%m-%d %H:%M:%S"))

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def write(self, type: str, t: float | None = None, **record) -> None:
        line = json.dumps({"t": round(self.now() if t is None else t, 3), "type": type, **record}, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()


class _Video:
    """One file of moving pictures."""

    FPS = 20

    def __init__(self, path: Path, exact: bool = False, colours: str = "yuv444p"):
        self.exact, self.colours, self._stream, self._last = exact, colours, None, -1
        # Matroska stays playable up to the last cluster if the program is killed.
        self._out = av.open(str(path), "w", options={"cluster_time_limit": "2000"})

    def add(self, f: np.ndarray, t: float) -> None:
        if self._stream is None:
            options = {"crf": "0" if self.exact else "17", "preset": "veryfast", "tune": "zerolatency", "g": "100", "bf": "0"}
            self._stream = self._out.add_stream("libx264rgb" if self.exact else "libx264", rate=self.FPS, options=options)
            c = self._stream.codec_context
            c.height, c.width, c.pix_fmt = f.shape[0] // 2 * 2, f.shape[1] // 2 * 2, "rgb24" if self.exact else self.colours
            c.thread_count = 0 if self.exact else 4
            self._stream.time_base = c.time_base = MS
        c = self._stream.codec_context
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(f[: c.height, : c.width]), format="rgb24")
        if not self.exact:
            frame = frame.reformat(format=self.colours)
        frame.pts, frame.time_base = max(self._last + 1, round(t * 1000)), MS
        self._last = frame.pts
        self._out.mux(self._stream.encode(frame))

    def close(self) -> None:
        if self._stream:
            self._out.mux(self._stream.encode(None))
        self._out.close()


class _Film:
    """The large pictures, written by a thread of their own: the small ones do not wait for them."""

    def __init__(self, path: Path):
        self.lost, self.error = 0, ""
        self._video, self._waiting = _Video(path, colours="yuv420p"), queue.Queue(8)
        self._thread = threading.Thread(target=self._loop, name="film", daemon=True)
        self._thread.start()

    def add(self, picture: Image.Image, t: float) -> None:
        try:
            self._waiting.put_nowait((picture, t))
        except queue.Full:  # the PC has other things to do
            self.lost += 1

    def _loop(self) -> None:
        try:
            while (job := self._waiting.get()) is not None:
                self._video.add(np.asarray(job[0]), job[1])
            self._video.close()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def close(self) -> None:
        if self._thread.is_alive():
            self._waiting.put(None)
        self._thread.join(timeout=10)


class Recorder:
    FPS = _Video.FPS
    MAP_EVERY = 1.0  # s between map pictures while walking

    def __init__(self, window, kit, log: RunLog):
        self.window, self.kit, self.log = window, kit, log
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="recorder", daemon=True)
        self._sound: subprocess.Popen | None = None

    def start(self) -> None:
        self._thread.start()
        if pid := getattr(self.window, "pid", None):
            # A process of its own: Windows drops sound that is not fetched within 30 ms. It ends when its input
            # closes, so also when this program is killed.
            script = Path(__file__).with_name("sound.py")
            self._sound = subprocess.Popen([sys.executable, str(script), str(pid), str(self.log.dir / "sound.mka"), repr(self.log.t0)], stdin=subprocess.PIPE)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        if self._sound:
            self._sound.stdin.close()
            self._sound.wait(timeout=20)

    # --- thread --------------------------------------------------------------
    def _loop(self) -> None:
        try:
            (self.log.dir / "maps").mkdir(exist_ok=True)
            video = _Video(self.log.dir / "game.mkv", self.kit.crisp)
            film = _Film(self.log.dir / "film.mkv") if self.kit.film else None
            try:
                self._record(video, film)
            finally:
                video.close()
                if film:
                    film.close()
                    if film.lost or film.error:
                        self.log.write("error", text=f"film: {film.lost} pictures lost. {film.error}")
        except Exception as e:  # a broken recording must not end the game
            self.error = f"{type(e).__name__}: {e}"
            self.log.write("error", text=f"recorder: {self.error}")
            print(f"\n!! 录制中断（游戏继续）：{self.error}", flush=True)

    def _record(self, video: _Video, film: _Film | None) -> None:
        last = None
        here, map_key, map_t = None, None, -1e9
        due = time.perf_counter()
        while not self._stop.is_set() and not self.window.gone:
            t = self.log.now()
            whole = self.window.capture_full() if film else None
            f = self.kit.native(whole) if film else self.window.capture()
            if last is None or not np.array_equal(f, last):
                last = f
                video.add(f, t)
                if film:
                    film.add(whole, t)
            now, chart = self._ask(self.kit.here), self._ask(self.kit.chart)
            if now != here:
                here = now
                self.log.write("pos", area=now[0] if now else None, pos=now[1] if now else None)
            if chart and chart[0] != map_key and time.perf_counter() - map_t >= self.MAP_EVERY:
                map_key, map_t = chart[0], time.perf_counter()
                self._map(chart[1])
            due = max(due + 1 / self.FPS, time.perf_counter())  # by the clock: every wait takes a little longer than asked for
            self._stop.wait(max(0.001, due - time.perf_counter()))

    _asked = False

    def _ask(self, what):
        """A kit under construction must not end the recording."""
        try:
            return what()
        except Exception as e:
            if not self._asked:
                self._asked = True
                self.log.write("error", text=f"kit, for the recording: {type(e).__name__}: {e}")
            return None

    def _map(self, draw) -> None:
        try:
            picture, info = draw()
        except Exception:  # such as a map that is being enlarged at this very moment
            return
        t = self.log.now()
        name = f"maps/{round(t * 1000):09d}.png"
        Image.fromarray(picture).quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(self.log.dir / name)
        self.log.write("map", t=t, file=name, **info)
