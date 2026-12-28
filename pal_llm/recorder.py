"""What a run leaves behind: every game frame, everything said, the map as it grows, the journal.

The engineer looks into it to find out what went wrong.
Knows nothing about the particular game: a window to capture, and a kit that may know where the hero is.

    runs/<game>/<time>/game.mkv      frames as the kit makes them, with real timestamps; without loss for pixel graphics.
                                     With `film` in game.toml: the window's own picture, larger and more often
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


class Recorder:
    FPS = 20
    FILM_FPS = 30  # with `film`; Windows hands a picture over when the game draws the next one, so never more than the game has
    WHERE_EVERY = 0.2  # s between questions to the kit while filming
    MAP_EVERY = 1.0  # s between map pictures while walking

    def __init__(self, window, kit, log: RunLog):
        self.window, self.kit, self.log = window, kit, log
        self.film = getattr(getattr(kit, "info", None), "film", 0)  # height of the video, 0: frames as the kit makes them
        self.aloud = getattr(getattr(kit, "info", None), "aloud", False)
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
            self._sound = subprocess.Popen([sys.executable, str(script), str(pid), str(self.log.dir / "sound.mka"), repr(self.log.t0), *(["aloud"] if self.aloud else [])], stdin=subprocess.PIPE)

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
            # Matroska stays playable up to the last cluster if the program is killed.
            with av.open(str(self.log.dir / "game.mkv"), "w", options={"cluster_time_limit": "2000"}) as out:
                (self._film if self.film else self._record)(out)
        except Exception as e:  # a broken recording must not end the game
            self.error = f"{type(e).__name__}: {e}"
            self.log.write("error", text=f"recorder: {self.error}")
            print(f"\n!! 录制中断（游戏继续）：{self.error}", flush=True)

    def _record(self, out) -> None:
        stream, last, last_pts = None, None, -1
        while not self._stop.is_set() and not self.window.gone:
            began = time.perf_counter()
            t, f = self.log.now(), self.window.capture()
            if last is None or not np.array_equal(f, last):
                if stream is None:
                    exact = self.kit.crisp
                    options = {"crf": "0" if exact else "17", "preset": "veryfast", "tune": "zerolatency", "g": "100", "bf": "0"}
                    stream = out.add_stream("libx264rgb" if exact else "libx264", rate=self.FPS, options=options)
                    c = stream.codec_context
                    c.height, c.width, c.pix_fmt = f.shape[0] // 2 * 2, f.shape[1] // 2 * 2, "rgb24" if exact else "yuv444p"
                    c.thread_count = 0 if exact else 4
                    stream.time_base = c.time_base = MS
                frame = av.VideoFrame.from_ndarray(f[: c.height, : c.width], format="rgb24")
                if not exact:
                    frame = frame.reformat(format="yuv444p")
                frame.pts, frame.time_base = max(last_pts + 1, round(t * 1000)), MS
                last, last_pts = f, frame.pts
                out.mux(stream.encode(frame))
            self._where()
            self._stop.wait(max(0.001, 1 / self.FPS - (time.perf_counter() - began)))
        if stream:
            out.mux(stream.encode(None))

    def _film(self, out) -> None:
        """The same for a large picture. Another thread looks at the window meanwhile, so that no frame waits for the encoder."""
        frames: queue.Queue = queue.Queue(8)
        over = threading.Event()
        eye = threading.Thread(target=self._watch, args=(frames, over), name="recorder's eye", daemon=True)
        eye.start()
        stream, last, last_pts, asked = None, None, -1, -1e9
        try:
            while (got := frames.get()) is not None:
                if isinstance(got, Exception):
                    raise got
                t, f = got
                if last is not None and np.array_equal(f, last):
                    continue
                last = f
                if stream is None:
                    h, w = f.shape[:2]
                    k = min(1.0, self.film / h)
                    # What the engineer's tools make of it again: the frame as the kit has it.
                    small = self.kit.native(Image.fromarray(f[..., 2::-1].copy())).shape
                    self.log.write("film", size=[small[1], small[0]])
                    stream = out.add_stream("libx264", rate=self.FILM_FPS, options={"crf": "18", "preset": "veryfast", "tune": "zerolatency", "g": "100", "bf": "0"})
                    c = stream.codec_context
                    c.width, c.height, c.pix_fmt, c.thread_count = round(w * k) // 2 * 2, round(h * k) // 2 * 2, "yuv420p", 4
                    c.colorspace = c.color_primaries = c.color_trc = 1  # BT.709, what players expect of HD
                    c.color_range = 1
                    stream.time_base = c.time_base = MS
                frame = av.VideoFrame.from_ndarray(f, format="bgra").reformat(c.width, c.height, "yuv420p", dst_colorspace="ITU709", interpolation="AREA")
                last_pts = frame.pts = max(last_pts + 1, round(t * 1000))
                frame.time_base = MS
                out.mux(stream.encode(frame))
                if time.perf_counter() - asked >= self.WHERE_EVERY:
                    asked = time.perf_counter()
                    self._where()
        finally:
            over.set()
        if stream:
            out.mux(stream.encode(None))
        eye.join(timeout=5)

    def _watch(self, frames: queue.Queue, over: threading.Event) -> None:
        """Puts (t, picture) into `frames`; at the end None, or what went wrong. Does nothing else: whoever asks a few ms late
        gets only every other picture of a game that draws 30 in a second."""

        def put(x) -> None:
            while not over.is_set():
                try:
                    return frames.put(x, timeout=0.5)
                except queue.Full:
                    pass

        last = end = None
        try:
            while not self._stop.is_set() and not self.window.gone and not over.is_set():
                began, t = time.perf_counter(), self.log.now()
                f = self.window.film()
                if f is not last:  # a game that is held has the very same one
                    last = f
                    put((t, f))
                if (rest := 1 / self.FILM_FPS - 0.008 - (time.perf_counter() - began)) > 0:  # 8 ms early, to be there for the next one
                    self._stop.wait(rest)
        except Exception as e:
            end = e
        put(end)

    _here, _map_key, _map_t = None, None, -1e9

    def _where(self) -> None:
        now, chart = self._ask(self.kit.here), self._ask(self.kit.chart)
        if now != self._here:
            self._here = now
            self.log.write("pos", area=now[0] if now else None, pos=now[1] if now else None)
        if chart and chart[0] != self._map_key and time.perf_counter() - self._map_t >= self.MAP_EVERY:
            self._map_key, self._map_t = chart[0], time.perf_counter()
            self._map(chart[1])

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
