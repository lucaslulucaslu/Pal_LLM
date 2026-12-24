"""Raw material for a video: every game frame, everything said, the map as it grows, the journal.

Nothing is laid out or cut here; video.py does that afterwards, as often as wanted.
Knows nothing about the particular game: a window to capture and a world with area and pos.

    runs/<time>/game.mkv      lossless frames at the game's own resolution, with real timestamps
    runs/<time>/sound.mka     the game's sound on the same clock (see sound.py)
    runs/<time>/steps.jsonl   events; "t" is seconds on the same clock as the frames
    runs/<time>/maps/*.png    the stitched map around the hero
"""

from __future__ import annotations

import json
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
    MAP_EVERY = 1.0  # s between map pictures while walking
    MAP_SIZE = (1280, 800)  # native pixels around the hero, larger than the video shows, so it can scroll

    def __init__(self, window, world, log: RunLog):
        self.window, self.world, self.log = window, world, log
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
            # Matroska stays playable up to the last cluster if the program is killed.
            with av.open(str(self.log.dir / "game.mkv"), "w", options={"cluster_time_limit": "2000"}) as out:
                self._record(out)
        except Exception as e:  # a broken recording must not end the game
            self.error = f"{type(e).__name__}: {e}"
            self.log.write("error", text=f"recorder: {self.error}")
            print(f"\n!! 录制中断（游戏继续）：{self.error}", flush=True)

    def _record(self, out) -> None:
        stream, last, last_pts = None, None, -1
        here, map_key, map_t = None, None, -1e9
        while not self._stop.is_set():
            began = time.perf_counter()
            t, f = self.log.now(), self.window.capture()
            if last is None or not np.array_equal(f, last):
                if stream is None:
                    stream = out.add_stream("libx264rgb", rate=self.FPS, options={"crf": "0", "preset": "veryfast", "tune": "zerolatency", "g": "100", "bf": "0"})
                    c = stream.codec_context
                    c.height, c.width, c.pix_fmt = f.shape[0], f.shape[1], "rgb24"
                    stream.time_base = c.time_base = MS
                frame = av.VideoFrame.from_ndarray(f, format="rgb24")
                frame.pts, frame.time_base = max(last_pts + 1, round(t * 1000)), MS
                last, last_pts = f, frame.pts
                out.mux(stream.encode(frame))
            area, pos = self.world.area, self.world.pos
            now = (area.id, pos) if area else None
            if now != here:
                here = now
                self.log.write("pos", area=now[0] if now else None, pos=now[1] if now else None)
            if area:
                key = (*now, len(area.visited), len(area.blocked), len(area.marks), len(area.exits), area.name)
                if key != map_key and time.perf_counter() - map_t >= self.MAP_EVERY:
                    map_key, map_t = key, time.perf_counter()
                    self._map(area, pos)
            self._stop.wait(max(0.001, 1 / self.FPS - (time.perf_counter() - began)))
        if stream:
            out.mux(stream.encode(None))

    def _map(self, area, pos) -> None:
        try:
            crop, info = area.snapshot(pos, self.MAP_SIZE)
        except (ValueError, IndexError, RuntimeError):  # the map is being enlarged at this very moment
            return
        t = self.log.now()
        name = f"maps/{round(t * 1000):09d}.png"
        Image.fromarray(crop).quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(self.log.dir / name)
        names = {i: a.name or a.label for i, a in list(self.world.areas.items())}
        self.log.write("map", t=t, file=name, area=area.id, label=area.name, pos=pos, names={i: names[i] for _, i in info["exits"] if i in names}, **info)
