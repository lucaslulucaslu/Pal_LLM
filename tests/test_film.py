"""A video larger than what the player sees."""

import time
from types import SimpleNamespace

import av
import numpy as np
from PIL import Image

from engineer import lab
from pal_llm.kit import Kit
from pal_llm.recorder import Recorder, RunLog


class Window:
    """1920x1080, a bar walks over a coloured ground."""

    gone, pid = False, None

    def __init__(self, broken=False):
        self.n, self.broken = 0, broken

    def film(self):
        self.n += 1
        if self.broken and self.n > 3:
            raise RuntimeError("no picture")
        f = np.empty((1080, 1920, 4), np.uint8)
        f[:] = (40, 90, 200, 255)  # BGRA
        f[:, 10 * self.n % 1900 :][:, :20] = 255
        return f


def film(tmp_path, window, height=1080, seconds=1.0):
    log = RunLog(tmp_path)
    rec = Recorder(window, Kit(window, SimpleNamespace(film=height)), log)
    rec.start()
    time.sleep(seconds)
    rec.stop()
    assert not rec._thread.is_alive()
    return rec, log.dir


def test_the_video_is_large_and_the_engineer_sees_what_the_player_saw(tmp_path, monkeypatch):
    rec, run = film(tmp_path, Window())
    assert rec.error is None
    with av.open(str(run / "game.mkv")) as c:
        frames = list(c.decode(video=0))
    assert (frames[0].width, frames[0].height, frames[0].format.name) == (1920, 1080, "yuv420p")
    assert len(frames) >= 8 and all(a.pts < b.pts for a, b in zip(frames, frames[1:]))
    monkeypatch.setattr(lab, "RUNS", tmp_path)
    for f in (lab.frame(run.name, 0.5), next(lab.frames(run.name, 0, 1))[1]):
        assert f.shape == (720, 1280, 3)
        assert np.abs(np.median(f, (0, 1)) - (200, 90, 40)).max() <= 4  # the colours come back as they were


def test_a_larger_window_is_shrunk(tmp_path):
    _, run = film(tmp_path, Window(), 720, 0.4)
    with av.open(str(run / "game.mkv")) as c:
        f = next(c.decode(video=0))
    assert (f.width, f.height) == (1280, 720)


def test_a_window_that_fails_ends_only_the_recording(tmp_path):
    rec, run = film(tmp_path, Window(broken=True), seconds=0.6)
    assert "no picture" in rec.error
    with av.open(str(run / "game.mkv")) as c:
        assert sum(1 for _ in c.decode(video=0)) >= 1
