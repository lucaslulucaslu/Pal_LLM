"""What is left of a run."""

import json
import time

import av
import numpy as np
from fake_window import FakeWindow

from pal_llm.kit import Kit
from pal_llm.recorder import Recorder, RunLog


class Small(Kit):
    film = True

    @classmethod
    def native(cls, img):
        return np.asarray(img.reduce(2))


def recorded(kind, tmp_path):
    w = FakeWindow(kind.native)
    log = RunLog(tmp_path)
    rec = Recorder(w, kind(w), log)
    rec.start()
    for _ in range(6):
        w.hero[0] += 20
        time.sleep(0.1)
    rec.stop()
    assert rec.error is None
    assert not [e for x in (log.dir / "steps.jsonl").read_text(encoding="utf-8").splitlines() if (e := json.loads(x))["type"] == "error"]
    return w, log.dir


def pictures(path):
    with av.open(str(path)) as v:
        return [(f.pts, f.to_ndarray(format="rgb24")) for f in v.decode(video=0)]


def test_the_large_picture_is_kept_beside_the_frames(tmp_path):
    w, folder = recorded(Small, tmp_path)
    small, large = pictures(folder / "game.mkv"), pictures(folder / "film.mkv")
    assert len(small) >= 4 and [t for t, _ in small] == [t for t, _ in large]  # the same moments
    assert small[-1][1].shape == w.capture().shape and large[-1][1].shape == np.asarray(w.capture_full()).shape
    assert np.abs(large[-1][1].astype(int) - np.asarray(w.capture_full())).mean() < 4


def test_no_second_film_unless_the_kit_wants_one(tmp_path):
    _, folder = recorded(Kit, tmp_path)
    assert (folder / "game.mkv").exists() and not (folder / "film.mkv").exists()
