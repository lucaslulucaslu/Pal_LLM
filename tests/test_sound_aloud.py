import threading
import time

import av
import numpy as np
import pytest

from pal_llm import sound


@pytest.mark.parametrize("aloud", [False, True])
def test_the_slider_is_left_alone_when_recording_aloud(tmp_path, monkeypatch, aloud):
    level, moved = [0.5], []

    class Tap:
        def __init__(self, pid):
            self.n = 0

        def packets(self):
            if self.n < 100:
                self.n += 1
                yield self.n / 100, np.full((480, 2), 0.2 * level[0], np.float32)  # obeys the slider

    monkeypatch.setattr(sound, "Tap", Tap)
    monkeypatch.setattr(sound, "com_here", lambda: None)
    monkeypatch.setattr(sound, "sliders", lambda pid: ["one"])
    monkeypatch.setattr(sound, "read", lambda s: (level[0], False))
    monkeypatch.setattr(sound, "move", lambda s, v, mute: (moved.append(v), level.__setitem__(0, v)))
    monkeypatch.setattr(sound.C.windll.kernel32, "SetPriorityClass", lambda *a: 1)
    ended = threading.Event()
    t = threading.Thread(target=sound.record, args=(1, tmp_path / "s.mka", 0.0, ended, aloud))
    t.start()
    time.sleep(1.5)
    ended.set()
    t.join(5)
    with av.open(str(tmp_path / "s.mka")) as c:
        x = np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)]) / 32767
    assert bool(moved) is not aloud and level == [0.5]  # as it was before
    assert np.median(x[len(x) // 2 :]) == pytest.approx(0.1 if aloud else 0.2, abs=0.002)
