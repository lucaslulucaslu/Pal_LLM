"""What `pal-llm check` says about windows that are fit for a run, and about those that are not."""

import numpy as np
import pytest
from PIL import Image

from pal_llm import check, games, screen
from pal_llm.config import Settings
from pal_llm.kit import Kit


class Window:
    title, pid = "Pal Win95", 0
    stubborn = False

    def __init__(self, title, native, method, direct):
        self.native = native

    def capture_full(self):
        native = (np.random.default_rng(1).integers(0, 64, (200, 320, 3)) * 4).astype(np.uint8)
        return Image.fromarray(native).resize((1024, 768), Image.Resampling.NEAREST)

    def capture(self):
        return self.native(self.capture_full())

    def hold(self):
        if self.stubborn:
            raise RuntimeError("no")

    def release(self):
        pass


def marks(monkeypatch, **what) -> str:
    monkeypatch.setattr(screen, "SingleInstance", lambda name: None)
    monkeypatch.setattr(screen, "GameWindow", type("W", (Window,), what))
    monkeypatch.setattr(check, "sound", lambda pid: (check.GOOD, ""))
    monkeypatch.setattr(check.time, "sleep", lambda s: None)
    return "".join(mark for mark, _ in check.game(Settings()))


@pytest.fixture(autouse=True)
def plain_game(monkeypatch):
    monkeypatch.setattr(games, "load", lambda id: games.GameInfo("toy", "玩具", "Toy"))
    monkeypatch.setattr(games.GameInfo, "kit", lambda self: Kit)


@pytest.mark.parametrize("what, expected", (({}, "✓✓✓✓"), ({"stubborn": True}, "✓✓✗✓")))
def test_the_window(monkeypatch, what, expected):
    assert marks(monkeypatch, **what) == expected


def test_no_window_and_a_game_already_going_on(monkeypatch):
    def missing(title):
        raise RuntimeError("no such window")

    assert marks(monkeypatch, __new__=lambda cls, title, *_: missing(title)) == "✗"

    def taken(name):
        raise screen.AlreadyRunning

    monkeypatch.setattr(screen, "SingleInstance", taken)
    assert [m for m, _ in check.game(Settings())] == [check.NOTE]


@pytest.mark.parametrize("bad, well", ((False, True), (True, False)))
def test_the_verdict(monkeypatch, bad, well):
    said = []
    monkeypatch.setattr(check, "game", lambda s: iter([(check.BAD if bad else check.NOTE, "")]))
    monkeypatch.setattr(check, "claude", lambda s: (check.GOOD, ""))
    monkeypatch.setattr(check, "windows", lambda: (check.GOOD, ""))
    monkeypatch.setattr(check, "disk", lambda s: (check.GOOD, ""))
    assert check.check(Settings(), said.append) is well and ("可以开始" in said[-1]) is well


@pytest.mark.parametrize(
    "levels, loud, mark, word",
    (
        ([], 0.0, check.NOTE, "还没有出过声"),
        ([(1.0, True)], 0.0, check.GOOD, "能录到"),  # muted by the user: the recording takes care of that
        ([(0.5, False)], 0.1, check.GOOD, "能录到"),
        ([(0.5, False)], 0.0, check.NOTE, "静音"),  # silent because another window is in front
    ),
)
def test_the_sound(monkeypatch, levels, loud, mark, word):
    from pal_llm import sound

    class Tap:
        def __init__(self, pid):
            pass

        def packets(self):
            return [(0.0, np.full((480, 2), loud, np.float32))]

        def close(self):
            closed.append(1)

    closed, now = [], iter(np.arange(0, 100, 0.5))
    monkeypatch.setattr(sound, "com_here", lambda: None)
    monkeypatch.setattr(sound, "sliders", lambda pid: levels)
    monkeypatch.setattr(sound, "read", lambda x: x)
    monkeypatch.setattr(sound, "Tap", Tap)
    monkeypatch.setattr(check, "time", type("T", (), {"monotonic": staticmethod(lambda: next(now)), "sleep": staticmethod(lambda s: None)}))
    said = check.sound(0)
    assert said[0] == mark and word in said[1] and len(closed) == (bool(levels) and not levels[0][1])
