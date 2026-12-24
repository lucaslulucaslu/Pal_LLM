"""What `pal-llm check` says about windows that are fit for a run, and about those that are not."""

import numpy as np
import pytest
from PIL import Image

from pal_llm import check, screen
from pal_llm.config import Settings


class Window:
    title, pid = "Pal Win95", 0
    size, spoil, stubborn = (1024, 768), staticmethod(lambda a: a), False

    def __init__(self, title):
        pass

    def capture_full(self):
        native = (np.random.default_rng(1).integers(0, 64, (200, 320, 3)) * 4).astype(np.uint8)
        return Image.fromarray(self.spoil(native)).resize(self.size, Image.Resampling.NEAREST)

    def hold(self):
        if self.stubborn:
            raise RuntimeError("no")

    def release(self):
        pass


def marks(monkeypatch, **what) -> str:
    monkeypatch.setattr(screen, "SingleInstance", lambda: None)
    monkeypatch.setattr(screen, "GameWindow", type("W", (Window,), what))
    monkeypatch.setattr(check, "sound", lambda pid: (check.GOOD, ""))
    monkeypatch.setattr(check.time, "sleep", lambda s: None)
    return "".join(mark for mark, _ in check.game(Settings()))


@pytest.mark.parametrize(
    "what, expected",
    (
        ({}, "✓✓✓✓✓"),
        ({"size": (640, 480)}, "✓✓✓✓✓"),
        ({"size": (1920, 1080)}, "✓✗✓✓✓"),
        ({"spoil": staticmethod(lambda a: np.clip(a * 1.07 + 3, 0, 255).astype(np.uint8))}, "✓✓✗✓✓"),
        ({"stubborn": True}, "✓✓✓✗✓"),
    ),
)
def test_the_window(monkeypatch, what, expected):
    assert marks(monkeypatch, **what) == expected


def test_no_window_and_a_game_already_going_on(monkeypatch):
    def missing(title):
        raise RuntimeError("no such window")

    assert marks(monkeypatch, __new__=lambda cls, title: missing(title)) == "✗"

    def taken():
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
