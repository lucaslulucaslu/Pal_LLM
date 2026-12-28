import time

from pal_llm.screen import GameWindow
from pal_llm.sign import Sign


def test_it_ends_with_our_program():
    s = Sign(0, "AI 正在思考…")
    s.show(True)
    time.sleep(1)
    assert s._p.poll() is None
    s.close()
    assert s._p.returncode == 0
    s.show(False)  # too late, but no trouble


def test_it_is_told_when_the_game_is_held_and_let_go(monkeypatch):
    import threading

    told = []
    w = GameWindow.__new__(GameWindow)
    w._eye, w._still, w.film = threading.RLock(), None, lambda: 1
    w._hold = type("Hold", (), {"set": lambda self, still: None})()
    w.sign = type("Told", (), {"show": lambda self, held: told.append(held)})()
    w.hold(), w.hold(), w.release(), w.release()
    assert told == [True, False]
