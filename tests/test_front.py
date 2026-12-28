"""input = "stay": the game plays only while it is in front."""

import threading
import time

import pytest

from pal_llm import controls
from pal_llm.screen import GameWindow


@pytest.fixture
def desk(monkeypatch):
    """Window 7 is the game, 3 the user's."""
    d = {"front": 7, "untouched": 0.0, "held": []}
    monkeypatch.setattr(controls, "foreground", lambda: d["front"])
    monkeypatch.setattr(controls, "untouched", lambda: d["untouched"])
    monkeypatch.setattr(controls, "user_plays", lambda own: False)
    monkeypatch.setattr(controls, "_bring", lambda hwnd: d.update(front=hwnd))
    monkeypatch.setattr(controls._u, "IsWindow", lambda h: 1)
    w = GameWindow.__new__(GameWindow)
    w.hwnd, w.hands, w._still = 7, controls.Hands(7, borrow=True, stay=True), None
    w.hands.game = w
    monkeypatch.setattr(controls._u, "HungWindowFromGhostWindow", lambda h: 0)
    w.hold = lambda: (d["held"].append(True), setattr(w, "_still", 1))
    w.release = lambda: (d["held"].append(False), setattr(w, "_still", None))
    d["w"] = w
    return d


def test_it_stands_still_while_the_user_is_elsewhere(desk):
    w = desk["w"]
    threading.Timer(0.2, lambda: desk.update(front=3)).start()
    threading.Timer(0.9, lambda: desk.update(front=7)).start()
    clock, began = w.now(), time.monotonic()
    w.sleep(0.5)
    assert time.monotonic() - began >= 1.0 and w.now() - clock == pytest.approx(0.5, abs=0.15)  # the pause does not count
    assert desk["held"] == [True, False] and len(w.hands.absences) == 1 and w.hands.waited >= 0.5


def test_a_game_that_was_held_stays_held(desk):
    w = desk["w"]
    w._still = 1
    desk["front"] = 3
    threading.Timer(0.3, lambda: desk.update(front=7)).start()
    assert w.hands.leave_to_user()
    assert w.held


def test_it_comes_back_when_nobody_is_there(desk):
    desk.update(front=3, untouched=controls.RETURN + 1)
    assert desk["w"].hands.leave_to_user() and desk["front"] == 7


def test_a_click_on_the_held_game_brings_it_back(desk):
    """No window is in front until the game answers, and it only answers once it is let go."""
    w = desk["w"]
    w.release = lambda: (setattr(w, "_still", None), desk.update(front=7 if desk["front"] == 0 else desk["front"]))
    desk["front"] = 3
    threading.Timer(0.3, lambda: desk.update(front=0)).start()
    began = time.monotonic()
    w.hands.leave_to_user()
    assert desk["front"] == 7 and time.monotonic() - began < 1.0


def test_a_locked_screen_does_not_let_the_game_run_on(desk):
    w = desk["w"]
    ran = [0.0, None]
    w.release = lambda: (setattr(w, "_still", None), ran.__setitem__(1, time.monotonic()))
    w.hold = lambda: (ran.__setitem__(0, ran[0] + (time.monotonic() - ran[1] if ran[1] else 0)), ran.__setitem__(1, None), setattr(w, "_still", 1))
    desk["front"] = 0
    threading.Timer(4.0, lambda: desk.update(front=7)).start()
    w.hands.leave_to_user()
    assert ran[0] < 2.0


def test_in_front_nothing_happens(desk):
    assert not desk["w"].hands.leave_to_user() and not desk["held"]


def test_other_games_play_on_behind(desk):
    desk["front"] = 3
    assert not controls.Hands(7, borrow=True).leave_to_user()


def test_keys_of_other_games_do_not_wait_for_a_user_who_plays(desk, monkeypatch):
    w = desk["w"]
    w.hands = controls.Hands(7, borrow=True)
    desk["front"] = 3
    monkeypatch.setattr(controls, "user_plays", lambda own: pytest.fail("keys need nothing of the user's"))
    monkeypatch.setattr(w.hands, "wake", lambda: None)
    w._ready()
    w.sleep(0.01)


def test_only_games_that_say_so_behave_differently():
    from pal_llm import games

    for id in set(games.known()) - {"baldurs_gate_3"}:
        info = games.load(id)
        assert info.input in ("background", "borrow") and not info.film and not info.aloud and not info.sign
