import ctypes as C

import pytest

from pal_llm import monitors


class Clock:
    """Time that only passes while the program sleeps."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def strftime(self, _):
        return "12-22 22:30:00"


@pytest.fixture
def desk(monkeypatch):
    """Two monitors, and a mouse whose place depends on the time: desk.mouse(t) -> x."""

    class Desk:
        orders, takes, mouse, key = [], None, staticmethod(lambda t: 0), staticmethod(lambda t: False)

    d, clock = Desk(), Clock()
    d.orders, d.clock = [], clock
    monkeypatch.setattr(monitors, "time", clock)
    monkeypatch.setattr(monitors, "keep_awake", lambda: None)
    monkeypatch.setattr(monitors, "count", lambda: 2)
    monkeypatch.setattr(monitors, "order", lambda power: d.orders.append(power) or (next(d.takes) if d.takes else 2))
    monkeypatch.setattr(monitors, "_cursor", lambda: (d.mouse(clock.now), 0))
    monkeypatch.setattr(monitors, "last_input", lambda: d.mouse(clock.now))
    monkeypatch.setattr(monitors, "_keys_down", lambda: {0x41} if d.key(clock.now) else set())
    return d


def test_monitors_go_dark_until_somebody_presses_a_key(desk, tmp_path):
    desk.key = lambda t: t > 60
    monitors.dark(tmp_path / "dark.log")
    assert desk.orders == [monitors.STANDBY, monitors.ON] and desk.clock.now > 60
    assert "按了键盘" in (tmp_path / "dark.log").read_text("utf-8")


def test_a_key_that_is_stuck_is_nobody(desk, monkeypatch):
    """F22 was down all the time, and the monitors came on again after two seconds."""
    monkeypatch.setattr(monitors, "_keys_down", lambda: {0x85} | ({0x0D} if desk.clock.now > 60 else set()))
    assert "0x0D" in monitors.wait_for_somebody() and desk.clock.now > 60


def test_a_knock_on_the_table_does_not_light_the_monitors(desk):
    # The hand leaves the mouse at first; a knock at 30 s; slow drift all the time; a real move at 90 s.
    desk.mouse = lambda t: int(min(t, 5) * 200 + (40 if 30 < t < 30.2 else 0) + t + max(0, t - 90) * 2000)
    monitors.wait_for_somebody(calm=0.5)
    assert 90 < desk.clock.now < 91


def test_a_game_that_borrows_the_cursor_does_not_light_the_monitors(desk, monkeypatch):
    """逸剑风云决 takes it to the right screen for every click, 60 ms each, now near, now far. At 90 s somebody comes."""
    def cursor():
        t = desk.clock.now
        if t % 5 < 0.06 and t > 5:
            return (200, 0) if t % 10 < 5 else (-200, 0) if t % 15 < 5 else (3000, 400)
        return max(0, int((t - 90) * 2000)), 0

    monkeypatch.setattr(monitors, "_cursor", cursor)
    monkeypatch.setattr(monitors, "last_input", lambda: max(0, int((desk.clock.now - 90) * 1000)))
    assert monitors.wait_for_somebody(calm=0.5) == "移动了鼠标"
    assert 90 < desk.clock.now < 91


def test_nobody_is_left_in_the_dark(desk, monkeypatch, tmp_path):
    def broken():
        raise RuntimeError

    desk.key = lambda t: t > 20
    monitors.dark(tmp_path / "not there yet" / "dark.log")
    assert desk.orders[-1] == monitors.ON and (tmp_path / "not there yet" / "dark.log").exists()
    monkeypatch.setattr(monitors, "wait_for_somebody", broken)
    with pytest.raises(RuntimeError):
        monitors.dark()
    assert desk.orders[-2:] == [monitors.STANDBY, monitors.ON]


def test_somebody_who_goes_on_working_gets_the_light_back(desk):
    desk.mouse = lambda t: int(t * 100)
    assert "一直有人在用" in monitors.wait_for_somebody()
    assert desk.clock.now < 20


def test_a_monitor_that_misses_the_order_is_asked_again(desk, capsys):
    desk.takes, desk.key = iter([1, 1, 2]), lambda t: t > 20
    monitors.dark()
    assert desk.orders == [monitors.STANDBY, monitors.ON, monitors.ON]
    assert "只有 1 台" in capsys.readouterr().out


def test_windows_switching_the_screens_off_is_undone(monkeypatch):
    moves = []

    class Fake:
        def __getattr__(self, name):
            return lambda *a: moves.append(name)

    monkeypatch.setattr(monitors, "_user32", Fake())
    monkeypatch.setattr(monitors, "_subscriber", None)
    monkeypatch.setattr(monitors.C.windll, "powrprof", Fake())
    monitors.stay_lit()
    moves.clear()
    for state in (1, 2):
        monitors._subscriber.call(None, 0, C.pointer(monitors._Setting(value=state)))
    assert not moves
    monitors._subscriber.call(None, 0, C.pointer(monitors._Setting(value=0)))
    assert moves == ["mouse_event"] * 2
