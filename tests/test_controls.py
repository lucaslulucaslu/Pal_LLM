"""Keys and mouse for a game in the background: nobody at the PC may notice more than a twitch of the cursor."""

import ctypes as C
import threading
import time

import pytest
from common import *  # noqa: F403

from pal_llm import controls
from pal_llm.screen import GameWindow


user_plays = controls.user_plays  # the tests get another one, see common.py


class User32:
    """The user's cursor moves along `path` until its end, one point per look; by `nudge` more whenever it was put somewhere."""

    def __init__(self, path, held=0):
        self.path, self.held, self.moves, self.front, self.nudge = list(path), held, [], 99, (0, 0)

    def GetForegroundWindow(self):
        return self.front

    def GetCursorPos(self, p):
        p = C.cast(p, C.POINTER(controls.W.POINT)).contents
        p.x, p.y = self.path.pop(0) if len(self.path) > 1 else self.path[0]

    def GetAsyncKeyState(self, button):
        self.held = max(0, self.held - 1)
        return 0x8000 if self.held else 0

    def SetCursorPos(self, x, y):
        self.moves.append((x, y))
        self.path = [(x + self.nudge[0], y + self.nudge[1])]

    # Nothing fills a screen unless a test says so: two screens side by side, a window in the first one.
    idle, clip, window, zoomed, kind = 0, (0, 0, 5120, 1440), (100, 100, 900, 700), False, "Notepad"

    def GetLastInputInfo(self, p):
        C.cast(p, C.POINTER(controls._LastInput)).contents.tick = 10**6 - 1000 * self.idle

    def GetSystemMetrics(self, i):
        return {78: 5120, 79: 1440}[i]

    def _rect(self, p, r):
        p = C.cast(p, C.POINTER(controls.W.RECT)).contents
        p.left, p.top, p.right, p.bottom = r

    def GetClipCursor(self, p):
        self._rect(p, self.clip)

    def GetWindowRect(self, hwnd, p):
        self._rect(p, self.window)

    def IsZoomed(self, hwnd):
        return self.zoomed

    def GetClassNameW(self, hwnd, name, n):
        name.value = self.kind

    def MonitorFromWindow(self, hwnd, how):
        return 1

    def GetMonitorInfoW(self, m, p):
        s = C.cast(p, C.POINTER(controls._Monitor)).contents.screen
        s.left, s.top, s.right, s.bottom = 0, 0, 2560, 1440

    def ClientToScreen(self, hwnd, p):
        p = C.cast(p, C.POINTER(controls.W.POINT)).contents
        p.x, p.y = p.x + 2700, p.y + 100


@pytest.fixture
def desk(monkeypatch):
    def make(path=((5, 5),), held=0, borrow=True):
        u, sent = User32(path, held), []
        monkeypatch.setattr(controls, "_u", u)
        monkeypatch.setattr(controls, "_now", lambda: 10**6)
        monkeypatch.setattr(controls, "user_plays", user_plays)
        monkeypatch.setattr(controls, "_post", lambda hwnd, *what: sent.append((time.monotonic(), *what)) or 1)
        w = GameWindow.__new__(GameWindow)
        w.hands, w._still, w.release, w._own = controls.Hands(7, borrow), None, lambda: None, lambda x, y: (x, y)
        w.hands._awake = True
        return w, u, sent

    return make


def test_the_cursor_is_borrowed_for_a_moment_and_put_back(desk):
    w, u, sent = desk()
    w.click(30, 40)
    assert u.moves == [(2730, 140), (5, 5)]
    assert [s[1] for s in sent] == [controls.WM_MOUSEMOVE, 0x201, 0x202] and {s[3] for s in sent} == {40 << 16 | 30}
    assert sent[-1][0] - sent[0][0] < 0.15


def test_the_cursor_stays_until_the_game_has_seen_the_button_go_up(desk, monkeypatch):
    """逸剑风云决: a button lit up and nothing happened, now and then. The mount was given up because of it."""
    w, u, sent = desk()
    gone = []
    monkeypatch.setattr(w.hands, "back", lambda was: gone.append(time.monotonic()))
    w.click(30, 40)
    assert 0.03 <= gone[0] - sent[-1][0] < 0.15


def test_a_button_can_be_held_on_request(desk):
    w, u, sent = desk()
    w.click(30, 40, seconds=0.3)
    assert 0.28 <= sent[-1][0] - sent[-2][0] < 0.45 and u.moves[-1] == (5, 5)


@pytest.mark.parametrize("seconds, apart", [(0, 0.24), (0.03, 0.19), (0.3, 0.46)])
def test_the_time_of_a_press_sets_two_clicks_apart(desk, seconds, apart):
    """仙剑三, 20261230-091125, t=94.8: the player wanted to set how far apart the two of a double click are. The manual says how."""
    w, u, sent = desk(borrow=False)
    w.click(30, 40, seconds=seconds)
    w.click(30, 40, seconds=seconds)
    one, two = (s[0] for s in sent if s[1] == 0x201)
    assert apart - 0.02 <= two - one < apart + 0.12


def test_a_game_that_needs_no_cursor_leaves_it_alone(desk):
    w, u, sent = desk(borrow=False)
    w.click(30, 40)
    assert not u.moves and len(sent) == 3


def test_it_waits_until_the_user_leaves_the_mouse_alone(desk):
    w, u, _ = desk(path=[(i, 9) for i in range(30)])
    w.click(1, 1)
    assert u.moves[-1] == (29, 9)  # back to where the user left it, not to where it was at first


def test_the_way_the_user_moves_it_meanwhile_is_not_lost(desk):
    w, u, _ = desk()
    u.nudge = (12, -3)
    w.click(30, 40)
    assert u.moves == [(2730, 140), (17, 2)]


def test_pointing_gives_the_cursor_back_too(desk):
    """It was left there, 259 times in four hours: the user's mouse kept jumping to another screen."""
    w, u, sent = desk()
    seen = []
    w.capture = lambda: seen.append(u.moves[-1]) or "the picture"
    assert w.point(30, 40, 0.01) == "the picture" and seen == [(2730, 140)]  # taken while it was there
    assert u.moves[-1] == (5, 5)


def test_it_waits_for_more_than_a_short_stop(desk):
    w, u, _ = desk()
    t = time.monotonic()
    w.hands._my_turn()
    assert 0.5 <= time.monotonic() - t < 0.9


def test_a_drag_of_the_users_is_not_broken_off(desk):
    w, u, _ = desk(held=60)
    w.click(1, 1)
    assert u.held == 0


def test_a_button_of_the_users_that_may_have_hit_the_game(desk):
    """逸剑风云决: the cursor was only to rest on some goods, and the game asked how many to buy."""
    w, u, _ = desk()
    w.capture = lambda: "the picture"
    w.point(30, 40, 0.01)
    assert not w.hands.disturbed
    w.capture = lambda: setattr(u, "held", 9)
    w.point(30, 40, 0.01)
    assert w.hands.disturbed


def test_a_restless_user_holds_the_game_up_for_seconds_only(desk):
    w, u, _ = desk(path=[(i, 9) for i in range(10**5)])
    t = time.monotonic()
    assert w.hands._my_turn(still=0.1, most=0.3) and 0.3 <= time.monotonic() - t < 0.6
    assert w.hands.waited == pytest.approx(0.2, abs=0.1)


def said(sent):
    return [s[1] for s in sent]


AWAKE = [m for m, _ in controls.AWAKE]


def test_a_game_that_was_left_is_told_that_it_is_the_active_one(desk):
    """逸剑风云决: with another window in front, some buttons did nothing any more, then all keys."""
    w, u, sent = desk()
    w.hands._awake = False
    w.click(30, 40)
    assert said(sent) == [*AWAKE, controls.WM_MOUSEMOVE, 0x201, 0x202]
    w.tap("a", 1)
    assert said(sent)[6:] == [controls.WM_KEYDOWN, controls.WM_KEYUP]  # once is enough


def test_it_is_told_again_after_the_user_was_there(desk):
    w, u, sent = desk()
    u.front = 7
    w.tap("a", 1)
    assert said(sent) == [controls.WM_KEYDOWN, controls.WM_KEYUP]  # it really is in front, and knows
    u.front = 99
    w.tap("a", 1)
    assert said(sent)[2:5] == AWAKE


def test_a_visit_between_two_keys_is_noticed_by_the_recorder(desk):
    w, u, sent = desk()
    u.front = 7
    w.hands.look()  # with every picture
    u.front = 99
    w.tap("a", 1)
    assert said(sent)[:3] == AWAKE


def test_a_held_key_survives_the_loss_of_the_focus(desk):
    w, u, sent = desk()
    w.key_down("w")
    u.front = 7
    w.hands.look()
    u.front = 99
    time.sleep(0.11)
    w.hands.refresh()
    assert said(sent)[1:] == [*AWAKE, controls.WM_KEYDOWN]


def test_real_keys_need_no_such_words(desk):
    w, u, sent = desk()
    controls.FrontHands(7).wake()
    assert not sent


def test_the_real_keyboard_and_mouse_for_games_that_take_nothing_else(desk):
    w, u, _ = desk()
    sent, u.front = [], 7
    u.SendInput = lambda n, i, size: sent.append(n)
    h = controls.FrontHands(7)
    h.down("a")
    h.up("a")
    h.reach(3, 4)
    assert len(sent) == 3 and u.moves == [(2703, 104)]


@pytest.mark.parametrize(
    "what, plays",
    (
        ({}, False),
        ({"window": (0, 0, 2560, 1440)}, True),  # a game without a frame, over the whole screen
        ({"clip": (0, 0, 2560, 1440)}, True),  # a game in a window that keeps the cursor to itself
        ({"window": (0, 0, 2560, 1440), "zoomed": True}, False),  # an ordinary window at its largest, with a taskbar that hides
        ({"window": (0, 0, 2560, 1440), "kind": "WorkerW"}, False),  # the desktop
        ({"window": (0, 0, 2560, 1440), "front": 7}, False),  # the game itself
        ({"window": (0, 0, 2560, 1440), "idle": 400}, False),  # a film that has ended, and nobody there
    ),
)
def test_whether_the_user_plays(desk, what, plays):
    w, u, _ = desk()
    for k, v in what.items():
        setattr(u, k, v)
    assert controls.user_plays(7) is plays


def test_no_cursor_is_borrowed_while_the_user_plays(desk, monkeypatch, capsys):
    """In the middle of a fight in another game nobody may take the mouse, however long that lasts."""
    w, u, sent = desk()
    u.window, naps, sleep = (0, 0, 2560, 1440), [], time.sleep

    def nap(s):
        if s < 1:
            return sleep(s)
        assert not u.moves and not sent
        naps.append(s)
        if len(naps) == 90:  # longer than a restless user is waited for
            u.window = (100, 100, 900, 700)

    now = time.monotonic
    monkeypatch.setattr(controls.time, "sleep", nap)
    monkeypatch.setattr(controls.time, "monotonic", lambda: now() + len(naps))
    w.click(30, 40)
    assert w.hands.waited == pytest.approx(90, abs=1), "it does not count as time to play"
    assert len(naps) == 90 and u.moves == [(2730, 140), (5, 5)] and capsys.readouterr().out.count("全屏") == 1


def test_two_games_never_have_the_cursor_together():
    """Two players in two games that borrow the same cursor."""
    a, b, had = controls._Turn(), controls._Turn(), []

    def other():
        b.take()
        had.append(time.monotonic())
        b.give()

    a.take()
    t = threading.Thread(target=other)
    t.start()
    time.sleep(0.2)
    let_go = time.monotonic()
    assert not had
    a.give()
    t.join(5)
    assert had and had[0] >= let_go


class Shared:
    """One cursor for everybody on the PC, and nobody holds a button."""

    def __init__(self):
        self.at, self.left = (1800, 700), []

    def GetCursorPos(self, p):
        p._obj.x, p._obj.y = self.at

    def SetCursorPos(self, x, y):
        self.at = (x, y)

    def ClientToScreen(self, hwnd, p):
        p._obj.x += 3000

    def GetAsyncKeyState(self, key):
        return 0


def _borrow_together(monkeypatch, rounds=12):
    """Two games that begin to wait at the same moment, again and again. Returns where the cursor is after every round."""
    u, after = Shared(), []
    monkeypatch.setattr(controls, "_u", u)
    monkeypatch.setattr(controls, "user_plays", lambda own: False)
    for _ in range(rounds):
        u.at, go = (1800, 700), threading.Barrier(2)

        def play(x, go=go):
            h = controls.Hands(x, borrow=True)
            go.wait()
            was = h._my_turn(still=0.03)
            time.sleep(0.002)  # both have looked, if nothing keeps them apart
            h._place(x, 100)
            time.sleep(0.02)
            h.back(was)

        both = [threading.Thread(target=play, args=(x,)) for x in (100, 900)]
        [t.start() for t in both]
        [t.join(10) for t in both]
        after.append(u.at)
    return after


def test_the_cursor_comes_home_when_two_games_want_it_at_once(monkeypatch):
    """It ran off to the left: both had seen the same place, and both took the way back off it."""
    assert set(_borrow_together(monkeypatch)) == {(1800, 700)}


def test_a_user_who_never_rests_gets_the_cursor_back_where_they_are_now(desk, monkeypatch):
    """After the longest wait it is taken all the same; the other game may have had it, and the user moved on, in between."""
    w, u, sent = desk()
    places = iter([(5, 5), (400, 300)])
    monkeypatch.setattr(w.hands, "_cursor", lambda: next(places))
    assert w.hands._my_turn(still=9, most=-1) == (400, 300)
