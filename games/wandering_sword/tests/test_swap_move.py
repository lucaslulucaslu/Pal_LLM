"""Changing a move for another of its kind: the small icon above a move is there only while the cursor is on one of the two. Six
tries in a row failed, because the cursor was given back to the user before every click."""

import time

import pytest

from games.wandering_sword.kit import EDGE, Kit, edge
from pal_llm import controls
from pal_llm.screen import GameWindow
from pal_llm.shortcuts import Shortcuts

MOVE, SMALL, HOME = (528, 657), (532, 556), (5, 5)
SWAP = {"x": MOVE[0], "y": MOVE[1], "to_x": SMALL[0], "to_y": SMALL[1]}


class Desk:
    """Stands for Windows and for the game, which looks only at where the real cursor is. `pops`: does a small icon come up at
    all? `deaf`: clicks do nothing. `nudge`: the user moves the mouse by that much when it is put on the move. `shows`: the
    pictures without the small icon, with it, after the click and, if it is another than the first, when the cursor has gone then."""

    def __init__(self, sample, pops=True, deaf=False, nudge=(0, 0), shows=("before", "icon", "done")):
        self.pictures = {n: sample(f"swap_{s}") for n, s in zip(("before", "icon", "done", "after"), shows)}
        self.pops, self.deaf, self.nudge = pops, deaf, nudge
        self.cursor, self.open, self.swapped, self.presses = HOME, False, False, []

    def GetForegroundWindow(self):
        return 99

    def GetAsyncKeyState(self, button):
        return 0

    def GetCursorPos(self, p):
        p = controls.C.cast(p, controls.C.POINTER(controls.W.POINT)).contents
        p.x, p.y = self.cursor

    def ClientToScreen(self, hwnd, p):
        pass

    def SetCursorPos(self, x, y):
        on_move = (x, y) == MOVE
        self.cursor = (x + self.nudge[0], y + self.nudge[1]) if on_move else (x, y)
        near = abs(self.cursor[0] - MOVE[0]) < 20 and abs(self.cursor[1] - MOVE[1]) < 20
        self.open = self.pops and (near or self.open and (x, y) == SMALL)

    def post(self, hwnd, message, w, l):
        if message == 0x201:
            self.presses.append((self.cursor, self.open))
            self.swapped |= self.open and self.cursor == SMALL and not self.deaf
        return 1

    def capture(self):
        if not self.open:
            return self.pictures["after" if self.swapped and "after" in self.pictures else "before"]
        return self.pictures["done" if self.swapped else "icon"]


@pytest.fixture
def desk(sample, monkeypatch):
    def make(**how):
        d = Desk(sample, **how)
        monkeypatch.setattr(controls, "_u", d)
        monkeypatch.setattr(controls, "_post", d.post)
        win = GameWindow.__new__(GameWindow)
        win.hands, win._still, win.release, win._own = controls.Hands(7, True), None, lambda: None, lambda x, y: (x, y)
        win.hands._awake, win.capture = True, d.capture
        return d, Kit(win)

    return make


def run(kit, *steps):
    moves, short = {t.name: t.do for t in kit.tools() if t.move}, Shortcuts()
    made = short.make("换", "", [{"tool": t, "args": a} for t, a in steps], moves, {})
    assert "做好了" in made, made
    text, _, whole = short.run("换", {}, 1, moves, kit)
    return text, whole


@pytest.mark.parametrize("name, at", [("swap_icon", SMALL), ("swap_done", SMALL), ("swap_icon_first", (452, 556)), ("swap_icon_blue", (530, 552)), ("swap_icon_under", (530, 552))])
def test_the_small_icon_is_recognised(sample, name, at):
    for d in (-12, 0, 12):
        assert edge(sample(name), at[0] + d, at[1] + d) > 1.5 * EDGE


@pytest.mark.parametrize("name", ["swap_before", "swap_gone", "swap_blue_cells", "scene_battle", "scene_village", "fight_won"])
def test_there_is_none(sample, name):
    """The lines between blue cells are as clear, but not black outside."""
    assert max(edge(sample(name), x, 554) for x in (452, 530, 611, 690, 770)) < 0.5 * EDGE
    assert edge(sample(name), 3, 3) == edge(sample(name), 1279, 719) == 0


def test_pointing_and_then_clicking_comes_too_late(desk):
    d, kit = desk()
    assert edge(kit.point(*MOVE).pages[0], *SMALL) > EDGE
    kit.click(*SMALL)
    assert d.presses == [(SMALL, False)] and not d.swapped, "as in the recording"


def test_the_move_is_changed_in_one_go(desk):
    d, kit = desk()
    text, whole = run(kit, ("swap_move", SWAP))
    assert whole and d.swapped and d.presses == [(SMALL, True)] and "换过来了" in text, text
    assert d.cursor == HOME


def test_nothing_is_clicked_where_no_small_icon_comes_up(desk):
    d, kit = desk(pops=False)
    rep = kit.swap_move(MOVE, SMALL)
    assert not rep.ok and not d.presses and "没有点" in rep.text and d.cursor == HOME


def test_nothing_is_clicked_when_it_has_gone_on_the_way(desk, monkeypatch):
    d, kit = desk()
    place = d.SetCursorPos
    monkeypatch.setattr(d, "SetCursorPos", lambda x, y: (place(x, y), (x, y) == SMALL and setattr(d, "open", False)))
    rep = kit.swap_move(MOVE, SMALL)
    assert not rep.ok and not d.presses and "收起" in rep.text and d.cursor == HOME


def test_a_click_that_changed_nothing_is_not_called_done(desk):
    d, kit = desk(deaf=True)
    text, whole = run(kit, ("swap_move", SWAP))
    assert not whole and len(d.presses) == 1 and "没换成" in text


def test_the_small_icons_may_go_at_the_click(desk, monkeypatch):
    """The slip had the clicked icon, and it was called not done."""
    monkeypatch.setitem(globals(), "MOVE", (445, 658))
    monkeypatch.setitem(globals(), "SMALL", (454, 556))
    d, kit = desk(shows=("two_before", "two_icons", "two_closed"))
    rep = kit.swap_move(MOVE, SMALL)
    assert d.swapped and rep.ok and rep.acted and "换过来了" in rep.text, rep.text


def test_a_move_let_go_instead_is_not_called_done(desk):
    """Its icon on the slip is another then too: grey, with a number. In "done" the slip has the move that is let go."""
    d, kit = desk(shows=("before", "done", "let_go"))
    rep = kit.swap_move(MOVE, SMALL)
    assert len(d.presses) == 1 and not rep.ok and "没换成" in rep.text, rep.text


@pytest.mark.parametrize("icon, after, at", [("icon", "done", SMALL), ("two_icons", "two_closed", (454, 556))])
def test_the_clicked_icon_is_found_on_the_slip(sample, icon, after, at):
    from games.wandering_sword.kit import LIKE, on_slip

    seen = sample(f"swap_{icon}")
    for d in (-12, 0, 12):
        x, y = at[0] + d, at[1] + d
        assert on_slip(seen, x, y, sample(f"swap_{after}")) > LIKE + 0.1
        assert on_slip(seen, x, y, seen) < LIKE - 0.2


HEART = ("heart_before", "heart_icons", "heart_icons", "heart_done")  # one man's "心法", and the same with the uppermost small icon on the slip


@pytest.fixture
def on_heart(monkeypatch):
    monkeypatch.setitem(globals(), "MOVE", (842, 657))
    monkeypatch.setitem(globals(), "SMALL", (846, 441))


def test_what_is_told_covers_the_small_icons(desk, on_heart):
    """Nothing was clicked, though the icons shone through."""
    d, kit = desk(shows=HEART)
    rep = kit.swap_move(MOVE, SMALL)
    assert d.presses == [(SMALL, True)] and rep.ok and rep.acted and "换过来了" in rep.text, rep.text
    assert d.cursor == HOME and rep.pages[1] is d.pictures["after"]


def test_a_covered_one_that_did_not_change_is_not_called_done(desk, on_heart):
    d, kit = desk(shows=HEART, deaf=True)
    rep = kit.swap_move(MOVE, SMALL)
    assert len(d.presses) == 1 and not rep.ok and "没换成" in rep.text, rep.text


def test_nothing_is_clicked_where_only_words_are(desk, on_heart):
    d, kit = desk(shows=("heart_before", "heart_one", "heart_one"))
    rep = kit.swap_move(MOVE, SMALL)
    assert not rep.ok and not d.presses and "没有看到小图标" in rep.text


@pytest.mark.parametrize("name, x, rows", [
    ("heart_icons", 846, (555, 498, 441)), ("heart_three", 846, (555, 498, 441)), ("heart_waiting", 846, (555, 498, 441)),
    ("heart_one", 846, (555,)), ("heart_none", 846, ()), ("steps_two", 767, (555, 498)), ("told_only", 767, ()),
])  # fmt: skip
def test_covered_icons_are_told_from_words(sample, name, x, rows):
    from games.wandering_sword.kit import COVERED, covered

    f = sample(f"swap_{name}")
    for y in (555, 498, 441):
        for d in (-12, 0, 12):
            share, u, v = covered(f, x + d, y + d)
            assert share > COVERED + 0.05 and abs(u - x) < 3 and abs(v - y) < 3 if y in rows else share < COVERED - 0.05
    assert covered(f, 3, 3)[0] == covered(f, 1279, 719)[0] == 0


def test_the_way_the_user_moves_the_mouse_meanwhile_is_not_lost(desk):
    d, kit = desk(nudge=(6, -3))
    began = time.monotonic()
    assert kit.swap_move(MOVE, SMALL).ok and time.monotonic() - began < 4
    assert d.cursor == (HOME[0] + 6, HOME[1] - 3)


def test_places_outside_the_picture(desk):
    d, kit = desk()
    assert not kit.swap_move(MOVE, (1300, 10)).ok and not d.presses and d.cursor == HOME
