"""Aiming a move: the red cells turn to the cursor a moment after it has come, and not while the button is down. A click, a double
click and one held for a second all came too soon; after `point` the cursor was gone again."""

import time

import pytest

from games.wandering_sword.kit import BY_WAY, Kit
from pal_llm import controls
from pal_llm.screen import GameWindow
from pal_llm.shortcuts import Shortcuts

CELL, HOME = (865, 355), (5, 5)
TURNS = 0.1  # s until the red cells follow


class Desk:
    """Stands for Windows and for the game, with pictures of the fight in which it happened. `nudge`: the user moves the mouse
    by that much while it rests. `last`: where on the field the cursor was last; coming back to that cell turns nothing.
    `turns`: s until the red cells follow."""

    def __init__(self, sample, nudge=(0, 0), last=None, turns=TURNS):
        self.last, self.turns = last, turns
        self.pictures = {n: sample(f"aim_{n}") for n in ("away", "turned", "missed", "struck")}
        self.cursor, self.came, self.nudge, self.pressed, self.end = HOME, 0.0, nudge, None, None

    def GetForegroundWindow(self):
        return 99

    def GetAsyncKeyState(self, button):
        return 0

    def GetCursorPos(self, p):
        p = controls.C.cast(p, controls.C.POINTER(controls.W.POINT)).contents
        moved = self.nudge if self.cursor == CELL and time.monotonic() - self.came > TURNS else (0, 0)
        p.x, p.y = self.cursor[0] + moved[0], self.cursor[1] + moved[1]

    def ClientToScreen(self, hwnd, p):
        pass

    def SetCursorPos(self, x, y):
        if self.cursor[1] > 60 and time.monotonic() - self.came >= TURNS:  # it was on the field, long enough to be noticed
            self.last = self.cursor
        self.cursor, self.came = (x, y), time.monotonic()

    def aim(self):
        same = self.last and abs(self.last[0] - CELL[0]) < 73 and abs(self.last[1] - CELL[1]) < 50
        return self.pressed or ("turned" if self.cursor == CELL and not same and time.monotonic() - self.came >= self.turns else "away")

    def post(self, hwnd, message, w, l):
        if message == 0x201:
            self.pressed = self.aim()
        elif message == 0x202:
            self.end, self.pressed = "struck" if self.pressed == "turned" else "missed", None
        return 1

    def capture(self):
        return self.pictures[self.end or self.aim()]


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


@pytest.mark.parametrize("how", [{}, {"double": True}, {"seconds": 1}])
def test_a_click_comes_too_soon(desk, how):
    d, kit = desk()
    kit.point(*CELL)
    kit.click(*CELL, **how)
    assert d.end == "missed", "as in the recording"


def test_the_red_cells_have_turned_before_the_press(desk):
    d, kit = desk()
    tool = next(t for t in kit.tools() if t.name == "rest_click")
    rep = tool.do({"x": CELL[0], "y": CELL[1]})
    assert d.end == "struck" and rep.ok and "0.5 秒" in rep.text and "画面变了" in rep.text, rep.text
    assert len(rep.pages) == 1 and rep.pages[0] is d.pictures["turned"], "what it pressed on can be seen"
    assert d.cursor == HOME


def test_the_cell_the_cursor_was_on_last(desk):
    """20261225-053214, actions 176, 183, 188 and 193: the red cells stayed where they were, "攻击范围内没有目标"."""
    d, kit = desk(last=CELL)
    assert kit.win.point(*CELL) is d.pictures["away"], "straight there, as in the recording"
    rep = kit.rest_click(*CELL)
    assert d.end == "struck" and rep.pages[0] is d.pictures["turned"] and d.cursor == HOME


def test_pointing_at_the_same_cell_again(desk):
    """20261225-022804, action 46: a drag had ended on that cell, and the red cells stayed where they were."""
    d, kit = desk(last=CELL)
    tool = next(t for t in kit.tools() if t.name == "point")
    for _ in range(2):
        rep = tool.do({"x": CELL[0], "y": CELL[1]})
        assert rep.ok and rep.pages[0] is d.pictures["turned"] and "画面变了" in rep.text, rep.text
        assert d.cursor == HOME and d.end is None, "nothing is clicked"
    assert f"{BY_WAY} 像素" in tool.description


def test_pointing_does_not_lose_the_way_the_user_moves_the_mouse(desk):
    d, kit = desk(nudge=(6, -3))
    kit.point(*CELL)
    assert d.cursor == (HOME[0] + 6, HOME[1] - 3)


@pytest.mark.parametrize("scene, place, stops", [("aim_away", CELL, 2), ("aim_away", (446, 658), 1), ("scene_menu", CELL, 1), ("scene_village", CELL, 1)])
def test_only_on_the_field_of_a_fight_it_goes_by_way_of_another_cell(desk, sample, monkeypatch, scene, place, stops):
    d, kit = desk()
    f, went = sample(scene), []
    monkeypatch.setattr(kit.win, "capture", lambda: f)
    monkeypatch.setattr(d, "SetCursorPos", lambda x, y: (went.append((x, y)), setattr(d, "cursor", (x, y))))
    kit.point(*place)
    assert len(went) == stops + 1 and went[-2:] == [place, HOME], went


@pytest.mark.parametrize("last", [None, CELL])
def test_a_short_drag_on_the_cell_the_cursor_was_on_last(desk, last):
    """20261225-014212, actions 420, 425 and 446: 15 px and less on that cell, and "攻击范围内没有目标". In 39 drags that began on
    another cell the red cells had turned before the press, 0.08 s after the cursor had come."""
    d, kit = desk(last=last, turns=0.05)
    tool = next(t for t in kit.tools() if t.name == "drag")
    rep = tool.do({"x": CELL[0], "y": CELL[1], "to_x": CELL[0] + 2, "to_y": CELL[1] + 10})
    assert d.end == "struck" and rep.ok and d.cursor == HOME, rep.text
    assert f"{BY_WAY} 像素" in tool.description


@pytest.mark.parametrize("scene, a, b, by_way", [
    ("aim_away", CELL, (867, 365), True), ("aim_away", CELL, (790, 355), False), ("aim_away", CELL, (865, 401), False),
    ("aim_away", (446, 658), (450, 660), False), ("scene_menu", CELL, (867, 365), False), ("aim_away", (1300, 355), (1290, 355), False),
])  # fmt: skip
def test_only_a_short_drag_on_the_field_of_a_fight_goes_by_way_of_another_cell(desk, sample, monkeypatch, scene, a, b, by_way):
    d, kit = desk()
    f, went = sample(scene), []
    monkeypatch.setattr(kit.win, "capture", lambda: f)
    monkeypatch.setattr(kit.win, "point", lambda x, y, seconds: went.append((x, y)))
    monkeypatch.setattr(kit.win, "drag", lambda *how: went.append("drag"))
    rep = kit.drag(a, b)
    assert went == [(CELL[0] - BY_WAY, CELL[1])] * by_way + ["drag"] * rep.ok and rep.ok == (a[0] < 1280)


def test_it_can_be_a_step_of_a_shortcut(desk):
    d, kit = desk()
    moves, short = {t.name: t.do for t in kit.tools() if t.move}, Shortcuts()
    made = short.make("放", "", [{"tool": "rest_click", "args": {"x": CELL[0], "y": CELL[1], "rest": 0.3}}], moves, {})
    assert "做好了" in made, made
    text, _, whole = short.run("放", {}, 1, moves, kit)
    assert whole and d.end == "struck", text


def test_nothing_is_clicked_when_the_user_moves_the_mouse(desk):
    d, kit = desk(nudge=(6, -3))
    rep = kit.rest_click(*CELL)
    assert not rep.ok and d.end is None and "没有点" in rep.text
    assert d.cursor == (HOME[0] + 6, HOME[1] - 3), "the way the user has moved it is not lost"


def test_the_rest_has_its_limits(desk, monkeypatch):
    d, kit = desk()
    rests = []
    monkeypatch.setattr(kit.win, "sleep", lambda s: rests.append(s))
    monkeypatch.setattr(kit, "_difference", lambda before: "")
    kit.rest_click(*CELL, 99)
    kit.rest_click(*CELL, 0)
    assert [rests[0], rests[3]] == [3, 0.1]


def test_a_place_outside_the_picture(desk):
    d, kit = desk()
    assert not kit.rest_click(1300, 10).ok and d.end is None and d.cursor == HOME
