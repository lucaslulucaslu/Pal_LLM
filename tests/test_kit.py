"""What the program can do in a game it knows nothing about."""

import json

import anyio
import numpy as np
import pytest
from fake_window import FakeWindow
from PIL import Image

from pal_llm import controls, games
from pal_llm.controls import Hands
from pal_llm.journal import SECTIONS, Journal
from pal_llm.kit import Kit
from pal_llm.recorder import RunLog
from pal_llm.shortcuts import Shortcuts
from pal_llm.tools import Toolbox


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setattr("pal_llm.tools.create_sdk_mcp_server", lambda name, version, tools: {t.name: t for t in tools})
    b = Toolbox(Kit(FakeWindow()), Journal(tmp_path / "journal.json"), RunLog(tmp_path / "runs"), 200, Shortcuts(tmp_path / "s.json"))
    b.game = b.server()
    return b


def use(box, tool, **args):
    r = anyio.run(box.game[tool].handler, {"why": "看看", **args})
    return r["content"][0]["text"], len(r["content"]) - 1


def test_keys_that_do_something_and_keys_that_do_not(box):
    win = box.kit.win
    assert "没有变化" in use(box, "press_keys", keys=["x"])[0]
    text, pictures = use(box, "press_keys", keys=["e"])
    assert win.page == 1 and "画面变了" in text and pictures == 1 and win.held


def test_every_page_of_a_talk_can_be_seen(box):
    text, pictures = use(box, "press_keys", keys=["e", "space", "space"], each_picture=True)
    assert pictures == 2, "the pages on one sheet, and the screen as it is now"
    with Image.open(box.log.dir / "frames" / "00001-text0.jpg") as sheet:
        assert sheet.height < 3 * 200, "only the part with the text"


def test_walking_while_a_key_is_held(box):
    win = box.kit.win
    use(box, "hold_keys", keys=["d"], seconds=2)
    assert win.hero == pytest.approx([300, 200], abs=15) and not win.down
    _, pictures = use(box, "hold_keys", keys=["w+a"], seconds=1, pictures=3)
    assert win.hero[1] < 120 and pictures == 2


def test_the_mouse(box):
    win = box.kit.win
    text, pictures = use(box, "point", x=580, y=30)
    assert "变了" in text and pictures == 2 and win.hint  # one from while the cursor was there
    use(box, "click", x=580, y=30)
    use(box, "drag", x=10, y=10, to_x=50, to_y=50)
    use(box, "scroll", x=10, y=10, notches=-2)
    assert [e[0] for e in win.log] == ["click", "drag", "scroll"] and win.pressed == 1
    use(box, "click", x=10, y=10, seconds=1.5)
    use(box, "click", x=10, y=10, seconds=99)
    assert [e[4] for e in win.log if e[0] == "click"] == [0, 1.5, 3]
    before = len(win.log)
    assert "画面外" in use(box, "click", x=5000, y=30)[0] and len(win.log) == before


def test_a_double_click_says_how_far_apart_the_two_were(box, monkeypatch):
    """仙剑三, 20261230-091125, t=94.8: a double click did nothing, and the player could not tell whether the game had got both."""
    win, click = box.kit.win, box.kit.win.click
    monkeypatch.setattr(win, "click", lambda *a: (click(*a), win.sleep(0.25)))
    text, _ = use(box, "click", x=580, y=30, double=True)
    assert "两次按下隔了 0.25 秒" in text and win.pressed == 2, text
    assert "两下" not in use(box, "click", x=580, y=30)[0] and win.pressed == 3


def test_the_game_is_held_while_the_user_plays_another_one(box, monkeypatch, capsys):
    """逸剑风云决: a click took 1041 s and nobody was told why. Now the wait comes first, and it is no part of the action."""
    win, hands, held = box.kit.win, Hands(0, borrow=True), []
    monkeypatch.setattr(win, "hands", hands, raising=False)
    plays = iter([True, True, True, False, False])
    monkeypatch.setattr(controls, "user_plays", lambda own: next(plays))
    monkeypatch.setattr(controls.time, "sleep", lambda s: held.append(win.held))
    win.hold()
    monkeypatch.setattr(hands, "leave_to_user", lambda leave=hands.leave_to_user: leave() and setattr(hands, "waited", 1041.0))
    text, _ = use(box, "click", x=580, y=30)
    assert held == [True, True] and win.pressed == 1 and "没有操作" not in text
    assert capsys.readouterr().out.count("全屏") == 1


def test_a_wait_in_the_middle_of_an_action_is_reported(box, monkeypatch):
    win, hands = box.kit.win, Hands(0)
    monkeypatch.setattr(win, "hands", hands, raising=False)
    click = win.click

    def interrupted(*a, **k):
        hands.waited += 1000
        click(*a, **k)

    monkeypatch.setattr(win, "click", interrupted)
    assert "其中 1000 秒没有操作" in use(box, "click", x=580, y=30)[0]
    assert "没有操作" not in use(box, "press_keys", keys=["e"])[0]
    hands.disturbed = True
    assert "按了鼠标键" in use(box, "press_keys", keys=["e"])[0] and "按了鼠标键" not in use(box, "press_keys", keys=["e"])[0]


def test_unknown_keys_are_not_pressed(box):
    assert "没有叫" in use(box, "press_keys", keys=["e", "win"])[0] and not box.kit.win.log


def test_a_closer_look_leaves_the_game_alone(box):
    t = box.kit.win.t
    text, pictures = use(box, "zoom", x=560, y=20, to_x=620, to_y=50)
    assert "放大了" in text and pictures == 1 and box.kit.win.t == t
    text, pictures = use(box, "zoom", x=5000, y=20, to_x=6000, to_y=50)
    assert "没有放大" in text and pictures == 0


def test_shortcuts_stop_when_nothing_happens_any_more(box):
    steps = [{"tool": "hold_keys", "args": {"keys": ["d"], "seconds": "{秒}"}}]
    use(box, "make_shortcut", name="往右", what="一直往右", steps=steps)
    text, _ = use(box, "run_shortcut", name="往右", times=20, values={"秒": 1})
    assert "画面没有变化" in text and box.kit.win.hero[0] == 620, text
    assert "then" not in json.dumps(box.game["make_shortcut"].input_schema), "nothing is recognised, so there is nothing to expect"


def test_what_opens_and_closes_again_has_done_something(box):
    """Saving a game takes five keys and ends where it began: that was told as having done nothing."""
    save = [{"tool": "press_keys", "args": {"keys": ["e", "space", "space", "space"]}}, {"tool": "press_keys", "args": {"keys": ["e"]}}]
    use(box, "make_shortcut", name="开了又合", what="打开再合上", steps=save)
    text, _ = use(box, "run_shortcut", name="开了又合")
    assert "途中变过" in text and "没起作用" not in text and box.kit.win.page == 1, text
    assert "没有变化" in use(box, "press_keys", keys=["x"])[0]


def test_a_notice_that_a_later_step_closes_is_kept(box):
    """Only the kit of a game knows its notices; here it is any box with a text."""
    box.kit.notice = lambda a, b: a[300, 45, 0] > 30 and b[300, 45, 0] <= 30
    steps = [{"tool": "press_keys", "args": {"keys": ["e"]}}, {"tool": "press_keys", "args": {"keys": ["space", "space", "space"]}}]
    use(box, "make_shortcut", name="看牌子", what="翻东西", steps=steps)
    text, pictures = use(box, "run_shortcut", name="看牌子")
    assert "留了画面" in text and pictures == 2 and box.kit.win.page == 0, text


def test_the_player_is_told_when_it_sees_nothing_new(box):
    said = [use(box, "look")[0] for _ in range(26)]
    assert "没有看到新的画面" in said[-1] + said[-2] and "没有看到新的画面" not in said[5]
    use(box, "press_keys", keys=["e"])
    assert box._news == box.actions, "a box with a text has opened"


def test_the_notes_have_room_for_the_controls(box):
    assert "controls" in SECTIONS and "controls" in json.dumps(box.game["write_journal"].input_schema)


# --- every game there is ------------------------------------------------------------
@pytest.mark.parametrize("id", games.known())
def test_the_kit_of(id, tmp_path):
    info = games.load(id)
    kind = info.kit()
    assert info.manual and set(kind.see(np.zeros((*kind.size[::-1], 3), np.uint8))) == set(kind.facts)
    kit = kind(FakeWindow(kind.native), info, tmp_path)
    tools = kit.tools()
    assert len({t.name for t in tools}) == len(tools)
    for t in tools:
        assert t.label and t.description and set(t.required or ()) <= set(t.props), t.name
        json.dumps(t.props)
    kit.describe(), kit.opening(), kit.situation(), kit.here(), kit.chart(), kit.question()
    assert kit.situation() in {"", *kit.states}


def test_a_new_game(tmp_path, monkeypatch):
    monkeypatch.setattr(games, "FOLDER", tmp_path)
    info = games.create("my_game", '某"游戏"', "Some Game", start="选新游戏")
    assert games.known() == ["my_game"] and info.name == '某"游戏"' and info.grow and "zoom" in info.manual
    text = (tmp_path / "my_game" / "kit.py").read_text(encoding="utf-8")
    space: dict = {}
    exec(text, space)
    assert issubclass(space["Kit"], Kit) and space["Kit"] is not Kit
    for bad in ("My Game", "my_game"):
        with pytest.raises(SystemExit):
            games.create(bad, "x", "x")
