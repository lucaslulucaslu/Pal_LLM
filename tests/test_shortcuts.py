"""Tools the player makes for itself, and messages to the engineer."""

import json

import anyio
import pytest
from fake_fight import FakeFight
from fake_game import FakeWindow

from pal_llm.game import Game
from pal_llm.journal import Journal
from pal_llm.problems import Problems
from pal_llm.recorder import RunLog
from pal_llm.shortcuts import Shortcuts, repeated
from pal_llm.tools import MOVES, Toolbox
from pal_llm.world import World


@pytest.fixture
def box(tmp_path):
    game = Game(FakeWindow(), World())
    b = Toolbox(game, Journal(tmp_path / "journal.json"), RunLog(tmp_path / "runs"), 100, Shortcuts(tmp_path / "shortcuts.json"), Problems(tmp_path / "problems.jsonl"))
    b.server()
    return b


def step(tool, then=None, **args):
    return {"tool": tool, "args": args, **({"then": then} if then else {})}


def make(box, name, *steps):
    return box.shortcuts.make(name, "test", list(steps), box.moves)


def use(box, name, times=1, **values):
    return box._run_shortcut({"name": name, "times": times, "values": values})


def test_every_move_can_be_used(box):
    assert set(box.moves) == set(MOVES)


def test_search_a_shelf_until_the_wall(box):
    win = box.game.win
    win.free[1] -= {(1, r) for r in range(-8, 9)} | {(0, 5)}
    win.talkers = {(1, 2): [1], (1, 3): [2]}
    make(box, "shelf", step("interact", direction="up"), step("walk_steps", direction="right", steps=1))
    r = use(box, "shelf", 20)
    assert win.pos == (0, 4) and len(r.pages) == 2 and "人没有走动" in r.text and "完整做了 4 遍" in r.text, r.text
    assert box.shortcuts.all["shelf"]["stopped"] == 0


def test_a_fight_ends_it(box):
    win = box.game.win
    make(box, "go", step("walk_steps", direction="right", steps=2), step("wait", seconds=1), step("walk_steps", direction="left", steps=2))
    walk = box.moves["wait"]
    box.moves["wait"] = lambda a: (setattr(win, "fight", FakeFight()), walk(a))[1]
    r = use(box, "go", 3)
    assert "第 1 遍第 2 步" in r.text and "进了战斗" in r.text and not r.ok, r.text
    assert box.shortcuts.all["go"]["stopped"] == 1


def test_the_same_round_until_the_fight_is_over(box):
    win = box.game.win
    box.game.walk_steps("up", 1)
    win.fight = FakeFight(enemies=((40, 60, 80),), blow=1)
    attack = {"act": "attack"}
    make(box, "round", step("battle_orders", orders=[attack, attack]))
    r = use(box, "round", 10)
    assert "已经不在战斗中" in r.text and "第 3 遍" in r.text, r.text


def test_an_order_that_fails_ends_it(box):
    win = box.game.win
    box.game.walk_steps("up", 1)
    win.fight = FakeFight()
    make(box, "spell", step("battle_orders", orders=[{"act": "magic", "row": 1, "col": 3}]))
    r = use(box, "spell", 3)
    assert "这一步没做成" in r.text and "选不了" in r.text and "第 1 遍" in r.text, r.text


def test_holes_are_filled_in(box):
    make(box, "there", step("walk_steps", direction="{way}", steps="{n}"), step("mark_place"))
    assert not box.shortcuts.all, "marks are no moves"
    assert "要填：way、n" in make(box, "there", step("walk_steps", direction="{way}", steps="{n}"))
    assert "还要填 n" in use(box, "there", way="right").text and box.game.win.pos == (0, 0)
    assert use(box, "there", way="right", n=3).ok and box.game.win.pos == (0, 3)
    assert "要填：way、n" in Shortcuts(box.shortcuts.path).render()


def test_it_stops_when_things_are_not_as_expected(box):
    box.game.walk_steps("up", 1)
    make(box, "menu", step("press_keys", "menu", keys=["enter"]), step("walk_steps", direction="right", steps=1))
    r = use(box, "menu")
    assert "应该菜单、选项或列表开着，现在却是在地图上" in r.text and box.game.win.pos == (1, 0), r.text


def test_doing_the_same_again_and_again_is_pointed_out(box):
    assert repeated(["a", "b"] * 3) == 2 and repeated(["x", "a", "b", "c"] * 3) == 4
    assert not repeated(["a"] * 9) and not repeated(["a", "b", "a", "b", "a", "c"])
    said = []

    async def go():
        for _ in range(4):
            for key in ("right", "left"):
                out = await box._act("walk_steps", {"why": "", "direction": key, "steps": 1}, lambda key=key: box.game.walk_steps(key, 1))
                said.append("连着做了 3 遍" in json.dumps(out["content"][0], ensure_ascii=False))

    anyio.run(go)
    assert said == [False] * 5 + [True, False, False]


def test_the_player_hears_from_the_engineer_once(box):
    assert "第 1 条" in box._tell({"kind": "broken", "text": "it says blocked, but I moved"})
    p = Problems(box.problems.path)
    assert p.open()[0]["run"] == box.log.dir.name and p.open()[0]["n"] == 0
    p.close(1, "done", "walk_steps now counts right")
    assert not p.open() and "第 1 条" in p.news() and not Problems(p.path).news()
