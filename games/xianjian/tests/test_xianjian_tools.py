"""Tools the player makes for itself, and messages to the engineer."""

import json

import anyio
import pytest
from fake_fight import FakeFight
from fake_game import FakeWindow

from games.xianjian.kit import Kit
from pal_llm.journal import Journal
from pal_llm.kit import Report
from pal_llm.problems import Problems
from pal_llm.recorder import RunLog
from pal_llm.shortcuts import Shortcuts, repeated
from pal_llm.tools import Toolbox


@pytest.fixture
def box(tmp_path):
    b = Toolbox(Kit(FakeWindow()), Journal(tmp_path / "journal.json"), RunLog(tmp_path / "runs"), 100, Shortcuts(tmp_path / "shortcuts.json"), Problems(tmp_path / "problems.jsonl"))
    b.server()
    return b


def step(tool, then=None, **args):
    return {"tool": tool, "args": args, **({"then": then} if then else {})}


def make(box, name, *steps):
    return box.shortcuts.make(name, "test", list(steps), box.moves, box.kit.states)


def use(box, name, times=1, **values):
    return box._run_shortcut({"name": name, "times": times, "values": values})


def test_what_a_shortcut_can_be_made_of(box):
    assert {"walk_to", "press_keys", "battle_orders", "save_game"} < set(box.moves) and not {"look", "load_game", "view_map", "run_shortcut"} & set(box.moves)


def test_search_a_shelf_until_the_wall(box):
    win = box.kit.win
    win.free[1] -= {(1, r) for r in range(-8, 9)} | {(0, 5)}
    win.talkers = {(1, 2): [1], (1, 3): [2]}
    make(box, "shelf", step("interact", direction="up"), step("walk_steps", direction="right", steps=1))
    r = use(box, "shelf", 20)
    assert win.pos == (0, 4) and len(r.pages) == 2 and "人没有走动" in r.text and "完整做了 4 遍" in r.text, r.text
    assert box.shortcuts.all["shelf"]["stopped"] == 0


def test_a_fight_ends_it(box):
    win = box.kit.win
    make(box, "go", step("walk_steps", direction="right", steps=2), step("wait", seconds=1), step("walk_steps", direction="left", steps=2))
    walk = box.moves["wait"]
    box.moves["wait"] = lambda a: (setattr(win, "fight", FakeFight()), walk(a))[1]
    r = use(box, "go", 3)
    assert "第 1 遍第 2 步" in r.text and "进了战斗" in r.text and not r.ok, r.text
    assert box.shortcuts.all["go"]["stopped"] == 1


def test_the_same_round_until_the_fight_is_over(box):
    win = box.kit.win
    box.kit.game.walk_steps("up", 1)
    win.fight = FakeFight(enemies=((40, 60, 80),), blow=1)
    attack = {"act": "attack"}
    make(box, "round", step("battle_orders", orders=[attack, attack]))
    r = use(box, "round", 10)
    assert "已经不在战斗中" in r.text and "第 3 遍" in r.text, r.text


def test_no_orders_in_the_next_fight(box):
    """It began right after the spoils, so the shortcut saw a fight before and after the step."""
    win = box.kit.game.win
    box.kit.game.walk_steps("up", 1)
    win.fight, win.hunter = FakeFight(enemies=((40, 60, 40),), blow=1), 0.5
    attack = {"act": "attack"}
    make(box, "round", step("battle_orders", orders=[attack, attack]))
    r = use(box, "round", 10)
    assert "停在第 2 遍第 1 步" in r.text and "又进了一场新的战斗。完整做了 1 遍" in r.text, r.text
    assert win.fight and not win.fight.log and box.shortcuts.all["round"]["stopped"] == 0


ATTACK = {"act": "attack"}


def fight(box, hp, *steps, times=1, **more):
    """A shortcut used in a fight against one enemy who falls after `hp` / 30 rounds."""
    box.kit.game.walk_steps("up", 1)
    box.kit.win.fight = FakeFight(enemies=((40, 60, hp),), blow=1, **more)
    make(box, "sweep", *steps)
    return use(box, "sweep", times)


@pytest.mark.parametrize("hp, at", [(80, 2), (20, 1)])
def test_a_fight_that_is_won_is_no_failure(box, hp, at):
    """9 of 9 in one run were reported as stopped, "0 times in full", with all enemies down: in the last step or before it."""
    r = fight(box, hp, step("battle_orders", orders=[ATTACK, ATTACK]), step("battle_round", key="a"))
    assert r.ok and f"做到第 {at} 步" in r.text and "已经不在战斗中" in r.text and "停在" not in r.text and "完整做了 0 遍" not in r.text, r.text
    assert ("后面的步骤用不着了" in r.text) == (at == 1) and box.shortcuts.all["sweep"]["stopped"] == 0


def test_a_shortcut_that_begins_before_the_wheel_is_there(box):
    """The battlefield was there, wheel and panels came 0.1 s later. It did not count as a fight, so the step after the victory was tried."""
    box.kit.game.walk_steps("up", 1)
    box.kit.world.lost()  # the battlefield was the last picture the player got
    box.kit.win.fight = FakeFight(enemies=((40, 60, 20),), blow=1, bare=0.25)
    make(box, "sweep", step("battle_orders", orders=[ATTACK, ATTACK]), step("battle_round", key="a"))
    r = use(box, "sweep")
    assert r.ok and "做到第 1 步" in r.text and "已经不在战斗中" in r.text and "没做成" not in r.text, r.text
    assert box.shortcuts.all["sweep"]["stopped"] == 0


@pytest.mark.parametrize("hp, times, said, rounds", [(200, 1, "做完了", 2), (200, 2, "做完了 2 遍", 4), (20, 1, "做到第 1 步（battle_orders）为止：已经不在战斗中", 1)])
def test_a_shortcut_that_begins_while_the_map_fades_into_a_fight(box, hp, times, said, rounds):
    """The map was still to be seen, the panels came 0.26 s later. After a good round it stopped: "进了战斗"."""
    box.kit.game.walk_steps("up", 1)
    look, begun = box.kit.game.situation, []

    def situation():
        if begun:
            return look()
        begun.append(look())
        box.kit.win.fight = FakeFight(enemies=((40, 60, hp),), blow=1, bare=0.25)
        return begun[0]

    box.kit.game.situation = situation
    make(box, "sweep", *[step("battle_orders", orders=[ATTACK, ATTACK])] * 2)
    r = use(box, "sweep", times)
    assert begun == ["map"] and r.ok and said in r.text and r.text.count("指令：") == rounds, r.text
    assert box.shortcuts.all["sweep"]["stopped"] == 0


def test_a_strange_place_is_no_fight(box):
    box.kit.world.lost()
    box.kit.win.rooms[1] = box.kit.win.rooms[2]
    assert box.kit.situation() == "elsewhere"


def test_repeating_until_the_fight_is_won_is_no_failure(box):
    r = fight(box, 80, step("battle_orders", orders=[ATTACK, ATTACK]), times=10)
    assert r.ok and "做到第 3 遍第 1 步" in r.text, r.text


def test_all_steps_done_and_the_next_fight_has_begun(box):
    box.kit.win.hunter = 0.5
    r = fight(box, 20, step("battle_orders", orders=[ATTACK, ATTACK]))
    assert r.ok and "做完了" in r.text and "紧接着又进了一场新的战斗" in r.text and not box.kit.win.fight.log, r.text


def test_steps_for_after_the_fight_were_not_done(box):
    r = fight(box, 20, step("battle_orders", orders=[ATTACK, ATTACK]), step("save_game", label="won"))
    assert not r.ok and "停在第 1 步" in r.text and "已经不在战斗中" in r.text and box.shortcuts.all["sweep"]["stopped"] == 1, r.text


def test_a_fight_that_ends_as_expected_does_not_stop_it(box):
    """"Fight to the end, then map; travel on": it stopped after the fight, and the player threw it away. Nor does it stop later on."""
    right, up = step("walk_steps", direction="right", steps=2), step("walk_steps", direction="up", steps=1)
    r = fight(box, 20, step("battle_round", "map", key="a"), right, up)
    assert r.ok and "做完了" in r.text and box.kit.win.pos == (2, 2) and box.shortcuts.all["sweep"]["stopped"] == 0, r.text


def ambushed(box):
    """An enemy is met at the end of the first walk."""
    walk, more = box.moves["walk_steps"], [FakeFight(enemies=((40, 60, 20),), blow=1)]

    def go(args):
        rep = walk(args)
        box.kit.win.fight = more.pop() if more else None
        return rep

    box.moves["walk_steps"] = go


def test_the_next_fight_stops_it_unless_it_is_expected(box):
    ambushed(box)
    r = fight(box, 20, step("battle_round", "map", key="a"), step("walk_steps", direction="right", steps=1), times=4)
    assert "停在第 1 遍第 2 步" in r.text and "进了战斗" in r.text and box.kit.win.fight and not box.kit.win.fight.log, r.text


def test_fights_on_the_way_until_there_are_no_more(box):
    ambushed(box)
    r = fight(box, 20, step("battle_round", "map", key="a"), step("walk_steps", "battle", direction="right", steps=1), times=4)
    assert "停在第 2 遍第 2 步" in r.text and "应该在战斗中，现在却是在地图上" in r.text and box.kit.win.pos == (1, 2), r.text


def test_a_lost_fight_is_a_failure(box):
    r = fight(box, 900, step("battle_round", key="a"), party=((1, 100, 50, 50), (1, 80, 90, 90)))
    assert not r.ok and "停在第 1 步" in r.text and "全员倒下" in r.text, r.text


def test_an_order_that_fails_ends_it(box):
    win = box.kit.win
    box.kit.game.walk_steps("up", 1)
    win.fight = FakeFight()
    make(box, "spell", step("battle_orders", orders=[{"act": "magic", "row": 1, "col": 3}]))
    r = use(box, "spell", 3)
    assert "这一步没做成" in r.text and "选不了" in r.text and "第 1 遍" in r.text, r.text


def test_holes_are_filled_in(box):
    make(box, "there", step("walk_steps", direction="{way}", steps="{n}"), step("mark_place"))
    assert not box.shortcuts.all, "marks are no moves"
    assert "要填：way、n" in make(box, "there", step("walk_steps", direction="{way}", steps="{n}"))
    assert "还要填 n" in use(box, "there", way="right").text and box.kit.win.pos == (0, 0)
    assert use(box, "there", way="right", n=3).ok and box.kit.win.pos == (0, 3)
    assert "要填：way、n" in Shortcuts(box.shortcuts.path).render()


def test_it_stops_when_things_are_not_as_expected(box):
    box.kit.game.walk_steps("up", 1)
    make(box, "menu", step("press_keys", "menu", keys=["enter"]), step("walk_steps", direction="right", steps=1))
    r = use(box, "menu")
    assert "应该菜单、选项或列表开着，现在却是在地图上" in r.text and box.kit.win.pos == (1, 0), r.text


def test_doing_the_same_again_and_again_is_pointed_out(box):
    assert repeated(["a", "b"] * 3) == 2 and repeated(["x", "a", "b", "c"] * 3) == 4
    assert not repeated(["a"] * 9) and not repeated(["a", "b", "a", "b", "a", "c"])
    said = []

    async def go():
        for _ in range(4):
            for key in ("right", "left"):
                out = await box._act("walk_steps", {"why": "", "direction": key, "steps": 1}, lambda key=key: box.kit.game.walk_steps(key, 1))
                said.append("连着做了 3 遍" in json.dumps(out["content"][0], ensure_ascii=False))

    anyio.run(go)
    assert said == [False] * 5 + [True, False, False]


def test_the_player_hears_from_the_engineer_once(box):
    assert "第 1 条" in box._tell({"kind": "broken", "text": "it says blocked, but I moved"})
    p = Problems(box.problems.path)
    assert p.open()[0]["run"] == box.log.dir.name and p.open()[0]["n"] == 0
    p.close(1, "done", "walk_steps now counts right")
    assert not p.open() and "第 1 条" in p.news() and not Problems(p.path).news()


def told(reply: dict) -> str:
    return reply["content"][0]["text"]


def test_loading_an_old_game_does_not_undo_what_was_learned(box, monkeypatch):
    """The notes said "slot 2 is a dead end"; loading put the older notes back, which called it the best one."""
    game, saved = box.kit.game, "找灵珠\n进度2最新\n问掌柜"
    monkeypatch.setattr("pal_llm.tools.create_sdk_mcp_server", lambda name, version, tools: {t.name: t.handler for t in tools})
    game.saves["3"] = {"time": 0, "label": "x", "journal": {"quest": saved}, "place": ""}
    monkeypatch.setattr(game, "load_game", lambda slot: (slot == 3, Report("已读取。" if slot == 3 else "没有这个进度。")))
    box.new_session()
    tools, now = box.server(), "找灵珠\n进度2是死局"
    box.journal.write("quest", now)
    box.notes.news()
    r = told(anyio.run(tools["load_game"], {"why": "", "slot": 3}))
    assert "进度2最新\n问掌柜" in r and "找灵珠" not in r and box.journal.sections["quest"] == now
    assert "笔记本" not in told(anyio.run(tools["load_game"], {"why": "", "slot": 4}))


def test_no_keys_after_a_save_that_failed(box):
    """The next fight had begun before the shortcut did, so there was no change to stop it."""
    win = box.kit.win
    use_walk = box.moves["walk_steps"]
    use_walk({"direction": "up", "steps": 1})
    win.fight = FakeFight()
    make(box, "save", step("save_game", label="here"), step("press_keys", "menu", keys=["down", "enter"]))
    r = use(box, "save")
    assert "停在第 1 步" in r.text and "存档失败" in r.text and not r.ok, r.text
    assert "enter" not in win.taps
