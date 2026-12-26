import numpy as np
import pytest
from fake_fight import FakeFight, wheel_looks
from fake_game import FakeWindow, room

from games.xianjian import battle, vision
from games.xianjian.game import FLOWN, TURNS, Game
from games.xianjian.kit import Kit
from games.xianjian.vision import BODY, HERO, NAME, SX, SY, daylight, in_battle, read_text_state, tint
from games.xianjian.world import DIRS, KNOWN_AREA, LIKELY, Area, World, _mask, add, blind_ahead, dist, on_screen, tile_at, to_px
from pal_llm.pictures import differing


@pytest.fixture
def win():
    return FakeWindow()


def click(offset):
    return on_screen(offset)


def test_pixel_to_tile_round_trip():
    for o in [(0, 0), (3, -2), (-4, 5), (1, 1)]:
        assert tile_at(*on_screen(o)) == o
    x, y = on_screen((0, 0))
    assert tile_at(x + 5 * SX, y - 2 * SY) == (0, 0)


def test_walks_to_a_tile(win):
    g = Game(win, World())
    r = g.walk_to(*click((4, -3)))
    assert win.pos == g.world.pos == (4, -3), r.text


def test_walks_around_an_obstacle_and_remembers_it(win):
    win.free[1] -= {(2, r) for r in range(-3, 2)}
    g = Game(win, World())
    r = g.walk_to(*click((5, 0)))
    assert win.pos == (5, 0), r.text
    assert g.world.area.blocked and g.world.area.blocked <= {(2, r) for r in range(-3, 2)}


def test_reports_a_blocked_goal(win):
    win.free[1] -= {(3, 0)}
    g = Game(win, World())
    r = g.walk_to(*click((3, 0)))
    assert "走不上去" in r.text and win.pos == g.world.pos


def test_door_new_area_and_back(win):
    g = Game(win, World())
    r = g.walk_steps("right", 12)
    assert win.room == 2 and "新地方" in r.text
    g.walk_steps("up", 2)
    assert g.world.area.id == 2
    assert [(k, i) for k, i, _ in g.world.areas[1].exits.values()] == [("right", 2)]
    g.walk_steps("down", 2)
    r = g.walk_steps("left", 12)
    assert win.room == 1 and "认识的地方" in r.text
    assert g.world.area.id == 1 and g.world.pos == win.pos


def test_travel_through_known_doors(win):
    g = Game(win, World())
    g.world.new_area(win.capture()) if g.world.area is None else None
    g.world.area.marks["well"] = (0, 0)
    g.walk_steps("right", 12)
    g.walk_steps("up", 3)
    g.walk_steps("down", 3)
    g.walk_steps("left", 12)
    g.walk_steps("right", 12)
    r = g.travel("well")
    assert win.room == 1 and win.pos == (0, 0), r.text


def test_travel_back_through_a_door_used_once(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    g.world.area.marks["well"] = (0, 0)
    g.walk_steps("down", 1)
    g.walk_steps("right", 12)
    g.walk_steps("up", 3)
    r = g.travel("well")
    assert win.room == 1, r.text


def test_reads_all_pages_and_never_restarts_the_talk(win):
    win.free[1] -= {(0, 1)}
    win.talkers[(0, 1)] = [1, 2, 3]
    g = Game(win, World())
    r = g.interact("right")
    assert len(r.pages) == 3, r.text
    assert win.taps == ["space"] * 4 and not win.pages


def test_lost_key_press_is_repeated(win):
    win.free[1] -= {(0, 1)}
    win.talkers[(0, 1)] = [1, 2]
    g = Game(win, World())
    g.walk_steps("right", 1)
    win.tap("space")
    win.lose_taps = 1
    r = g.read_dialogue()
    assert len(r.pages) == 2 and not win.pages


def test_map_survives_a_restart(win, tmp_path):
    w = World(tmp_path)
    g = Game(win, w)
    g.walk_to(*click((3, 2)))
    g2 = Game(win, World(tmp_path))
    assert g2.world.area and g2.world.pos == (3, 2)
    assert g2.world.area.visited == w.area.visited


def test_exits_survive_a_restart(win, tmp_path):
    g = Game(win, World(tmp_path))
    g.walk_steps("up", 1)
    g.walk_steps("down", 1)
    g.walk_steps("right", 12)
    g.walk_steps("up", 2)
    areas = World(tmp_path).areas
    assert [v[1] for v in areas[1].exits.values()] == [2]
    assert [v[1] for v in areas[2].exits.values()] == [1]


def test_talk_to_walks_up_and_reads(win):
    win.talkers[(4, 2)] = [1, 2]
    win.free[1].discard((4, 2))
    g = Game(win, World())
    x, y = on_screen((4, 2))
    r = g.talk_to(x, y)
    assert len(r.pages) == 2, r.text
    assert abs(win.pos[0] - 4) + abs(win.pos[1] - 2) == 1


def test_world_is_frozen_between_actions(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    g.pause()
    t, before = win.t, win.capture()
    g.picture()
    assert win.t == t and (win.capture() == before).all() and not win.menu
    g.resume()
    assert win.still is None and not win.menu
    assert "走了 2 步" in g.walk_steps("up", 2).text


def test_starts_with_the_menu_left_open(win):
    win.tap("esc")
    Game(win, World())
    assert not win.menu


def test_a_short_flicker_is_not_a_new_place(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    win.flicker = (win.t + 0.25, win.t + 0.45)
    r = g.walk_steps("right", 6)
    assert "走了 6 步" in r.text, r.text
    assert len(g.world.areas) == 1 and not g.world.area.exits


def test_routes_keep_away_from_exits():
    a = Area(1)
    a.visited = {(u, r) for u in range(-2, 6) for r in range(-3, 4)}
    a.exits[(0, 0)] = ("up", 2, (0, 0))
    a.blocked = {(0, 1), (-1, 1)}
    tiles, p = [], (0, 0)
    for k in a.path((0, 0), (0, 2)):
        p = add(p, DIRS[k])
        tiles.append(p)
    assert p == (0, 2) and (1, 0) not in tiles and (1, 1) not in tiles


def test_someone_standing_in_the_way_is_not_a_wall(win):
    g = Game(win, World())
    g.walk_steps("right", 4)
    g.walk_steps("left", 4)
    win.free[1].discard((0, 2))
    g.world.area.marks["end"] = (0, 4)
    g.travel("end")
    assert win.pos == (0, 4)
    assert (0, 2) not in g.world.area.blocked and (0, 2) in g.world.area.visited


def fight(win, **kw):
    """Walk one step and run into a fight."""
    g = Game(win, World())
    g.walk_steps("up", 1)
    win.fight = FakeFight(**kw)
    return g, win.fight


def test_auto_attack_until_the_spoils(win):
    g, _ = fight(win, blow=5)
    r = g.battle("a")
    assert "已回到地图" in r.text and len(r.pages) == 1 and g.world.area
    assert "敌方掉血：12 次共 180" in r.text and win.taps.count("a") == 1


def test_auto_attack_stops_when_it_goes_badly(win):
    g, f = fight(win, blow=30)
    r = g.battle("a")
    assert not f.auto and all(p[0] > 0 for p in f.party), r.text
    assert "第1人：体力 100→" in r.text


def test_orders_reach_the_chosen_spell_and_target(win):
    g, f = fight(win)
    r = g.battle_orders([{"act": "attack", "x": 90 * SX, "y": 50 * SY}, {"act": "magic", "name": "雷咒", "row": 1, "col": 2, "x": 40 * SX, "y": 60 * SY}])
    assert f.log == [("attack", 1), ("thunder", 0)], r.text
    assert "雷咒→目标(" in r.text and "敌方掉血：15(" in r.text and "、45(" in r.text and "第2人：体力 80→70/80，真气 90→60/90" in r.text
    r = g.battle_orders([{"act": "defend"}, {"act": "magic", "row": 1, "col": 1, "x": 240 * SX, "y": 60 * SY}])
    assert f.log[2:] == [("defend", None), ("heal", 0)] and "我方回复：33(" in r.text, r.text
    assert len(g.fight.history) == 2


def test_a_single_enemy_needs_no_target_and_everyone_gets_their_order(win):
    g, f = fight(win, enemies=[(60, 60, 500)])
    r = g.battle_orders([{"act": "attack"}, {"act": "magic", "row": 1, "col": 2}])
    assert f.log == [("attack", 0), ("thunder", 0)], r.text
    r = g.battle_orders([{"act": "attack", "x": 180, "y": 216}, {"act": "defend"}])
    assert f.log[2:] == [("attack", 0), ("defend", None)], r.text


def test_orders_work_at_night(win):
    win.colours = tint
    g, f = fight(win)
    r = g.battle_orders([{"act": "attack", "x": 90 * SX, "y": 50 * SY}, {"act": "magic", "row": 1, "col": 2, "x": 40 * SX, "y": 60 * SY}])
    assert f.log == [("attack", 1), ("thunder", 0)], r.text
    assert "、45(" in r.text and "第2人：体力 80→70/80，真气 90→60/90" in r.text, r.text


def test_an_order_that_fails_says_so_and_the_rest_can_follow(win):
    g, f = fight(win)
    r = g.battle_orders([{"act": "attack"}, {"act": "magic", "row": 1, "col": 3}])
    assert f.log == [("attack", 0)] and "第 2 条没下成" in r.text and "选不了" in r.text, r.text
    r = g.battle_orders([{"act": "magic"}])
    assert "列表开着" in r.text and f.mode == "spells"
    r = g.battle_orders([{"act": "magic", "row": 1, "col": 2}])  # the list is still open
    assert f.log == [("attack", 0), ("thunder", 0)], r.text


def test_opening_a_list_to_look_at_it_is_no_failure(win):
    g, f = fight(win)
    r = g.battle_orders([{"act": "attack"}, {"act": "magic"}])
    assert r.ok and "已下的指令：攻击" in r.text and "仙术的列表开着" in r.text and f.mode == "spells", r.text
    assert not any(word in r.text for word in Kit.failed), r.text
    f.mode, f.turn, f.orders = "wheel", 0, []
    r = g.battle_orders([{"act": "magic"}, {"act": "attack"}])  # nobody gave the second one
    assert not r.ok and "仙术的列表开着" in r.text and "后面的 1 条没下成" in r.text and f.log == [("attack", 0)], r.text


def test_lost_keys_do_not_spoil_an_order(win):
    g, f = fight(win)
    f.icon, f.eaten = "other", 1
    r = g.battle_orders([{"act": "attack"}, {"act": "defend"}])
    assert f.log == [("attack", 0), ("defend", None)], r.text


@pytest.mark.parametrize("enemies", ([(60, 60, 500)], [(40, 60, 500), (90, 50, 500)]))
def test_a_lost_enter_in_the_list_is_pressed_again(win, enemies):
    """The game stuttered and missed it: "cannot be used" was reported for a spell that could be."""
    g, f = fight(win, enemies=enemies)
    tap, lost = f.tap, []

    def stutter(k, t):
        if k == "enter" and f.mode == "spells" and not lost:
            lost.append(f.cell)
        else:
            tap(k, t)

    f.tap = stutter
    r = g.battle_orders([{"act": "magic", "row": 1, "col": 2}, {"act": "defend"}])
    assert lost == [1] and f.log == [("thunder", 0), ("defend", None)], r.text


def test_a_spell_that_cannot_be_used_leaves_the_list_open(win):
    g, f = fight(win)
    r = g.battle_orders([{"act": "magic", "row": 1, "col": 3}])
    assert not r.ok and not f.log and f.mode == "spells" and f.cell == 2, r.text
    assert "选不了：按了两次回车，列表都还开着" in r.text and win.taps.count("enter") == 3, r.text  # one opened the list


def test_a_round_goes_on_after_someone_speaks_in_it(win):
    g, f = fight(win)
    f.speech = [1, 2]
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert len(r.pages) == 2 and "第2人：体力 80→70/80" in r.text, r.text
    assert len(g.fight.history) == 1 and "第2人：体力 80→70/80" in g.fight.history[0]


@pytest.mark.parametrize("turns", (0.15, 0.3, 0.6))  # in the game 0.6 to 0.75 s, but there we look less often
def test_a_cry_that_goes_by_itself_is_read(win, turns):
    g, f = fight(win, enemies=[(40, 60, 500), (90, 50, 500)])
    f.speech, win.turns = [1], turns
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert len(r.pages) == 1 and "读了 1 页" in r.text and "第2人：体力 80→70/80" in r.text, r.text
    assert vision._is(r.pages[0], BODY).sum() > 400 and "space" not in win.taps  # to its last letter


class Recorded(FakeWindow):
    """Recorded pictures: from `begin` on for `last` seconds the second one of three. Keys do nothing."""

    def __init__(self, pictures, begin, last=0.4):
        super().__init__()
        self.pictures, self.begin, self.end = pictures, begin, begin + last

    def _draw(self):
        self.sleep(0.02)
        return self.pictures[(self.t >= self.begin) + (self.t >= self.end)]


@pytest.mark.parametrize("begin", (0.3, 0.55, 0.7, 0.85, 1.0, 1.3, 1.6, 1.8, 1.9, 2.0, 2.1))
def test_a_cry_of_a_moment_is_read_while_keys_are_pressed(sample, begin):
    """Four arrows were pressed, 0.1 s later the words came up. They went by themselves while we waited for a still picture."""
    win = Recorded([sample("cry_before"), sample("cry_little_monk"), sample("cry_after")], begin)
    r = Game(win, World()).press(["up"] * 4)
    n = len(win.taps)
    assert len(r.pages) == 1 and "读了 1 页" in r.text and vision.ink(r.pages[0]).sum() > 200, r.text
    assert set(win.taps) == {"up"} and (f"后面的 {4 - n} 个键没有按" in r.text) is (n < 4) and bool(r.stop) is (n < 4), r.text


@pytest.mark.parametrize("last", (0.05, 0.1, 0.2))
def test_a_page_about_to_go_when_we_come_to_read_it_is_kept(sample, last):
    win = Recorded([sample("cry_before"), sample("cry_little_monk"), sample("cry_after")], 0.0, 9.0)
    g = Game(win, World())
    win.end = win.t + last
    r = g.read_dialogue()
    assert len(r.pages) == 1 and vision.ink(r.pages[0]).sum() > 200 and not win.taps, r.text


def test_arrows_in_front_of_an_open_text_or_menu_are_all_pressed(win):
    g = Game(win, World())
    r = g.press(["esc", "down", "down", "up"])
    assert win.taps == ["esc", "down", "down", "up"] and win.menu and win.rows == [1] and "没有按" not in r.text, r.text


@pytest.mark.parametrize("failed", (0.3, 0.7, 1.3))
def test_a_round_goes_on_after_a_message_in_it(win, failed):
    g, f = fight(win, enemies=[(40, 60, 500), (90, 50, 500)])
    f.failed = failed
    r = g.battle_orders([{"act": "attack"}, {"act": "magic", "row": 1, "col": 2}])
    assert len(r.pages) == 1 and "第2人：体力 80→70/80" in r.text, r.text
    assert [r.text.count(blow) for blow in ("15(", "45(", "10(")] == [1, 1, 2], r.text  # each blow once
    assert len(g.fight.history) == 1 and not g.fight.ended


def test_a_blow_right_after_a_cry_is_seen_although_there_are_many_maps(win, monkeypatch):
    g, f = fight(win, enemies=[(40, 60, 500), (90, 50, 500)])
    f.speech, win.turns = [1], 0.3
    recognise = World.recognise

    def slow(w, frame, near=False):
        win.sleep(0 if near else 0.6)  # 0.44 to 0.49 s for 224 maps, and the numbers stay for 0.5 s
        return recognise(w, frame, near)

    monkeypatch.setattr(World, "recognise", slow)
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert len(r.pages) == 1 and [r.text.count(blow) for blow in ("15(", "10(")] == [2, 2], r.text


def test_repeating_goes_on_after_a_message(win):
    g, f = fight(win, enemies=[(40, 60, 500), (90, 50, 500)])
    f.failed = 0.7
    r = g.battle("r", 3)
    assert win.taps.count("r") == 3 and len(r.pages) == 1 and "第2人：体力 60→50/80" in r.text, r.text


def test_the_next_fight_right_after_the_spoils_is_another_one(win):
    """The same orders were given again in it, and nothing said that the first one was won."""
    g, _ = fight(win, enemies=[(60, 60, 10)])
    win.hunter = 0.5
    r = g.battle("r", 3)
    assert win.taps.count("r") == 1 and win.fight and r.stop, r.text
    assert "这一仗打完了，紧接着又进了一场新的战斗" in r.text and "已回到地图" not in r.text, r.text
    win.hunter = None
    win.fight.speech = [1]  # a message in the middle of a fight is no end of it
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert "新的战斗" not in r.text and not r.stop and len(g.fight.history) == 1, r.text


class Restless(FakeWindow):
    """A walk ends in a fight, as recorded: an enemy swings his cloak all the time."""

    def __init__(self, pictures):
        super().__init__()
        self.pictures, self.begun = pictures, None

    def _draw(self):
        if self.begun is None and self.pos == (0, 3):
            self.begun = self.t
        if self.begun is None:
            return super()._draw()
        self.sleep(0.02)
        if self.t - self.begun < 0.6:
            return np.zeros((200, 320, 3), np.uint8)
        return self.pictures[int((self.t - self.begun) / 0.1) % 2]


@pytest.mark.parametrize("legs", (False, True))
def test_a_walk_into_a_fight_ends_although_an_enemy_never_stands_still(sample, legs):
    a, b = sample("restless_enemy_a"), sample("restless_enemy_b")
    assert vision.changed(a, b) > 0.02 and in_battle(a) and in_battle(b)
    win = Restless([a, b])
    g = Game(win, World())
    r = g.walk_legs([("right", 6)]) if legs else g.walk_steps("right", 6)
    assert "进入了战斗" in r.text and g.world.area is None, r.text
    assert win.t - win.begun < 0.6 + 1.5, r.text  # it took 6 s


def test_the_next_fight_is_told_at_once_although_an_enemy_never_stands_still(win):
    g, first = fight(win, enemies=[(60, 60, 10)])
    win.hunter, begun = 1.4, []  # the words are gone for good after 1.2 s: it begins while we wait for the map

    def restless(f):
        if win.fight and win.fight is not first:
            begun.append(win.t)
            f = f.copy()
            f[20:60, 150:230] = int(win.t / 0.1) % 2 * 90
        return f

    win.colours = restless
    r = g.battle("r")
    assert "紧接着又进了一场新的战斗" in r.text and r.stop, r.text
    assert win.t - begun[0] < 1.2, r.text  # it took 3 s


def test_repeating_stops_when_somebody_falls_or_speaks(win):
    g, f = fight(win, enemies=[(40, 60, 500), (90, 50, 500)], party=((100, 100, 50, 50), (15, 80, 90, 90)))
    r = g.battle("r", 4)
    assert win.taps.count("r") == 2 and "第2人：体力 5→0/80" in r.text, r.text
    g.battle("r", 2)  # the player knows by now
    assert win.taps.count("r") == 4
    f.speech = [1]
    r = g.battle("r", 2)
    assert win.taps.count("r") == 5 and len(r.pages) == 1 and "第1人：体力 60→50/100" in r.text, r.text


def test_experience_is_not_healing(win):
    g, _ = fight(win, enemies=[(60, 60, 10)])
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert "已回到地图" in r.text and "敌方掉血：15(" in r.text and "我方回复" not in r.text, r.text


@pytest.mark.parametrize("stare", (3, 7))
def test_a_battlefield_where_all_stand_still_is_no_new_place(win, stare):
    g, f = fight(win)
    g.sync()
    maps = len(g.world.areas)
    f.stare = stare
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert ("第2人：体力 80→70/80" in r.text) == (stare < 4), r.text
    r = g.walk_steps("right", 3)
    assert "正在战斗" in r.text and len(g.world.areas) == maps, r.text
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert len(f.log) == 4, r.text


def test_a_tiled_roof_is_no_battle(win, sample):
    """Recorded in the gate of a temple: the dark lines between the tiles lay where the first HP panel is in a battle."""
    roof, panel = sample("roof_like_a_panel"), sample("panel_under_text")
    assert not in_battle(roof) and not in_battle(tint(roof))
    assert in_battle(panel) and in_battle(tint(panel))  # a real one with the description of an item over it
    win.rooms[1][350:550, 500:820] = roof  # what is seen from (0, 0)
    g = Game(win, World())
    r = g.walk_steps("up", 3)
    assert "向右上走了 3 步" in r.text and win.pos == (3, 0), r.text
    r = g.walk_legs([("down", 3)])  # back to where the roof is in the same place again
    assert r.ok and win.pos == g.world.pos == (0, 0) and g.situation() == "map", r.text


def test_defeat_is_noticed(win):
    g, f = fight(win, blow=100)
    r = g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert g.fight.lost and "输了" in r.text and "我方掉血：100(" in g.fight.history[0]


def test_the_report_says_how_long_it_waited(win):
    """It waited 15 s and said 30, and the player thought that the credits hardly moved."""
    g = Game(win, World())
    for asked, waited in ((30, 30), (500, 60)):
        t = win.t
        assert g.wait(asked).text == f"等了 {waited} 秒。" and waited <= win.t - t < waited + 1


def test_paintings_dissolving_into_each_other_are_no_message(win, sample):
    """In the closing film the colours of two paintings mixed to that of paper for a moment, and the wait ended there."""
    film = sample("paintings_dissolving")
    assert read_text_state(film).kind == "none"
    win.colours = lambda f: film
    t = win.t
    assert Game(win, World()).wait(15).text == "等了 15 秒。" and win.t - t >= 15
    film = film.copy()
    film[40:70, 60:260] = vision.BOX  # a real box in front of the same picture
    assert read_text_state(film).kind == "message"
    film[100:130, 60:260] = vision.BOX
    assert read_text_state(film).kind == "choice"


def test_waiting_while_the_picture_is_red_lets_the_game_go_on(win):
    g, f = fight(win, blow=100)
    f.speech = []  # no flames that look like a message
    f._all_attack()
    t = win.t
    assert "输了" in g.wait(12).text and win.t - t < 6  # news
    t = win.t
    r = g.wait(3)
    assert 3 <= win.t - t < 3.5 and "输了" in r.text and "等了 3 秒" in r.text, r.text


def test_a_pool_of_blood_is_not_a_defeat():
    from games.xianjian.battle import is_defeat

    rng = np.random.default_rng(3)
    f = np.full((200, 320, 3), (92, 4, 4), np.uint8)
    f[rng.random((200, 320)) < 0.3] = (36, 20, 12)  # rocks and paths
    assert f.reshape(-1, 3).mean(0)[1] < 0.2 * f[..., 0].mean() and not is_defeat(f)
    f[60:140, 100:180] = 150  # somebody lies there
    f[...] = np.stack([64 + f.mean(2) / 2, 0 * f[..., 0], 0 * f[..., 0]], 2)
    assert is_defeat(f) and is_defeat(f // 2)  # also at night
    assert not is_defeat(np.full_like(f, (150, 30, 20)))  # a flash that fills the picture in a cutscene


def test_a_victory_in_a_place_under_red_light_is_not_a_defeat(win):
    def red_light(f):
        if win.fight or win.spoils:
            return f  # only the map is red
        r = f.mean(2)
        f = np.stack([r, 0.22 * r, 0.2 * r], 2).astype(np.uint8)
        f[:20, 200:300] = 0  # a shadow
        return f

    win.colours = red_light
    g, _ = fight(win, blow=5)
    r = g.battle("a")
    assert not win.fight and not g.fight.lost and "已回到地图" in r.text, r.text
    assert "输了" not in g.wait(1).text and g.situation() == "map"


def test_a_battle_screen_is_not_a_place(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    win.fight = FakeFight()
    assert "战斗" in g.walk_steps("up", 2).text
    assert len(g.world.areas) == 1


def test_recording_keeps_frames_events_and_map(win, tmp_path, monkeypatch):
    import json
    import time

    import av

    from pal_llm.recorder import Recorder, RunLog

    world = World()
    g = Game(win, world)
    log = RunLog(tmp_path)
    rec = Recorder(win, Kit(win, game=g), log)
    rec.start()
    for key in ("up", "right", "down"):
        g.walk_steps(key, 2)
        time.sleep(0.3)
    time.sleep(1.0)
    rec.stop()
    assert rec.error is None
    events = [json.loads(x) for x in (log.dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    maps = [e for e in events if e["type"] == "map"]
    assert maps and (log.dir / maps[-1]["file"]).exists() and len(maps[-1]["walked"]) >= 6
    with av.open(str(log.dir / "game.mkv")) as v:
        frames = list(v.decode(video=0))
    assert len(frames) >= 3 and all(a.pts < b.pts for a, b in zip(frames, frames[1:]))
    assert (frames[-1].to_ndarray(format="rgb24") == win.capture()).all()  # lossless


def test_recorded_sound_keeps_its_time(tmp_path):
    from pal_llm.sound import RATE, Track

    track = Track(tmp_path / "sound.mka", t0=100.0)
    ramp = lambda a, b: np.repeat(np.arange(round(a * RATE), round(b * RATE))[:, None] / (20 * RATE), 2, 1).astype(np.float32)  # noqa: E731
    for i in range(1000):  # packets of 10 ms; those of second 4 never arrive
        if not 400 <= i < 500:
            track.add(100 + i / 100, ramp(i / 100, i / 100 + 0.01))
    track.close()
    assert track.n == 10 * RATE and track.missing == RATE


def test_a_trimmed_map_is_the_same_map(win):
    w = World()
    g = Game(win, w)
    g.walk_to(*click((4, -3)))
    area, frame, was = w.area, win.capture(), w.area.seen.size
    before, near = area.snapshot(w.pos, (1280, 800)), area.locate(frame, [w.pos, (0, 0), (1, 2)])
    area.trim()
    assert area.seen.size < was / 2
    after = area.snapshot(w.pos, (1280, 800))
    assert (before[0] == after[0]).all() and before[1] == after[1]
    assert area.locate(frame, [w.pos, (0, 0), (1, 2)]) == near and near[1] == (4, -3)
    g.walk_to(*click((-6, 4)))  # and it can grow again
    assert w.area is area and win.pos == w.pos == (-2, 1)


def test_a_fading_screen_matches_no_map(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    for shade in (0, 6, 12):
        g.world.area.canvas[:] = np.minimum(g.world.area.canvas, 20)  # a very dark map
        assert g.world.area.match(np.full((200, 320, 3), shade, np.uint8), g.world.pos) == 0.0


def test_a_scene_fading_in_does_not_darken_its_map(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    f, area = win.capture(), g.world.area
    before = area.canvas.copy()
    area.paint((f * 0.85).astype(np.uint8), g.world.pos)
    assert (area.canvas == before).all()
    win.fade_until = win.now() + 1.2
    assert g.wait_still().mean() > 0.98 * f.mean()  # waits for the light


def test_a_picture_dissolving_into_a_battle_does_not_spoil_the_map(win):
    g = Game(win, World())
    g.walk_steps("up", 2)
    f, area, p = win.capture(), g.world.area, g.world.pos
    for part in (0.15, 0.3, 0.4):
        dots = np.random.default_rng(1).random(f.shape[:2]) < part
        half = np.where(dots[..., None], 0, f)
        g._place(np.where(dots[..., None], 255 - f, f).astype(np.uint8))
        g._place(half)
    g.world.lost()
    assert area.match(f, p) > 0.97 and g.world.recognise(f) and g.world.area is area


def test_a_place_that_only_looks_alike_is_not_taken_for_a_known_one(win):
    g = Game(win, World())
    g.walk_steps("up", 2)
    w, home = g.world, g.world.area
    twin = win.capture().copy()
    twin[:, 285:] = twin[::-1, 285:]  # nine tenths are the same: another cave entrance
    assert 0.8 < home.match(twin, w.pos) < 0.92
    last = w.last
    w.lost()
    w.last = None
    assert not w.recognise(twin) and w.recognise(win.capture())
    w.lost()
    w.last = last
    assert w.recognise(twin) and w.area is home  # where we just were: something has merely changed


def water(h, w):
    """The pond: the same small tile over and over, in the colours of WATER."""
    y, x = np.mgrid[:h, :w]
    return np.where(((x + y) % 2 == 0)[..., None], (32, 35, 37), (20, 21, 21)).astype(np.uint8)


def test_plain_water_does_not_show_where_we_are(win):
    """The corner of an island was taken for four ponds at once, with a perfect fit on a third of the picture."""
    w, f = World(), win.capture()
    pond = Area(1, "", {(0, 0)})
    pond.paint(water(200, 320), (0, 0))
    w.areas[1], shore = pond, f.copy()
    shore[:, :120] = water(200, 120)
    assert pond.match(shore, (8, 8)) == 1.0
    assert not w.recognise(shore) and w.area is None
    w.areas[2] = island = Area(2, "", {(0, 0)})
    island.paint(shore, (0, 0))
    assert w.recognise(shore) and w.area is island and w.pos == (0, 0)


def story(win, way, start=1.0):
    """From `start` on the hero walks these steps by himself, one every 0.1 s."""
    begin, home = win.t + start, win.pos

    def walk(f):
        p = home
        for k in way[: max(0, int((win.t - begin) / 0.1))]:
            p = add(p, DIRS[k])
        win.pos = p
        return f

    win.colours = walk


@pytest.mark.parametrize("talk", [False, True])
def test_we_keep_up_when_the_story_walks_the_hero_about(win, talk):
    g = Game(win, World())
    g.walk_steps("up", 1)
    story(win, ["up"] * 15 + ["right"] * 15, 1.6 if talk else 1.0)
    if talk:  # he sets off right after the last page
        win.pages, win.page_t = [1], win.t
        g.read_dialogue()
    g.wait(5)
    w = g.world
    assert win.pos == (16, 15) and w.area and w.area.id == 1 and w.pos == win.pos
    assert len(w.area.visited) <= 3  # what he crosses in a story may be no ground to walk on
    assert w.area.match(win.capture(), w.pos) > 0.95


def test_a_portrait_does_not_get_onto_the_map(win):
    """It is there before a page has enough letters to be taken for text."""
    g = Game(win, World())
    g.walk_steps("up", 1)
    story(win, ["up"] * 3)
    walk, begin = win.colours, win.t + 1.0

    def talk(f):
        f = walk(f).copy()
        if begin + 0.1 < win.t < begin + 0.6:
            f[0:55, 10:100] = (250, 10, 10)
            win._text(f, 20, 120, 1, BODY)
        return f

    win.colours = talk
    g.wait(3)
    assert g.world.pos == win.pos == (4, 0) and not (g.world.area.canvas == (250, 10, 10)).all(2).any()


def test_the_corner_of_the_island_is_not_the_pond(win, sample):
    """Recorded: the story takes the hero from the pool to the corner of the island, where most of the picture is water."""
    pond, walk = sample("pond_water"), [sample(f"story_walk_{k}") for k in range(5)]
    w = World()
    w.areas[1] = Area(1, "pond", {(0, 0)})
    w.areas[1].paint(pond, (0, 0))
    now = win.t
    win.colours = lambda f: walk[max(0, min(4, int(win.t - now - 1)))]
    w.areas[2], w.last = Area(2, "island", {(0, 0)}), (2, (0, 0))
    w.areas[2].paint(walk[0], (0, 0))
    g = Game(win, w)
    assert w.area and w.area.id == 2 and w.areas[1].match(walk[4], (7, 7)) == 1.0
    g.wait(8)
    assert w.area and w.area.name == "island" and w.pos == (0, -26) and w.areas[1].visited == {(0, 0)}
    w.lost()
    w.last = None
    del w.areas[2]
    assert not w.recognise(walk[4])


def test_the_water_a_leaf_carried_us_across_is_forgotten(tmp_path):
    a, b = Area(1, "", {(0, r) for r in range(12)}), Area(2, "", {(0, 0)})
    a._fit((0, 12))
    a.canvas[:], a.seen[:] = water(*a.seen.shape), True
    for p in [(u, r) for u in range(-3, 4) for r in (*range(-3, 3), *range(10, 14))]:  # two shores
        x, y = a._corner(p)
        a.canvas[y + 112 - 8 : y + 112 + 9, x + 160 - 16 : x + 160 + 17] = (120, 90, 60)
    b.seen[500:700, 700:1000], b.canvas[:] = True, (120, 90, 60)
    leaf = {(0, 2): ("right", 1, (0, 11)), (0, 3): ("right", 2, (0, 0))}  # beside the shore, where it lay
    a.exits = {**leaf, (0, 6): ("right", 2, (0, 0)), (0, 7): ("left", 1, (0, 1))}  # noted on the way
    a.guesses, b.exits = {(0, 7)}, {(0, 0): ("up", 1, (0, 6)), (1, 0): ("up", 1, (0, 1))}
    a.save(tmp_path)
    b.save(tmp_path)
    w = World(tmp_path)
    a, b = w.areas[1], w.areas[2]
    assert a.exits == leaf and not a.guesses
    assert {0, 1, 2, 3, 10, 11} <= {r for _, r in a.visited} and not {5, 6, 7} & {r for _, r in a.visited}
    assert b.exits[(1, 0)] == ("up", 1, (0, 1)) and b.exits[(0, 0)][2] in a.visited  # it comes out at a shore
    w.area, w.pos = b, (0, 0)
    assert w.route(1, (0, 1)) and w.route(1, (0, 11))


def pond_and_island(shared=None):
    """One map with two places on it. In the views from both of them there is nothing but water, or `shared`."""
    a = Area(1, "pond", {(0, r) for r in range(4)} | {(20, r) for r in range(4)}, {(1, 0), (21, 1)})
    for p in a.visited:
        a._fit(p)
    a.seen = a.views(a.visited)
    a.canvas = water(*a.seen.shape) * a.seen[..., None]
    for p in ((0, 0), (20, 0)):
        x, y = a._corner(p)
        a.canvas[y + 80 : y + 140, x + 120 : x + 200] = (120, 90, 60)
    if shared is not None:
        both = a.views({(0, r) for r in range(4)}) & a.views({(20, r) for r in range(4)})
        a.canvas[both] = shared
    a.marks = {"leaf": (0, 2), "bridge": (20, 1)}
    a.exits = {(0, 3): ("up", 1, (20, 0)), (20, 0): ("down", 1, (0, 3)), (20, 3): ("up", 2, (0, 0))}
    return a


def test_another_place_drawn_onto_a_map_gets_its_own(win, tmp_path):
    w, a, b = World(tmp_path), pond_and_island(), Area(2, "palace", {(0, 0)})
    w.areas, b.exits = {1: a, 2: b}, {(0, 0): ("down", 1, (20, 3))}
    game = Game(win, w)
    game.saves = {"2": {"place": [1, [20, 2]]}, "3": {"place": [1, [0, 1]]}}
    w.area, w.pos = a, (20, 2)
    game.compare_maps()
    new = w.areas[3]
    assert w.area is new and w.pos == (20, 2) and w.last == (3, (20, 2)) and "#3" in w.describe()
    for area, u, marks, exits in (
        (a, 0, {"leaf": (0, 2)}, {(0, 3): ("up", 3, (20, 0))}),
        (new, 20, {"bridge": (20, 1)}, {(20, 0): ("down", 1, (0, 3)), (20, 3): ("up", 2, (0, 0))}),
    ):
        assert area.visited == {(u, r) for r in range(4)} and area.marks == marks and area.exits == exits
        assert (area.seen == area.views(area.visited)).all() and not area.canvas[~area.seen].any()
    assert (a.blocked, new.blocked) == ({(1, 0)}, {(21, 1)}) and b.exits[(0, 0)] == ("down", 3, (20, 3))
    assert [game.saves[s]["place"] for s in "23"] == [[3, [20, 2]], [1, [0, 1]]]
    again = World(tmp_path)
    assert sorted(again.areas) == [1, 2, 3] and again.last == (3, (20, 2)) and not again.areas[1].apart()


@pytest.mark.parametrize("shared", [(120, 120, 110), (8, 8, 8)])
def test_a_place_that_hangs_together_stays_one_map(shared):
    """By something seen from both sides. And where it is merely dark there is no telling."""
    assert pond_and_island().apart() == {(20, r) for r in range(4)}
    assert not pond_and_island(shared).apart()


def test_plain_water_does_not_join_two_maps(win):
    """The same water beside two places made one map of them, or would have done so again."""
    w = World()
    pond, island = w.areas[1], w.areas[2] = Area(1, "", {(0, r) for r in range(12)}), Area(2, "", {(0, r) for r in range(12)})
    for a in (pond, island):
        for p in a.visited:
            a._fit(p)
        a.seen = a.views(a.visited)
        a.canvas = water(*a.seen.shape) * a.seen[..., None]
    x, y = island._corner((0, 0))
    island.canvas[y : y + 40, x : x + 60] = (120, 90, 60)
    for r in (0, 6, 11, 0, 6, 11):
        w.area, w.pos = island, (0, r)
        x, y = island._corner(w.pos)
        w.rejoin(island.canvas[y : y + 200, x : x + 320].copy())
        w._compared.clear()
    assert sorted(w.areas) == [1, 2]


def test_a_stone_bridge_is_not_taken_for_another_one(sample):
    """Recorded: it fitted the bridge outside the town by 0.97, but three steps on, from post to post, nearly as well."""
    a, w = Area(1, "", {(u, 0) for u in range(5)}), World()
    a.canvas = sample("stone_bridge_map").copy()
    a.seen, a.origin = a.canvas.any(2), (192, 96)
    w.areas[1], f = a, sample("stone_bridge_elsewhere")
    assert a.match(f, (-3, 0)) > 0.95 and a.match(f, (-6, 0)) > 0.93
    assert not w.recognise(f)
    assert w.recognise(a.view((4, 0))) and w.pos == (4, 0)  # with the bank in view there is no doubt


def test_two_bridges_that_look_the_same_stay_two_maps():
    y, x = np.mgrid[:200, :320]
    posts = np.random.default_rng(5).integers(60, 200, (400, 6, 3), np.uint8)[(x + 2 * y) // 4, y % 24 // 4]  # the same 3 steps on
    w = World()
    for i in (1, 2):
        w.areas[i] = a = Area(i, "", {(u, 0) for u in range(0, 13, 3)})
        for p in sorted(a.visited):
            a.paint(posts, p)
    w.area = w.areas[2]
    for u in (0, 6, 12, 0, 6, 12):
        w.pos = (u, 0)
        w.rejoin(posts)
        w._compared.clear()
    assert sorted(w.areas) == [1, 2]


def test_a_town_drawn_a_second_time_beside_itself_is_drawn_once(win, tmp_path):
    """Taken for another bridge, a bridge had led into a second drawing of the town, and out of it into the first."""
    town, off = room(3, (1200, 3000)), (60, 25)

    def shot(p):
        dx, dy = to_px(p)
        return town[500 + dy : 700 + dy, 600 + dx : 920 + dx]

    way = [(5, r) for r in range(1, 41)]
    a, shop, hill = Area(1, "town"), Area(2, "shop", {(0, 0)}), Area(3, "hill", {(0, r) for r in range(-20, 6)})
    a.visited = {(0, 0), *way, *(add(p, off) for p in way), (65, 66), (66, 66)}
    a.paint(room(4)[:200, :320], (0, 0))
    for p in way:
        a.paint(shot(p), add(p, off))
        a.paint(shot(p), p)
    a.paint(shot((5, 41)), (65, 66))
    a.blocked, a.marks = {(6, 20), (66, 60)}, {"well": (5, 10), "gate": (0, 0)}
    a.exits = {(5, 40): ("right", 1, (65, 66)), (65, 66): ("left", 1, (5, 40)), (5, 20): ("up", 2, (0, 0)), (0, 0): ("down", 3, (0, -20)), (5, 1): ("left", 3, (0, 5))}
    a.guesses = {(65, 66), (5, 1)}
    shop.paint(room(5)[:200, :320], (0, 0))
    shop.exits = {(0, 0): ("down", 1, (5, 20))}
    for r in range(-20, 6):  # its last steps were on the bridge to the town
        hill.paint(shot((5, r)) if r > 0 else room(6)[300 + 8 * r : 500 + 8 * r, 400 + 16 * r : 720 + 16 * r], (0, r))
    hill.exits = {(0, -20): ("up", 1, (0, 0)), (0, 1): ("left", 1, (5, 1)), (0, 5): ("right", 1, (5, 5))}
    hill.marks = {"street": (0, 3), "rock": (0, -9)}
    for x in (a, shop, hill):
        x.save(tmp_path)
    w = World(tmp_path)
    a, shop, hill = (w.areas[i] for i in (1, 2, 3))
    assert a.visited == {(0, 0), *(add(p, off) for p in way), (65, 66), (66, 66)}
    assert a.exits == {(0, 0): ("down", 3, (0, -20))} and not a.guesses
    assert a.blocked == {(66, 45), (66, 60)} and {n: p for n, p in a.marks.items() if n != "street"} == {"well": (65, 35), "gate": (0, 0)}
    assert not (a.seen & ~a.views(a.visited)).any()
    assert shop.exits == {(0, 0): ("down", 1, (65, 45))}
    assert hill.exits == {(0, -20): ("up", 1, (0, 0))} and hill.visited == {(0, r) for r in range(-20, 1)}
    assert hill.marks == {"rock": (0, -9)} and a.marks["street"] == (65, 28)
    (tmp_path / "saves.json").write_text('{"2": {"place": [3, [0, 4]]}, "3": {"place": [1, [5, 9]]}, "4": {"place": [3, [0, -9]]}}')
    saves = Game(win, w, tmp_path).saves
    assert [tuple(saves[s]["place"][1]) for s in "234"] == [(65, 29), (65, 34), (0, -9)] and [saves[s]["place"][0] for s in "234"] == [1, 1, 3]
    w.area, w.pos = a, (0, 0)
    w.save()  # all that belong together, or the next start would find only half of it
    (tmp_path / "saves.json").unlink()
    again = World(tmp_path)
    assert not again.mended and all(again.areas[i].exits == w.areas[i].exits for i in (1, 2, 3))


def test_night_works_like_day(win):
    win.colours = tint
    win.talkers[(0, 3)] = [1, 2, 3]
    win.free[1].discard((0, 3))
    game = Game(win, World())
    game.walk_steps("right", 1)
    assert game.park() and win.menu
    game.resume()
    assert not win.menu
    game.walk_steps("right", 1)
    assert win.pos == (0, 2)
    rep = game.interact("right")
    assert len(rep.pages) == 3 and not win.pages
    win.fight = FakeFight()
    assert in_battle(win.capture())


def sepia(f, name=(104, 180, 72), body=(196, 164, 68)):
    """A flashback, with the colours of names and speech as recorded."""
    out = np.round(f * (1.0, 0.9, 0.4)).astype(np.uint8)
    out[(f == NAME).all(2)], out[(f == BODY).all(2)] = name, body
    return out


@pytest.mark.parametrize("colours", (sepia, lambda f: sepia(f, (100, 174, 69), (189, 158, 65))))  # the second is a darker scene
def test_a_flashback_is_yellow_and_its_pages_turn_by_themselves(win, colours):
    win.colours, win.turns = colours, 0.8
    game = Game(win, World())
    win.pages, win.page_t = [1, 2, 3], win.t
    rep = game.wait(5)
    assert len(rep.pages) == 3 and not win.pages, rep.text
    assert "space" not in win.taps
    body = [vision._is(daylight(p), BODY).sum() for p in rep.pages]
    assert min(body) > 400, body  # every page to its last letter


def test_both_speakers_of_a_flashback_are_on_the_page(win):
    win.colours, win.turns = sepia, 0.8
    game = Game(win, World())
    win.pages, win.page_t, win.answer = [1], win.t, 2
    rep = game.wait(5)
    assert len(rep.pages) == 1 and rep.pages[0].shape[0] == 200, rep.text


@pytest.mark.parametrize("colours", (sepia, lambda f: f))
def test_pages_with_an_arrow_need_the_key_in_a_flashback_too(win, colours):
    win.colours = colours
    win.pages, win.page_t = [1, 2], win.t
    rep = Game(win, World()).wait(5)
    assert len(rep.pages) == 2 and win.taps == ["space"] * 2, rep.text


def test_yellow_things_by_day_are_no_flashback():
    f = np.full((200, 320, 3), (60, 50, 20), np.uint8)
    f[50:60, 50:60] = (252, 220, 132)  # narration, lava
    assert daylight(f) is f
    f[50:60, 50:60] = (255, 255, 106)  # a lamp in the opening film
    assert daylight(f) is f
    f[50:60, 50:60] = (252, 228, 100)  # white in a flashback
    assert daylight(f) is not f


def test_an_unreadable_menu_is_not_left_open(win):
    win.colours = lambda f: f[..., ::-1] // 2  # colours nobody has taught us
    game = Game(win, World())
    game.walk_steps("right", 1)
    assert not game.park() and not win.menu
    game.walk_steps("right", 1)
    assert win.pos == (0, 2)


def test_the_same_map_by_day_and_by_night(win):
    game = Game(win, World())
    game.walk_steps("right", 3)
    win.colours = tint
    game.sync()
    game.walk_steps("up", 2)
    assert list(game.world.areas) == [1] and game.world.pos == (2, 3)


def test_a_menu_the_player_opened_stays_open_for_the_next_keys(win):
    game = Game(win, World())
    game.walk_steps("right", 1)
    game.press(["esc"])
    game.pause()
    game.resume(keep_menu=True)
    assert win.menu
    game.pause()
    game.resume()
    assert not win.menu


def test_a_fire_is_not_an_open_menu(win):
    def fire(f):
        f = f.copy()
        if not win.menu:
            f[52:62, 22:40] = (252, 212, 100)  # as bright as the chosen row of the main menu, and in the same place
        return f

    win.colours = fire
    game = Game(win, World())
    rep = game.walk_steps("right", 2)
    assert game.world.pos == win.pos == (0, 2) and not win.menu, rep.text
    game.pause()
    game.resume()
    assert not win.menu


def test_the_bark_of_a_big_tree_is_not_a_menu_page(win):
    # Colours and shares as measured where it happened: all of them are in the wood of the status page as well.
    colours = [(100, 64, 36), (88, 52, 28), (112, 76, 48), (100, 80, 52), (88, 68, 44), (72, 52, 32), (112, 92, 64)]
    pick = np.random.default_rng(2).choice(len(colours), (200, 20), p=[0.34, 0.22, 0.16, 0.10, 0.08, 0.06, 0.04])
    bark = np.array(colours, np.uint8)[pick]

    def tree(f):
        f = f.copy()
        f[:, 300:] = bark
        return f

    win.colours = tree
    game = Game(win, World())
    rep = game.walk_steps("right", 2)
    assert win.pos == (0, 2) and "走了 2 步" in rep.text, rep.text
    assert "菜单" not in game.wait(1).text and game.situation() == "map"
    win.colours = lambda f: tint(tree(f))
    assert read_text_state(win.capture()).kind == "none"


def lava(which: int) -> np.ndarray:
    """Two pieces of lava as recorded, both taken for the ▼ of a finished page: the shore, and what shows beside a head."""
    shades = {
        "a": (252, 200, 112), "b": (240, 184, 96), "c": (252, 220, 132), "d": (224, 164, 84), "e": (212, 144, 72), "f": (236, 200, 164),
        "g": (220, 184, 140), "h": (144, 84, 44), "i": (132, 72, 32), ".": (0, 0, 0), "k": (48, 16, 0), "l": (164, 160, 144),
        "m": (64, 52, 36), "n": (180, 108, 84), "o": (196, 132, 108), "r": (156, 128, 88), "s": (168, 144, 108), "t": (196, 180, 144),
        "u": (136, 120, 88), "w": (184, 164, 124), "x": (148, 136, 104), "y": (188, 180, 152),
    }
    rows = (
        ("abbbaabaabbb", "bcaaaaaaaabb", "dbbbaaaaaaab", "dbbaaaaabbbb", "edbbaafgbbbb", "eedbbaffggbb", "hedbbafabbaa", "ieedbbabbacc"),
        ("..oaaabaaa..", ".oaaaaaaaklm", "naaaaaaakm.u", "rstaaaaab.uu", "wtrwaaabbxyx", "wrssrabaxyyx", "rsttwubc.yyx"),
    )[which]
    return np.array([[shades[c] for c in row] for row in rows], np.uint8)


@pytest.mark.parametrize("which", (0, 1))
def test_glowing_lava_is_not_the_arrow_of_a_finished_page(win, which):
    piece = lava(which)
    h, w = piece.shape[:2]

    def glow(f):
        f = f.copy()
        if win.pos != (0, 0) or win.t > 5:
            f[84 : 84 + h, 185 : 185 + w] = piece
        return f

    win.colours = glow
    game = Game(win, World())
    rep = game.walk_steps("up", 20)  # to the shore
    assert win.pos == (8, 0) and "走了 8 步，然后被挡住了" in rep.text, rep.text
    assert (9, 0) in game.world.area.blocked and "space" not in win.taps
    rep = game.walk_steps("down", 3)  # and away again
    assert win.pos == (5, 0) and "走了 3 步" in rep.text, rep.text


def test_the_arrow_of_a_finished_page_is_seen_in_front_of_lava():
    glow, rim = (240, 184, 96), (40, 48, 48)
    f = np.full((200, 320, 3), glow, np.uint8)
    for k in range(5):
        f[60 + k, 239 + k : 250 - k] = rim
        f[60 + k, 240 + k : 249 - k] = (244, 228, 108)
    f[65, 244] = rim
    assert read_text_state(f).kind == "talk" and read_text_state(f).complete
    f[(f == rim).all(2)] = glow  # the same shape without the dark rim is no arrow
    assert read_text_state(f).kind == "none"


@pytest.mark.parametrize("lost", (0, 1, 2))
def test_saving_while_the_map_still_fades_in_after_a_battle(win, lost):
    game = Game(win, World())
    game.walk_steps("right", 1)
    win.lose_taps = lost  # the game does not listen yet
    rep = game.save_game("here", {})
    assert win.saved == [2] and "已存到进度 2" in rep.text and not win.menu, rep.text


@pytest.mark.parametrize("goods", (1, 2))
def test_saving_with_the_item_list_open(win, goods):
    game = Game(win, World())
    game.walk_steps("right", 1)
    win.goods = goods
    rep = game.save_game("here", {})
    assert win.saved == [2] and not win.menu and not win.goods, rep.text


def test_saving_in_a_fight_fails_without_pressing_on(win):
    g, f = fight(win)
    n = len(win.taps)
    assert "存档失败" in g.save_game("here", {}).text and not win.saved
    assert win.taps[n:].count("esc") <= 5


class Title(FakeWindow):
    """The recorded title screen. As recorded, esc begins a new story just like space on the first row."""

    def __init__(self, picture, stuck=False):
        super().__init__()
        self.rows, self.stuck, self.new, self.loaded, self.dark_until = [0], stuck, False, 0, -1.0
        gold, pale = (np.abs(picture.astype(int) - c).max(2) <= 10 for c in (vision.CHOSEN, BODY))
        first, second = np.zeros((2, 200, 320), bool)
        first[95:110, 125:189], second[112:127, 125:189] = gold[95:110, 125:189], pale[112:127, 125:189]
        other = picture.copy()
        other[first], other[second] = BODY, vision.CHOSEN
        self.looks = picture, other

    def tap(self, k, ms=60):
        if self.new or self.loaded:
            return super().tap(k, ms)
        self.release()
        self.sleep(ms / 1000)
        self.taps.append(k)
        if k in ("up", "down"):
            self.rows[-1] = (self.rows[-1] + (1 if k == "down" else -1)) % (2 if len(self.rows) == 1 else 5)
        elif len(self.rows) == 2:
            if k == "esc":
                self.rows.pop()
            else:
                self.loaded, self.dark_until = self.rows[-1] + 1, self.t + 3
        elif k == "esc" or self.rows == [0]:
            self.new, self.dark_until = True, self.t + 3
        elif not self.stuck:
            self.rows.append(0)

    def _draw(self):
        if self.new or self.loaded:
            f = super()._draw()
            return f if self.t >= self.dark_until else np.zeros_like(f)
        self.sleep(0.03)
        f = self.looks[self.rows[0]].copy()
        if len(self.rows) == 2:
            x0, x1, ys = Game.SLOTS
            for i, y in enumerate(ys):
                f[y - 15 : y + 15, x0 - 10 : x1 + 45] = vision.BOX
                f[y - 5 : y + 5, x0 + 3 : x1 - 2] = (230, 190, 90) if i == self.rows[1] else (40, 40, 40)
        return f


@pytest.mark.parametrize("row", (0, 1))
def test_a_game_is_loaded_from_the_title_screen(sample, row):
    win = Title(sample("title_screen"))
    win.rows = [row]
    g = Game(win, World())
    g.saves = {"4": {"time": 5, "label": "wood", "place": None}}
    g.world.new_area(win.rooms[1][350:550, 500:820].copy())  # where it was saved
    g.world.lost()
    ok, rep = g.load_game(4)
    assert ok and win.loaded == 4 and not win.new and "esc" not in win.taps, (win.taps, rep.text)
    assert win.t > win.dark_until and g.world.area, rep.text


def test_no_new_story_begins_when_the_title_screen_does_not_answer(sample):
    win = Title(sample("title_screen"), stuck=True)
    g = Game(win, World())
    g.saves = {"4": {"time": 5, "label": "wood", "place": None}}
    ok, rep = g.load_game(4)
    assert not ok and "标题画面" in rep.text and not win.new and "esc" not in win.taps, (win.taps, rep.text)


def test_the_title_screen_is_a_menu_and_not_read_away(sample):
    win = Title(sample("title_screen"))
    for f in win.looks:
        assert vision.title_open(f) and read_text_state(f).kind == "menu"
    g = Game(win, World())
    for rep in (g.wait(3), g.walk_steps("up", 1), g.walk_legs([("up", 1)]), g.save_game("here", {})):
        assert not win.taps and not win.new, rep.text
    assert not vision.title_open(sample("cry_before")) and not vision.title_open(np.zeros((200, 320, 3), np.uint8))


def test_two_maps_of_one_place_are_joined(win, tmp_path):
    win.pos = (0, 6)
    game = Game(win, World(tmp_path))
    game.walk_steps("right", 2)
    game.world.area.name = "town"
    game.walk_steps("right", 3)  # through the door
    win.room, win.pos = 1, (-8, -8)  # back in the first room, at a side never seen
    game.walk_steps("up", 1)
    assert game.world.area.name == "" and len(game.world.areas) == 2
    game.world.area.marks["corner"] = game.world.pos
    game.world.area.name = "market"
    for _ in range(4):
        game.walk_steps("right", 5)
        game.walk_steps("up", 3)
    w = game.world
    assert w.area.name == "town" and len(w.areas) == 1 and add(w.pos, (0, 6)) == win.pos
    assert w.area.marks == {"corner": (-7, -14), "market": (-8, -14)}
    again = World(tmp_path)
    assert sorted(again.areas) == sorted(w.areas) and again.areas[w.area.id].marks["corner"] == (-7, -14)


def ripple(win, far=3.4):
    """Every row of the picture sways to the sides, a little further on in every picture."""
    count = iter(range(10**9))

    def sway(f):
        t, out = next(count), f.copy()
        for y in range(len(f)):
            out[y] = np.roll(f[y], round(far * np.sin(y / 5 + t / 2)), 0)
        return out

    win.colours = sway


SWAYS = pytest.mark.parametrize("grain, far", ((10, 3.4), (5, 2.4)))  # flowers and gravel: a small sway changes half of it


@SWAYS
def test_a_rippling_place_is_one_place(win, grain, far):
    win.rooms[1] = room(1, grain=grain)
    ripple(win, far)
    game = Game(win, World())
    game.walk_steps("right", 3)
    game.world.lost()  # as after a battle
    game.sync()
    game.walk_steps("up", 2)
    assert list(game.world.areas) == [1] and game.world.pos == win.pos == (2, 3)
    assert min(game.world.area.match(win.capture(), win.pos) for _ in range(12)) > 0.9  # whatever the sway
    assert game.world.area.match(win.capture(), (0, 0)) < 0.5


@pytest.mark.parametrize("hunter, end", ((9, None), (2.5, "进入了战斗")))
def test_after_a_fight_we_run_before_the_next_one_begins(win, hunter, end):
    """The place is new to us, its picture never rests, the arrows do nothing at first, and somebody attacks again soon."""
    g = Game(win, World())
    g.walk_steps("up", 1)
    ripple(win)
    sway = win.colours
    win.colours = lambda f: f if win.spoils or win.fight else sway(f)
    g.fight.begin()
    win.room, win.pos, win.spoils, win.deaf, win.hunter = 2, (6, 5), True, 1.5, hunter
    g.world.lost()
    last = g.world.last
    r = g.walk_legs([("left", 3), ("down", 12)])
    assert len(r.pages) == 1 and win.taps == ["space"] and r.ok, r.text
    assert len(g.world.areas) == 1 and g.world.last == last and not g.world.areas[1].exits, "the map to count steps on is gone"
    if end:
        assert end in r.text and win.fight and g.world.area is None, r.text
    else:
        assert win.pos == (-6, 2) and "左上走了 3 步，向左下走了 12 步。" in r.text and not win.fight, r.text


def monster(win, w=110):
    """Something big stands beside us and hides a part of the picture: 14% if it is 110 wide."""
    calm = win.colours

    def draw(f):
        f = calm(f).copy()
        if not (win.spoils or win.fight):
            f[70:150, 20 : 20 + w] = (200, 40, 30)
        return f

    win.colours = draw


def test_ripples_are_told_from_what_really_moves(win):
    ripple(win)
    a, b = win.capture(), win.capture()
    assert vision.changed(a, b) > 0.02 and vision.only_ripples(a, b)
    assert not vision.only_ripples(a, np.roll(a, 1, 1)), "the picture scrolls"
    assert not vision.only_ripples(a, (b * 0.7).astype(np.uint8)), "it fades"
    win.pos = (0, 1)
    assert not vision.only_ripples(b, win.capture()), "a step"


def test_a_won_fight_is_over_although_the_place_is_new_and_ripples(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    g.fight.begin()
    win.room, win.pos, win.spoils = 2, (3, 3), True
    g.world.lost()
    ripple(win)
    sway = win.colours
    win.colours = lambda f: f if win.spoils or win.fight else sway(f)
    g.sync()  # the player looks at the spoils
    win.tap("space")
    t = win.t
    r = g.walk_steps("right", 3)
    assert win.pos == (3, 6) and win.t - t < 2.5, (r.text, win.t - t)


def test_a_message_in_the_middle_of_a_fight_does_not_end_it(win):
    g, f = fight(win)
    f.speech = [1]
    g.battle_orders([{"act": "attack"}, {"act": "attack"}])
    assert not g.fight.ended
    one = win.capture().copy()
    one[60:85, 80:180] = vision.BOX
    assert not vision.spoils(one)
    one[105:130, 60:190] = vision.BOX
    assert vision.spoils(one)


def test_the_place_is_kept_while_walking_with_single_keys_beside_a_monster(win):
    win.free[1] |= {(0, r) for r in range(-14, 9)}
    win.pos = (0, 8)
    g = Game(win, World())
    g.walk_steps("left", 20)
    g.walk_steps("right", 20)
    monster(win)
    g.press(["left"] * 15)
    assert g.world.area and g.world.pos == (0, -15) and win.pos == (0, -7)
    g.world.lost()  # another fight
    g.sync()
    assert g.world.area and g.world.pos == (0, -15) and len(g.world.areas) == 1


def test_where_we_stood_before_a_fight_a_big_monster_does_not_matter(win):
    g = Game(win, World())
    g.walk_steps("up", 2)
    home = g.world.area
    monster(win, 210)
    assert 0.72 < home.match(win.capture(), (2, 0)) < 0.8
    g.world.lost()
    assert g.sync() is not None and g.world.area is home and g.world.pos == (2, 0)
    g.world.lost()
    g.world.last = (home.id, (2, 3))  # three steps away it is not enough
    assert not g.world.recognise(win.capture())


def test_a_rippling_place_with_a_monster_in_it(win):
    win.rooms[1] = room(1, grain=5)  # so fine that a ripple changes more than half of it
    g = Game(win, World())
    g.walk_steps("up", 2)
    ripple(win)
    monster(win, 210)
    home = g.world.area
    assert min(home.match(win.capture(), (2, 0)) for _ in range(12)) > 0.7
    assert max(home.match(win.capture(), p) for p in ((0, 0), (2, 1), (1, 0), (2, 2)) for _ in range(6)) < 0.55


@pytest.mark.parametrize("sways", (False, True))
def test_a_monster_drawn_on_the_map_goes_once_we_see_the_ground(win, sways):
    if sways:
        ripple(win)
    calm = win.colours
    monster(win, 150)
    win.pos = (0, -4)
    g = Game(win, World())
    g.sync()
    a = g.world.new_area(win.capture())  # new ground, the monster included
    win.colours = calm
    fits = lambda: min(a.match(win.capture(), g.world.pos) for _ in range(12))  # noqa: E731 (used at once)
    assert KNOWN_AREA < fits() < 0.9
    g.walk_steps("right", 5)
    g.walk_steps("left", 5)
    assert g.world.pos == (0, 0) and win.pos == (0, -4) and fits() > 0.95


def test_whoever_follows_us_is_not_drawn_on_known_ground(win):
    win.rooms[1] = room(1, grain=5)  # so fine that no picture passes for one without ripples
    ripple(win)
    g = Game(win, World())
    g.walk_steps("right", 6)
    a = g.world.area
    before, seen = a.canvas.copy(), a.seen.copy()
    calm = win.colours

    def friend(f):
        f = calm(f).copy()
        f[70:118, 110:130] = (230, 230, 230)  # as wide as in the game
        return f

    win.colours = friend
    g.walk_steps("left", 6)
    white = (a.canvas == 230).all(2) & ~(before == 230).all(2)
    assert g.world.pos == win.pos == (0, 0) and not white[seen].any()


def test_after_a_defeat_we_are_where_the_game_was_saved(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    g.walk_steps("down", 1)
    g.save_game("start", {})
    g.walk_steps("right", 7)
    g._left = (1, win.pos, "down")  # the last fight began on a step down
    g.fight.begin()
    win.fight = FakeFight()
    win.fight.mode = "lost"
    g.sync()
    assert g.fight.lost
    win.fight, win.pos = None, (0, 0)
    monster(win)
    r = g.walk_steps("up", 2)
    assert list(g.world.areas) == [1] and g.world.pos == win.pos == (2, 0) and not g.world.area.exits, r.text


def test_after_loading_an_older_game_a_defeat_leads_back_to_that_one(win):
    g = Game(win, World())
    g.saves = {"2": {"time": 5, "label": "", "place": [1, [0, 0]]}, "3": {"time": 9, "label": "", "place": [1, [4, 4]]}}
    g._defeated()
    assert g.world.last == (1, (4, 4))
    g.saves["2"]["loaded"] = 12
    g._defeated()
    assert g.world.last == (1, (0, 0))


@pytest.mark.parametrize("n, exits", ((2, 1), (7, 0)))
def test_far_from_where_we_came_in_there_is_no_way_out(win, n, exits):
    g = Game(win, World())
    g.walk_steps("up", 1)
    g._left = (1, (1, 0), "up")  # a fight began on this step, perhaps behind an exit
    g.world.lost()
    win.room, win.pos = 2, (0, -5)
    g.press(["right"] * n)
    g.walk_steps("up", 1)
    assert len(g.world.areas) == 2 and len(g.world.area.exits) == exits


def test_maps_are_joined_although_a_monster_is_drawn_on_one(win):
    win.pos = (0, -8)
    g = Game(win, World())
    g.walk_steps("right", 14)
    g.save_game("before", {})
    g.world.last = None
    g.world.lost()
    monster(win)
    second = g.world.new_area(win.capture())  # not recognised, for whatever reason
    g.saves["3"] = {"time": 1, "label": "after", "place": [second.id, [0, 0]]}
    first = g.world.areas[1]
    first.exits[(0, 14)] = ("down", second.id, (0, 0))
    first.exits[(0, 7)] = ("down", second.id, (0, 0))  # seven steps of plain ground from there
    first.exits[(0, 3)] = ("up", 5, (0, 0))
    g.walk_steps("left", 6)
    g.walk_steps("left", 6)
    g.compare_maps()
    assert list(g.world.areas) == [1] and add(g.world.pos, (0, -8)) == win.pos
    assert list(first.exits) == [(0, 3)]
    assert [s["place"] for s in g.saves.values()] == [[1, (0, 14)]] * 2


def test_legs_on_a_known_map(win):
    win.free[1] -= {(0, 3)}
    g = Game(win, World())
    g.walk_steps("right", 1)
    r = g.walk_legs([("right", 5), ("up", 2), ("right", 3)])
    assert g.world.pos == win.pos == (2, 5) and "走了 1 步被挡住，" in r.text and (0, 3) in g.world.area.blocked, r.text
    assert "新地方" in g.walk_legs([("down", 2), ("right", 9), ("up", 1)]).text and win.room == 2


def test_legs_in_a_place_just_entered_are_kept_on_its_map(win):
    """Recorded in an inn, upstairs and down: travel knew no way out of it."""
    g = Game(win, World())
    g.world.new_area(win.capture()).name = "street"
    g.walk_steps("right", 9)
    assert win.room == 2 and g.world.area is None
    r = g.walk_legs([("right", 3), ("up", 2)])
    assert win.pos == (2, -5) and "走了 3 步，" in r.text, r.text
    w = g.world
    assert w.area.id == 2 and w.pos == (2, 3) and w.area.exits == {(0, 0): ("left", 1, (0, 8))} and w.areas[1].exits[(0, 8)] == ("right", 2, (0, 0))
    g.travel("street")
    assert win.room == 1


def test_where_a_story_has_led_the_hero_is_no_way_back(win):
    """As recorded: the scene changed, the story walked him up the hall, and then they talked. Travel looked for the door there."""
    win.leaves[(2, (0, -8))], sleep, led = "rrrruuu", win.sleep, []

    def story(s):
        sleep(s)
        if win.room == 2 and not led and win.t > win.fade_until:
            led.append(win.t)
            win.ride = win.t
        elif led and win.ride is None and len(led) == 1:
            led.append(win.t)
            win.pages, win.page_t = [1, 2], win.t

    win.sleep = story
    g = Game(win, World())
    g.world.new_area(win.capture()).name = "yard"
    r = g.walk_steps("right", 9)
    assert win.room == 2 and win.pos == (3, -4) and "出现了文字" in r.text and len(r.pages) == 2, r.text
    g.walk_steps("up", 1)
    w = g.world
    assert w.area.id == 2 and w.areas[1].exits[(0, 8)][:2] == ("right", 2) and not w.area.exits
    before = win.pos
    assert "还不知道怎么" in g.travel("yard").text and win.pos == before


@pytest.mark.parametrize("spoken", [False, True])
@pytest.mark.parametrize("on", [False, True])
def test_there_is_no_way_back_from_a_scene_the_story_went_on_to(win, on, spoken):
    """As recorded: a step onto the platform before a tower, up its outside, onto the roof, and then we stood in a hall inside.
    The way back to the platform was assumed there."""
    win.rooms[3], win.free[3] = room(3), win.free[2]
    g = Game(win, World())
    g.world.new_area(win.capture()).name = "platform"
    if spoken:
        sleep, said = win.sleep, []

        def story(s):
            sleep(s)
            if win.room == 2 and not said and win.t > win.fade_until:
                said.append(win.t)
                win.pages, win.page_t = [1, 2], win.t

        win.sleep = story
    r = g.walk_steps("right", 9)
    assert win.room == 2 and g.world.area is None and len(r.pages) == 2 * spoken, r.text
    if on:
        win.room, win.pos = 3, (2, 2)
    g.wait(1)
    assert g._begin_walk() is None
    w = g.world
    assert w.area.id == 2 and w.areas[1].exits == {(0, 8): ("right", 2, (0, 0))}
    assert w.area.exits == ({} if on else {(0, 0): ("left", 1, (0, 8))}) and w.area.guesses == set(w.area.exits)


@pytest.mark.parametrize("behind, now, exits", [("tower_roof", "tower_inside", 0), ("tower_inside", "tower_inside", 1), ("swaying_garden_a", "swaying_garden_b", 1)])
def test_recorded_scenes_the_story_went_on_to_or_not(sample, behind, now, exits):
    """In the garden everything sways, but it is the same place."""
    game = Game.__new__(Game)
    game.world, game.night, game._left, game._back = World(), False, (1, (-11, 39), "up"), None
    game.world.areas[1] = Area(1, "", {(-11, 39)})
    game._look_behind(sample(behind))
    game.world.new_area(game._view(sample(now)))
    game._link()
    assert len(game.world.area.exits) == exits and game.world.areas[1].exits == {(-11, 39): ("up", 2, (0, 0))}


def test_legs_do_not_choose_anything_or_walk_in_a_fight(win):
    g = Game(win, World())
    g.walk_steps("up", 1)
    win.spoils = True  # two boxes without a fight: a choice
    r = g.walk_legs([("right", 5)])
    assert "没有走动" in r.text and win.spoils and not win.taps and not r.ok, r.text
    win.spoils, win.fight = False, FakeFight()
    r = g.walk_legs([("right", 5)])
    assert "正在战斗" in r.text and not win.taps and win.pos == (1, 0), r.text


@pytest.mark.parametrize("search, bare, pressed", [(1.0, 0.5, []), (0.0, 0.5, ["down"])])
def test_legs_stop_when_a_fight_shows_its_panels_late(win, search, bare, pressed):
    """As recorded: the battlefield had no panels yet when we looked for it on all maps. Then the arrows, leg after leg, moved the
    cursor of the command wheel, and each was reported as blocked."""
    g = Game(win, World())
    g.walk_steps("up", 1)
    recognise, key_down, keys = g.world.recognise, win.key_down, []
    g.world.recognise = lambda *a: (win.sleep(search), recognise(*a))[1]
    win.key_down = lambda k: (keys.append(k), key_down(k))[1]
    win.fight, start = FakeFight(bare=bare), win.t
    r = g.walk_legs([("down", 5), ("left", 5), ("up", 5)])
    assert keys == pressed and win.key is None and win.t - start < 2, (keys, win.t - start)
    assert "战斗" in r.text and "挡住" not in r.text and not r.ok, r.text
    assert g.world.area is None and g.situation() == "battle" and not g.world.areas[1].blocked


def test_legs_while_an_unknown_map_still_fades_in(win):
    g = Game(win, World())
    win.room, win.fade_until = 2, win.t + 1.2
    r = g.walk_legs([("right", 4)])
    assert win.pos == (0, 4) and "走了 4 步。" in r.text, r.text


@SWAYS
def test_two_maps_of_a_rippling_place_are_joined(win, grain, far):
    win.rooms[1] = room(1, grain=grain)
    ripple(win, far)
    win.pos = (0, 6)
    game = Game(win, World())
    game.walk_steps("right", 5)
    win.room, win.pos = 1, (-8, -8)
    game.walk_steps("up", 1)
    assert len(game.world.areas) == 2
    for _ in range(4):
        game.walk_steps("right", 5)
        game.walk_steps("up", 3)
    assert len(game.world.areas) == 1 and add(game.world.pos, (0, 6)) == win.pos


@SWAYS
def test_a_ripple_leaves_no_trace_on_the_map(win, grain, far):
    win.rooms[1] = room(1, grain=grain)
    game = Game(win, World())
    game.walk_steps("right", 6)
    before, seen = game.world.area.canvas.copy(), game.world.area.seen.copy()
    calm = win.colours
    ripple(win, far)
    for way in ("left", "up", "right", "down"):
        game.walk_steps(way, 6)
    a, win.colours = game.world.area, calm
    assert game.world.pos == win.pos and (a.canvas[seen] == before[seen]).all()
    v = win.capture()
    x, y = a._corner(win.pos)
    part = np.s_[y : y + 200, x : x + 320]
    off = abs(a.canvas[part].astype(int) - v).max(2) > 14
    assert off[a.seen[part] & _mask].mean() < 0.1, "new ground is drawn as if nothing had moved"


@SWAYS
def test_a_place_only_seen_rippling_is_found_again(win, grain, far):
    win.rooms[1] = room(1, grain=grain)
    ripple(win, far)
    win.pos = (-8, -8)
    game = Game(win, World())
    for way in ("up", "right", "up", "right"):
        game.walk_steps(way, 8)
    assert add(game.world.pos, (-8, -8)) == win.pos == (8, 8) and list(game.world.areas) == [1]
    assert min(game.world.area.match(win.capture(), game.world.pos) for _ in range(12)) > 0.9


def test_joining_maps_removes_the_exits_that_were_none(win):
    game = Game(win, World())
    game.walk_steps("right", 5)  # the last step leads through the door
    w, first = game.world, game.world.areas[1]
    split = Area(7)
    split._fit((0, 0))
    split.visited, split.exits = {(0, 0), (0, 1)}, {(0, 0): ("left", 1, (3, 3)), (4, 4): ("up", 2, (0, 0))}
    w.areas[7] = split
    first.exits[(3, 3)] = ("right", 7, (0, 0))  # cut off by a battle in the middle of the room
    real = dict(first.exits)
    w.merge(split, first, (3, 3))
    assert first.exits == {p: e for p, e in real.items() if e[1] == 2} | {(7, 7): ("up", 2, (0, 0))}


def test_travel_to_a_mark_beside_the_way_keeps_to_known_ground(win):
    win.free[1] -= {(u, 0) for u in range(-7, 9)}  # a long wall, open at one end
    game = Game(win, World())
    win.pos = (4, 2)
    game.walk_steps("down", 12)
    game.walk_steps("left", 4)
    game.walk_steps("up", 12)
    assert win.pos == (4, -2)
    game.world.area.marks["chest"] = add(game.world.pos, (0, 3))  # on the other side, one step off the way we came
    before = set(game.world.area.blocked)
    rep = game.travel("chest")
    assert win.pos == (4, 1) and game.world.area.blocked == before, rep.text
    assert "前往chest" in rep.text and "走到 (0, -1)" in rep.text, rep.text


def test_a_gap_in_the_walked_ground_is_crossed_where_it_is_smallest(win):
    """The story had walked the hero across it. Travel went straight for the goal over ground never tried, into a corner."""
    win.free[1] -= {(u, 0) for u in range(-7, 9)}  # a long wall, open at one end
    game = Game(win, World())
    win.pos = (4, 2)
    for key, n in (("down", 12), ("left", 4), ("up", 12)):
        game.walk_steps(key, n)
    area = game.world.area
    area.marks["bridge"] = game.world.pos
    for key, n in (("down", 12), ("right", 4), ("up", 12)):
        game.walk_steps(key, n)
    assert win.pos == (4, 2) and game.world.pos == (0, 0) and area.marks["bridge"] == (0, -4)
    gap, before = {(-12, -1)}, set(area.blocked)  # across the wall it would be 3 unknown tiles
    assert gap <= area.visited
    area.visited -= gap
    rep = game.travel("bridge")
    assert win.pos == (4, -2) and area.blocked == before and gap <= area.visited, rep.text


def test_a_point_on_the_big_map_stays_the_same_point_while_we_walk(win):
    """The small map beside every game picture had taken its place: the walk set off for a tile 146 steps away."""
    game = Game(win, World())
    game.walk_steps("up", 2)
    w = game.world
    w.map_picture((960, 720))
    points = [(300, 200), (480, 360), (232, 600)]
    before = [w.map_tile_at(*p) for p in points]
    for key in ("right", "up"):
        game.walk_steps(key, 3)
        game.picture()
    w.area._fit((40, 40))  # new ground far away: the map gets larger
    assert [w.map_tile_at(*p) for p in points] == before
    game.walk_steps("down", 5)
    game.walk_steps("right", 12)
    game.walk_steps("up", 1)
    assert w.area.id == 2 and w.map_tile_at(*points[0]) is None  # that map shows another area


def test_a_short_cry_is_text_and_no_obstacle(win):
    """"…!!" held the hero in front of a door, and the door was kept as an obstacle for good."""
    win.cries = {(1, (0, 2))}
    game = Game(win, World())
    rep = game.walk_steps("right", 5)
    assert win.pos == game.world.pos == (0, 2) and len(rep.pages) == 1 and not win.cry, rep.text
    assert not game.world.area.blocked
    game.walk_steps("right", 3)
    assert win.pos == (0, 5)


@pytest.mark.parametrize("door", [0, 1, None])
def test_a_door_that_was_shut_is_tried_again(win, door):
    wall = {(2, r) for r in range(-8, 9)}
    win.free[1] -= wall
    game = Game(win, World())
    for r in (0, 1):  # the door was shut when we came from this side…
        win.pos = (0, r)
        game.walk_steps("up", 4)
        assert win.pos == (1, r)
    win.pos = (3, 1)  # …and we have been behind it, by another way
    game.walk_steps("up", 3)
    game.walk_steps("left", 1)
    game.world.area.marks["behind"] = game.world.pos
    game.walk_steps("down", 3)
    win.pos = (1, 0)
    game.walk_steps("down", 1)
    assert win.pos == game.world.pos == (0, 0) and {(2, 0), (2, 1)} <= game.world.area.blocked
    if door is not None:
        win.free[1].add((2, door))
    rep = game.travel("behind")
    if door is None:
        assert "处障碍" in rep.text and {(2, 0), (2, 1)} <= game.world.area.blocked, rep.text
    else:
        assert win.pos == (6, 0) and (2, door) not in game.world.area.blocked, rep.text


@pytest.mark.parametrize("gone", [True, False])
@pytest.mark.parametrize("goal", [(4, 0), (6, 0)])
def test_an_old_obstacle_on_ground_never_walked_is_tried_again(win, goal, gone):
    """A monkey sat on the only branch. It left, but its tile stayed an obstacle, and nobody had been behind it yet."""
    win.free[1] = {(u, 0) for u in range(9)}  # a branch, nothing beside it
    win.free[1].discard((4, 0))
    game = Game(win, World())
    area = game.world.area or game.world.new_area(win.capture())
    game.walk_steps("up", 8)
    assert win.pos == game.world.pos == (3, 0) and area.blocked == {(4, 0)}
    area.blocked |= {(u, r) for u in range(-1, 4) for r in (-1, 1)} | {(-1, 0)}  # felt out before
    before = set(area.blocked)
    if gone:
        win.free[1].add((4, 0))
    t = win.t
    rep = game.walk_to(*click((goal[0] - 3, 0)))
    if gone:
        assert win.pos == game.world.pos == goal and (4, 0) not in area.blocked, rep.text
    else:
        assert win.pos == (3, 0) and before <= area.blocked and win.t - t < 5, rep.text
        assert ("走不上去" if goal == (4, 0) else "没有路") in rep.text, rep.text


def test_talking_to_somebody_behind_an_old_obstacle(win):
    win.free[1] = {(u, 0) for u in range(6)} - {(3, 0)}
    win.talkers[(6, 0)] = [1]
    game = Game(win, World())
    area = game.world.area or game.world.new_area(win.capture())
    game.walk_steps("up", 8)
    area.blocked |= {(u, r) for u in range(-1, 3) for r in (-1, 1)} | {(-1, 0)}
    win.free[1].add((3, 0))
    rep = game.talk_to(*click((4, 0)))
    assert win.pos == (5, 0) and len(rep.pages) == 1, rep.text


@pytest.mark.parametrize("gone", [True, False])
def test_an_old_obstacle_on_the_straight_way_is_tried_before_giving_up(win, gone):
    """Tiles beside the branch that nobody had tried yet used up all the bumps, and the monkey's tile was left out."""
    win.free[1] = {(u, 0) for u in range(-8, 9)} - {(4, 0)}
    game = Game(win, World())
    area = game.world.area or game.world.new_area(win.capture())
    game.walk_steps("up", 8)
    assert win.pos == (3, 0) and area.blocked == {(4, 0)}
    if gone:
        win.free[1].add((4, 0))
    t = win.t
    rep = game.walk_to(*click((4, 0)))
    if gone:
        assert win.pos == game.world.pos == (7, 0) and (4, 0) not in area.blocked, rep.text
    else:
        assert "处障碍" in rep.text and (4, 0) in area.blocked and win.t - t < 20, rep.text


@pytest.mark.parametrize("n", [1, 2, 5])
def test_no_step_too_far_where_painting_the_map_takes_long(win, monkeypatch, n):
    """Glowing lava: every tile took 0.1 s to paint while the arrow was still held."""
    paint = Area.paint

    def slow(self, *a, **kw):
        win.sleep(0.1)
        paint(self, *a, **kw)

    monkeypatch.setattr(Area, "paint", slow)
    game = Game(win, World())
    rep = game.walk_steps("up", n)
    assert win.pos == game.world.pos == (n, 0) and f"走了 {n} 步" in rep.text, rep.text


@pytest.mark.parametrize("aside", [1, -1, 3, -3])  # 3: the game itself moves the hero over at the end of a bridge
@pytest.mark.parametrize("n", [3, 8])
def test_somebody_pushes_us_aside(win, aside, n):
    """The tiles on the line still fitted by 0.66, and the map was drawn one tile beside itself from there on."""
    bricks(win)
    game = Game(win, World())
    game.walk_steps("up", 8)
    game.walk_steps("down", 8)
    win.pushes[(1, (3, 0))] = (3, aside)
    game.walk_steps("up", n)
    assert game.world.pos == win.pos == (n, aside)
    assert game.world.area.match(win.capture(), win.pos) > 0.95


def test_a_known_way_does_not_lead_over_an_exit(win):
    """The map had slipped by one tile, so the way walked before lay on the doorstep: in and out of the shop, again and again."""
    game = Game(win, World())
    game.walk_steps("right", 9)  # through the door
    game.walk_steps("left", 9)
    w = game.world
    assert win.room == 1 and w.area.id == 1
    (door, exit), = [x for x in w.area.exits.items() if x[0] not in w.area.guesses]
    w.area.visited |= {add(door, (u, 0)) for u in range(-4, 5)}
    a, b = add(door, (-3, 0)), add(door, (3, 0))
    assert w.area.path(a, b, walked_only=True) is None and b not in w.area._reach(a)
    path, at = w.area.path(a, b), a
    for k in path:
        at = add(at, DIRS[k])
        assert at != door
    assert at == b
    assert w.area.path(a, door, walked_only=True) == ["up"] * 3  # to the door itself we still get
    w.area.guesses.add(door)  # where we only arrived one can walk on
    assert w.area.path(a, b, walked_only=True) == ["up"] * 6


def test_a_way_round_is_taken_before_an_old_obstacle_is_tried_again(win):
    win.free[1] -= {(2, r) for r in range(-3, 2)}
    game = Game(win, World())
    game.walk_to(*click((5, 0)))
    old = set(game.world.area.blocked)
    game.walk_to(*click((-5, 0)))
    assert win.pos == (0, 0) and old
    game._begin_walk()
    assert not game.world.area.bumped
    game.walk_path_to((5, 0))
    assert win.pos == (5, 0) and not game.world.area.bumped & old  # they were left alone


@pytest.mark.parametrize("answers", (True, False))
def test_talking_across_a_counter_that_cannot_be_walked_round(win, answers):
    """As recorded twice: right opposite the clerk already, travelled on along the counter, and gave up."""
    win.free[1] -= {(u, 2) for u in range(-8, 9)}  # the counter
    win.pos, tap = (3, 0), win.tap

    def space(k, ms=60):  # the game reaches across it
        tap(k, ms)
        if answers and k == "space" and win.pos == (3, 1) and win.facing == "right" and not win.pages and not said:
            said.append(1)
            win.pages, win.page_t = [1], win.t

    said, win.tap = [], space
    game = Game(win, World())
    rep = game.talk_to(*click((0, 3)))
    assert win.pos == (3, 1) and win.taps.count("space") >= 1, rep.text
    assert len(rep.pages) == answers and ("没能走到" in rep.text) != answers and ("没有反应" in rep.text) != answers, rep.text


def test_no_wandering_off_to_talk_to_something_behind_a_wall(win):
    win.free[1] -= {(u, 2) for u in range(-7, 9)}  # the way round is at the far end
    game = Game(win, World())
    win.pos = (3, 0)
    x, y = on_screen((0, 4))
    rep = game.talk_to(x, y)
    assert "没能走到" in rep.text and abs(win.pos[0] - 3) <= 8, rep.text


def test_travel_uses_stairs_within_one_map(win):
    win.doors = {(1, (0, 5)): (1, (-6, -8)), (1, (-6, -9)): (1, (0, 4))}  # the same picture holds both floors
    win.free[1] -= {(u, r) for u in range(-8, 9) for r in range(-8, 9) if u + r in (-6, -7)}  # a wall between them
    game = Game(win, World())
    game.walk_steps("right", 2)
    game.world.area.marks["below"] = (0, 0)
    game.walk_steps("right", 5)
    assert win.pos == (-6, -8)
    game.walk_steps("down", 2)
    game.world.area.marks["above"] = game.world.pos
    n = len(game.world.areas)
    rep = game.travel("below")
    assert win.pos == (0, 0) and len(game.world.areas) == n, rep.text
    rep = game.travel("above")
    assert win.pos == (-8, -8), rep.text


def test_a_short_passage_within_one_map_leads_back_as_well(win):
    """It ended 5 steps from where it began, and was taken for its own way back."""
    win.doors = {(1, (0, 5)): (1, (-1, 8)), (1, (-1, 7)): (1, (0, 4))}
    win.free[1] -= {(u, r) for u in range(-8, 9) for r in (5, 6, 7)}
    game = Game(win, World())
    game.walk_steps("right", 2)
    game.world.area.marks["below"] = (0, 0)
    game.walk_steps("right", 5)
    w = game.world
    assert win.pos == w.pos == (-1, 8)
    assert w.area.exits[(-1, 8)] == ("left", 1, (0, 4)) and w.area.guesses == {(-1, 8)}
    assert w.route(1, (0, 0)) == [(-1, 8)]
    rep = game.travel("below")
    assert win.pos == (0, 0) and set(w.area.exits) == {(0, 4), (-1, 8)}, rep.text


@pytest.mark.parametrize("end", [(0, 8), (0, 6), (-1, 5)])
def test_a_passage_of_a_few_steps_is_an_exit(win, end):
    """It ended 4 steps on or less, and was taken for the place we had left, as after a fight."""
    win.doors = {(1, (0, 5)): (1, end)}
    win.free[1] -= {(u, 5) for u in range(-8, 9)} - {end}
    game = Game(win, World())
    rep = game.walk_steps("right", 8)
    w = game.world
    assert win.pos == w.pos == end and "走出了" in rep.text, rep.text
    assert w.area.exits == {(0, 4): ("right", 1, end), end: ("left", 1, (0, 4))} and w.area.guesses == {end}


@pytest.mark.parametrize("end", [(0, 1), (2, 4), (0, 4), (0, 5)])
def test_led_back_to_where_we_were_there_is_no_exit(win, end):
    """The picture went dark too, but we came out behind or beside the place, or on it."""
    win.doors = {(1, (0, 5)): (1, end)}
    game = Game(win, World())
    game.walk_steps("right", 5)
    assert win.pos == game.world.pos == end and not game.world.area.exits


def test_found_again_a_few_steps_on_without_a_dark_picture_is_no_exit(win):
    game = Game(win, World())
    game.walk_steps("right", 1)
    noise, end = room(77)[:200, :320], win.t + 2.0  # something covers the whole picture while we walk
    win.colours = lambda f: noise if end - 1.7 < win.t < end else f
    rep = game.walk_steps("right", 6)
    w = game.world
    assert win.pos == w.pos and dist(w.pos, (0, 1)) >= 2 and "走出了" in rep.text, rep.text
    assert not w.area.exits


@pytest.mark.parametrize("carried", [False, True])
def test_the_report_tells_losing_track_from_being_carried_on(win, carried):
    """Lost for a moment beside lava, it said "left #1, came to the known place #1". Stairs the game climbs for us do not get
    dark either, but there we come out further on."""
    game = Game(win, World())
    game.walk_steps("right", 1)
    noise, end = room(77)[:200, :320], win.t + 2.0

    def colours(f):
        if end - 1.7 < win.t < end:
            win.pos = (5, 4) if carried else win.pos
            return noise
        return f

    win.colours = colours
    rep = game.walk_steps("right", 6)
    w = game.world
    assert win.pos == w.pos and len(w.area.exits) == 2 * carried
    if carried:
        assert "走出了#1，来到认识的地方#1" in rep.text and "不是" not in rep.text, rep.text
    else:
        assert f"这不是走出了#1，人还在里面：现在在 {w.pos}，" in rep.text and "来到" not in rep.text, rep.text


@pytest.mark.parametrize("end", [(0, 1), (0, 4), (0, 8)])
def test_the_report_says_when_we_are_back_where_we_left(win, end):
    """The picture went dark: somebody outside pushed us in again through the door. (0, 8) lies further on: a passage."""
    win.doors = {(1, (0, 5)): (1, end)}
    game = Game(win, World())
    rep = game.walk_steps("right", 5)
    assert win.pos == game.world.pos == end
    assert ("走出了#1，又回到了原处：现在在#1" in rep.text) == (end != (0, 8)) == ("来到认识的地方" not in rep.text), rep.text


def test_moved_a_few_steps_in_a_fight_is_no_exit(win):
    game = Game(win, World())
    game.walk_steps("right", 1)
    game._left = (1, (0, 1), "right")
    win.fight = FakeFight()
    game.sync()
    assert game.world.area is None
    win.fight, win.pos = None, (0, 4)
    game.sync()
    assert game.world.pos == (0, 4) and not game._left and not game.world.area.exits


def test_several_stairs_on_the_way_to_one_exit_are_no_circle(win):
    game = Game(win, World())
    game.walk_steps("left", 8)
    game.walk_steps("right", 16)
    game.walk_steps("right", 1)  # through the door
    game.walk_steps("left", 1)  # and back
    game.world.areas[2].name = "cave"
    assert win.room == game.world.area.id == 1
    # Three terraces. Only the last one, with the door, has been walked on.
    game.world.area.visited = {(0, -8)} | {(0, r) for r in range(3, 9)}
    win.free[1] -= {(u, r) for u in range(-8, 9) for r in (-5, -4, 1, 2)}
    win.doors |= {(1, (0, -5)): (1, (0, -3)), (1, (0, 1)): (1, (0, 3))}
    win.pos = (0, -8)
    game.world.lost()
    game.sync()
    assert game.world.pos == (0, -8)
    rep = game.travel("cave")
    assert win.room == 2 and "已经在" in rep.text, rep.text


def test_an_exit_within_one_map_shows_where_it_comes_out(win):
    win.doors[(1, (0, 5))] = (1, (-6, -8))
    game = Game(win, World())
    game.walk_steps("right", 5)
    w = game.world
    assert win.pos == w.pos == (-6, -8) and w.area.exits[(0, 4)] == ("right", 1, (-6, -8))
    w.area.name = "hall"
    w.areas[2] = Area(2, "cave")
    w.connect(1, (8, 0), "up", 2, (0, 0))
    text = w.describe()
    assert "(0, 4) right → 本区域 (-6, -8)" in text and "(8, 0) up → #2「cave」" in text, text

    def blue_on_the_way():
        picture = np.asarray(w.map_picture((960, 720))).astype(int)
        blue = abs(picture - (120, 220, 255)).max(2) < 40
        tiles = np.array([w.map_tile_at(x, y) for y, x in np.argwhere(blue)])
        return (abs(tiles - (-3, -2)).sum(1) <= 1).any()  # halfway between the two ends

    assert blue_on_the_way()
    w.area.exits = {p: (k, 2, (0, 0)) for p, (k, _, _) in w.area.exits.items()}
    assert not blue_on_the_way()  # an exit to another area has no other end on this picture


def test_a_step_too_far_into_a_hole_is_no_second_exit(win):
    """The picture changed only while we were already walking back, and the way back was kept as the way out."""
    win.holes[(1, (0, 5))] = (1, (-6, -8))
    game, run = Game(win, World()), Game._run

    def too_far(key, n):  # the key is held a little too long
        k, event = run(game, key, n + (key == "right"))
        return k, event

    game._run = too_far
    game.walk_to(*click((0, 4)))
    w = game.world
    assert win.pos == w.pos == (-6, -8)
    assert {p: e for p, e in w.area.exits.items() if p not in w.area.guesses} == {(0, 4): ("right", 1, (-6, -8))}


def test_out_of_a_door_we_are_there_before_somebody_pushes_us_in_again(win):
    """We waited for the picture to rest, though the place behind the door was known and in full view."""
    game = Game(win, World())
    game.walk_to(*click((0, 8)))
    game.walk_steps("right", 1)
    game.walk_steps("right", 1)
    game.walk_steps("left", 3)
    assert win.room == game.world.area.id == 1
    win.shoves[(2, (0, -8))] = (0.4, "left")
    rep = game.travel("#2")
    assert win.room == 2 and game.world.area.id == 2, rep.text
    assert "已经在#2" in rep.text, rep.text


@pytest.mark.parametrize("n", [4, 5])
def test_the_place_we_left_is_not_taken_for_the_one_behind_the_exit(win, n):
    """An exit that comes out close by on the same map: only a tile more than 4 steps away shows that we went through."""
    game = Game(win, World())
    game.walk_steps("up", n)
    w = game.world
    w.connect(1, (0, 0), "down", 1, (n, 0))
    f = win.capture()
    w.last = (1, (0, 0))
    assert w.came_through(f) == (n > 4)


@pytest.mark.parametrize("then", ["nothing", "somebody walks by", "speech", "a place we know"])
def test_a_new_place_is_held_against_the_maps_once(win, monkeypatch, then):
    """Recorded: with 232 maps one look at all of them takes 1.1 s, and the same still picture got six. The player waited 9 s."""
    game = Game(win, World())
    looks, recognise, draw = [], World.recognise, win._draw

    def slow(w, frame, near=False):
        if win.room == 2 or looks:
            looks.append(win.t)
            win.sleep(1.1)
        return recognise(w, frame, near)

    def later():
        if looks and win.t >= looks[0] + 1.1 + 0.7:  # as late as it ever came after the picture was still
            if then == "speech" and not win.taps and not win.pages:
                win.pages, win.page_t = [1], win.t
            elif then == "a place we know":
                win.room, win.pos = 1, (0, 0)
        f = draw()
        if then == "somebody walks by":  # 0.02 of the picture
            x = 10 + int(win.t * 20) % 80
            f[150:182, x : x + 20] = 250
        return f

    monkeypatch.setattr(World, "recognise", slow)
    monkeypatch.setattr(win, "_draw", later)
    rep = game.walk_steps("right", 12)
    if then == "speech":
        assert len(rep.pages) == 1 and "出现了文字" in rep.text, rep.text
    elif then == "a place we know":
        assert "来到认识的地方#1" in rep.text and game.world.pos == (0, 0) and len(looks) == 2, rep.text
    else:
        assert "到了新地方" in rep.text and len(looks) == 1 and win.t < looks[0] + 3.5, (rep.text, looks, win.t)


def bricks(win):
    """Much of the picture looks the same wherever we stand: it fits a wrong tile by 0.6 to 0.7."""
    wall = room(5)[..., 0] < 126
    win.rooms[1][wall] = (90, 70, 50)


@pytest.mark.parametrize("goal", [4, 5, 6])
def test_stairs_the_game_climbs_by_itself_are_left_the_way_we_entered_them(win, goal):
    """Tiles that only looked alike were found on the way up, and the steps to correct them were kept as the way out."""
    bricks(win)
    win.stairs[(1, (3, 0))] = (2, (0, -6))
    game = Game(win, World())
    rep = game.walk_to(*click((goal, 0)))
    assert "向右上走时整个画面变了" in rep.text, rep.text
    game.walk_steps("up", 2)
    w = game.world
    assert win.room == 2 and w.area.id == 2
    # Where the climb begins, or one tile on: that is what its first moment looks like.
    assert w.areas[1].exits in ({(3, 0): ("up", 2, (0, 0))}, {(4, 0): ("up", 2, (0, 0))})


def pond(win):
    """Two shores in one room, far apart. A leaf at (0, 3) drifts right and then up to the other one, one at (15, 17) back."""
    win.free[1] = {(u, r) for u in range(-3, 4) for r in range(-3, 3)} | {(0, 3)}
    win.free[1] |= {(u, r) for u in range(16, 20) for r in range(16, 20)} | {(15, 17)}
    win.leaves = {(1, (0, 3)): "r" * 14 + "u" * 16, (1, (15, 17)): "d" * 15 + "l" * 15}


@pytest.mark.parametrize("steps", [3, 6])
def test_a_leaf_that_carries_us_is_an_exit_where_we_stepped_on_it(win, steps):
    """The tiles passed on the way were taken for the way out, the direction back was the opposite of the first step, and the
    report came while we were still on the water."""
    pond(win)
    game = Game(win, World())
    rep = game.walk_steps("right", steps)
    w = game.world
    assert win.ride is None and win.pos == (16, 17) and "被游戏带着移动了约 6 秒：到了新地方" in rep.text, rep.text
    assert w.areas[1].visited == {(0, r) for r in range(4)}
    game.walk_steps("up", 2)
    assert w.area.id == 2 and w.areas[1].exits == {(0, 3): ("right", 2, (0, 0))}
    assert w.area.exits == {(0, 0): ("down", 1, (0, 3))} and w.area.guesses == {(0, 0)}
    rep = game.travel("#1")
    assert win.pos == (0, 2) and w.area.id == 1 and w.pos == (0, 2) and "已经在#1" in rep.text, rep.text
    assert w.areas[2].exits == {(-1, 0): ("down", 1, (0, 2))}  # where the leaf lies, instead of the guess
    rep = game.travel("#2")
    assert win.pos == (16, 17) and w.area.id == 2 and w.pos == (0, 0) and "已经在#2" in rep.text, rep.text


def test_there_is_no_way_back_from_where_a_bird_has_set_us_down(win):
    """As recorded: it flew off at once, and the exit assumed there ended at a tree trunk after 3 steps."""
    pond(win)
    win.birds = {(1, (0, 3))}
    game = Game(win, World())
    rep = game.walk_steps("right", 3)
    w = game.world
    assert win.ride is None and win.pos == (16, 17) and "被游戏带着移动了约 6 秒：到了新地方" in rep.text, rep.text
    game.walk_steps("up", 2)
    assert w.area.id == 2 and w.areas[1].exits == {(0, 3): ("right", 2, (0, 0))}
    assert not w.area.exits and not w.area.guesses
    before = win.pos
    assert "还不知道怎么" in game.travel("#1").text and win.pos == before


def test_a_bird_in_flight_is_told_from_other_rides(sample):
    """Recorded: two flights, a bird sitting on a branch as the game walks the hero out of a tree, leaves, and a hollow tree."""
    for name, flies in {"fly_up": True, "fly_on": True, "fly_perched": False, "slide_leaf_open": False, "slide_leaf_pillars": False, "slide_tree": False}.items():
        a, b = sample(f"{name}_a"), sample(f"{name}_b")
        assert any(moved := vision.slide(a, b)), name
        assert (vision.wings(a, b, moved) > FLOWN) == flies, name


def test_a_known_leaf_is_left_alone_on_the_way_past_it(win):
    pond(win)
    win.free[1] |= {(u, r) for u in range(-3, 4) for r in range(3, 6)}  # ground all around it
    game = Game(win, World())
    game.walk_steps("right", 3)
    game.walk_steps("up", 1)
    game.travel("#1")
    assert win.pos == (0, 2) and game.world.pos == (0, 2)
    rep = game.walk_to(*click((0, 3)))
    assert win.pos == (0, 5) and game.world.area.id == 1, rep.text


def test_a_step_too_far_onto_a_leaf(win):
    """It sets off while we look whether the last step is finished."""
    pond(win)
    game = Game(win, World())

    def key_up(k):  # let go too late: one step more
        win.sleep(0.1)
        win.key = None

    win.key_up = key_up
    rep = game.walk_to(*click((0, 2)))
    assert win.pos == (16, 17) and "移动了约" in rep.text, rep.text
    game.walk_steps("up", 1)
    assert game.world.areas[1].exits == {(0, 3): ("right", 2, (0, 0))}


def test_half_steps_are_told_from_whole_ones(sample):
    """Recorded: a leaf on open water and beside pillars, its rest at the shore, a walk along a bridge, and a hollow tree."""
    for name, moved in {"leaf_open": (1, 0), "leaf_pillars": (0, 1), "leaf_rest": (0, 0), "bridge": (0, -2), "tree": (0, -1)}.items():
        a, b = sample(f"slide_{name}_a"), sample(f"slide_{name}_b")
        assert vision.slide(a, b) == moved, name


def test_a_place_that_has_changed_is_no_staircase(win):
    """It fits the map as badly as the stairs do, but it stands still."""
    game = Game(win, World())
    game.walk_steps("up", 5)
    game.walk_steps("down", 5)
    bricks(win)
    win.rooms[1][room(5)[..., 0] < 100] = room(1)[room(5)[..., 0] < 100]
    f = win.capture()
    assert 0.55 < game.world.area.match(f, (0, 0)) < 0.8
    rep = game.walk_to(*click((4, 0)))
    assert win.pos == game.world.pos == (4, 0), rep.text


def test_a_door_kept_twice_is_put_right_when_the_map_is_loaded(tmp_path):
    a = Area(1, "", {(0, r) for r in range(6)} | {(4, r) for r in range(4)} | {(6, 0), (6, 1), (6, 2)})
    real = {(0, 4): ("right", 1, (-6, -8)), (3, 0): ("up", 2, (0, 0)), (3, 1): ("up", 2, (0, 0))}
    real |= {(4, 1): ("right", 2, (0, 0)), (4, 2): ("left", 2, (0, 0))}  # walked on both sides: no telling
    real |= {(6, 1): ("right", 2, (0, 0)), (6, 2): ("left", 3, (0, 0))}  # two different places
    a.exits = {(0, 5): ("left", 1, (-6, -8)), **real}  # whichever was found first
    a.seen[500:700, 700:1000] = True
    a.save(tmp_path)
    assert Area.load(tmp_path / "001.json").exits == real


def test_labels_on_the_maps_keep_apart_and_inside(win, monkeypatch):
    from PIL import ImageDraw

    from games.xianjian.vision import enlarge

    game = Game(win, World())
    game.walk_steps("right", 3)
    w = game.world
    w.areas[2] = Area(2, "a cave with quite a long name")
    for p in ((0, 3), (1, 3), (0, 4), (4, 5), (5, 5), (4, 6)):  # some in a heap, some at the right edge
        w.connect(1, p, "right", 2, (0, 0))
    w.area.marks["the mouth of the cave"] = (0, 3)
    drawn, write = [], ImageDraw.ImageDraw.text

    def text(self, xy, text, **kw):
        if "cave" in text:
            drawn.append(self.textbbox(xy, text, font=kw["font"], stroke_width=kw["stroke_width"]) + self.im.size)
        write(self, xy, text, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    for draw in (lambda: w.map_picture((960, 720)), lambda: w.overlay(enlarge(win.capture()))):
        drawn.clear()
        draw()
        assert len(drawn) == 7
        for i, (l, t, r, b, width, height) in enumerate(drawn):
            assert l >= 0 and t >= 0 and r <= width and b <= height
            assert not any(l < o[2] - 1 and o[0] < r - 1 and t < o[3] - 1 and o[1] < b - 1 for o in drawn[:i])


def test_the_big_map_shows_where_ground_was_never_tried():
    """A strip walked along, with a branch of the same floor to either side that runs off what was seen. The lower one
    begins with a kind of floor walked on so rarely that it proves little."""
    from games.xianjian.vision import FEET
    from games.xianjian.world import ENDS, UNSURE, UNTRIED

    a = Area(1, "", {(u, r) for u in (0, 1) for r in range(40)}, {(12, 6)})
    y, x = np.mgrid[: a.seen.shape[0], : a.seen.shape[1]]
    v, w = (x - a.origin[0] - FEET[0]) / 16, (y - a.origin[1] - FEET[1]) / 8
    u, r = np.round((v - w) / 2), np.round((v + w) / 2)
    floor = (u >= 0) & (u <= 1) & (r >= 0) & (r < 40) | (u > 1) & (abs(r - 6) <= 1) | (u < 0) & (abs(r - 21) <= 1)
    a.canvas[:] = (120, 90, 60)  # rock
    a.canvas[floor] = (50, 80, 40)
    a.canvas[(abs(r - 21) <= 1) & ((u == 0) | (u == -1))] = (90, 90, 100)
    a.seen[400:1000, 500:1500] = True
    world = World()
    world.areas[1], world.area, world.pos = a, a, (0, 30)
    picture = np.asarray(world.map_picture((960, 720))).astype(int)

    def tiles(colour):
        found = np.argwhere(abs(picture - colour).max(2) < 20)
        return {world.map_tile_at(x, y) for y, x in found}

    sure, unsure = tiles(ENDS), tiles(UNSURE)
    assert sure and all(u > 25 and abs(r - 6) <= 2 for u, r in sure), sure
    assert unsure and all(u < -25 and abs(r - 21) <= 2 for u, r in unsure), unsure

    ground, ends = a.untried()
    assert {p for p in ground if p[0] > 0} >= {(u, r) for u in range(5, 25) for r in (5, 6, 7)} - {(12, 6)}
    assert {p for p in ground if p[0] < 0} >= {(u, r) for u in range(-25, -3) for r in (20, 21, 22)}
    assert all(sure == (u > 0) and (u > 4 or u < -3) and abs(r - (6 if u > 0 else 21)) <= 1 for (u, r), sure in ground.items())
    x, y = next((x, y) for y in range(720) for x in range(960) if world.map_tile_at(x, y) == (15, 6))
    assert picture[y + 3, x][2] > picture[y + 3, x][1] > picture[y + 3, x][0]  # tinted UNTRIED
    assert UNTRIED[2] > UNTRIED[1] > UNTRIED[0]
    small = np.asarray(world.map_picture((236, 716), labels=False)).astype(int)
    assert not (abs(small - ENDS).max(2) < 20).any()  # the small one beside every game picture stays as it was


def test_travel_finds_another_way_when_an_exit_is_closed(win):
    win.doors[(1, (9, 0))], win.doors[(2, (-9, 0))] = (2, (-8, 0)), (1, (8, 0))
    game = Game(win, World())
    game.walk_steps("right", 9)  # through the first door
    game.walk_steps("right", 8)
    assert win.room == 2
    game.world.area.name = "cave"
    game.walk_steps("down", 9)  # back through the second
    game.walk_steps("down", 1)
    assert (win.room, win.pos) == (1, (7, 0))
    for key, n in (("down", 7), ("right", 5)):
        game.walk_steps(key, n)
    del win.doors[(1, (0, 9))]
    rep = game.travel("cave")
    assert (win.room, win.pos) == (2, (-8, 0)), rep.text


@pytest.mark.parametrize("other_way", (True, False))
def test_a_door_that_leads_elsewhere_now_is_not_taken_again_and_again(win, other_way):
    game = Game(win, World())
    game.walk_steps("right", 9)  # through the door
    game.walk_steps("left", 1)  # and back
    home = game.world.areas[1]
    game.world.areas[2].name = "cave"
    home.exits = {(0, 7): home.exits[(0, 8)]}  # sometimes a door is noted one step before the last tile
    if other_way:
        win.doors[(1, (-9, 0))] = (2, (3, -8))
        home.visited |= {(-u, 0) for u in range(9)}
        home.exits[(-8, 0)] = ("down", 2, (3, 0))
    win.rooms[3], win.free[3] = room(3), win.free[2]  # the same house ten years ago
    win.doors[(1, (0, 9))], win.doors[(3, (0, -9))] = (3, (0, -8)), (1, (0, 8))
    game.walk_steps("left", 5)
    game.walk_steps("right", 6)
    assert (win.room, win.pos) == (3, (0, -8))
    game.walk_steps("left", 1)  # a new place, and out again
    assert win.room == 1 and set(game.world.areas) == {1, 2, 3} and game.world.astray == {(1, (0, 7))}
    for known in (True, False):  # travel finds out by itself as well
        if not known:
            game.world.astray.clear()
            win.room, win.pos = 1, (0, 0)
            game.world.lost()
            game.sync()
        rep = game.travel("cave")
        assert win.room == 2 if other_way else "通到别处" in rep.text and win.room == 1, rep.text
        assert (0, 7) in home.exits and "来回" not in rep.text
    win.doors[(1, (0, 9))] = (2, (0, -8))  # it is as it was
    win.room, win.pos = 1, (0, 0)
    game.world.lost()
    game.sync()
    game.walk_steps("right", 8)
    game.walk_steps("right", 1)
    assert game.world.area.name == "cave" and not game.world.astray


def test_a_guessed_way_back_does_not_prove_a_known_exit_wrong(win):
    game = Game(win, World())
    game.walk_steps("right", 9)
    game.walk_steps("left", 1)
    w = game.world
    w.areas[2].exits = {(0, 1): ("left", 1, (5, 5))}
    game.walk_steps("right", 1)
    assert w.area.id == 2 and not w.astray


def toolbox(g, tmp_path):
    from pal_llm.journal import Journal
    from pal_llm.recorder import RunLog
    from pal_llm.tools import Toolbox

    return Toolbox(Kit(g.win, game=g), Journal(tmp_path / "journal.json"), RunLog(tmp_path / "runs"), 100)


def test_after_a_defeat_the_player_looks_back_first(win, tmp_path):
    import anyio

    g, f = fight(win, blow=100)
    box = toolbox(g, tmp_path)
    orders = [{"act": "attack"}, {"act": "attack"}]
    anyio.run(box._act, "battle_orders", {"why": "", "orders": orders}, lambda: g.battle_orders(orders))
    assert "第1回合" in box.think_first and "我方掉血：100(" in box.think_first
    box.think_first = ""
    anyio.run(box._act, "wait", {"why": "", "seconds": 1}, lambda: g.wait(1))  # the red screen is still there
    assert not box.think_first


def test_no_progress_for_long_asks_to_think(win, tmp_path):
    import anyio

    g = Game(win, World())
    box = toolbox(g, tmp_path)
    for _ in range(51):
        assert not box.think_first
        anyio.run(box._act, "look", {"why": ""}, lambda: "")
        if box.think_first:
            break
    assert "50 个动作" in box.think_first and box.actions - box._news == 50


def test_a_conversation_does_not_end_in_the_middle_of_a_fight(win, tmp_path):
    g, _ = fight(win, blow=5)
    box = toolbox(g, tmp_path)
    g.sync()
    box.close()
    assert not box.full
    g.battle("a")
    assert g.world.area and box.full


def test_the_equipment_page_is_a_menu_and_not_speech():
    """Taken for speech, it had "confirm" pressed on it 60 times, changing clothes to and fro."""
    grain = [(128, 92, 60), (140, 112, 72), (112, 92, 64), (156, 116, 12), (136, 120, 88)]
    page = np.array(grain, np.uint8)[np.random.default_rng(1).integers(0, len(grain), (200, 320))]
    page[41:61, 131:171] = 0
    page[40:60:2, 130:170] = BODY
    assert read_text_state(page).kind == "menu"
    assert read_text_state(tint(page).astype(np.uint8)).kind == "menu"
    page[:, 300:] = 60  # the same letters without the page around them
    assert read_text_state(page).kind == "talk"


def test_a_known_way_may_be_much_longer_than_the_straight_line():
    # Two rows only two tiles apart, joined 150 tiles away.
    a = Area(1, "", {(x, y) for x in range(151) for y in (0, 2)} | {(150, 1)})
    assert len(a.path((0, 0), (0, 2), walked_only=True)) == 302
    assert len(a.path((0, 0), (0, 2))) == 2  # otherwise the short cut is tried


@pytest.mark.parametrize("row,col", [(1, 3), (3, 1), (4, 2), (6, 1), (7, 2)])
def test_rows_of_a_list_that_scrolls_count_from_its_first_entry(win, row, col):
    spells = [(f"s{r}{c}", 1) for r in range(1, 8) for c in range(1, 4)][:20]  # seven rows, five show
    g, f = fight(win, spells=spells)
    r = g.battle_orders([{"act": "magic", "row": row, "col": col}])
    assert [a for a, _ in f.log] == [f"s{row}{col}"], r.text


def test_a_list_left_open_further_down_and_a_row_that_does_not_exist(win):
    g, f = fight(win, spells=[(f"s{i}", 1) for i in range(20)])
    g.battle_orders([{"act": "magic"}])
    g.press(["down"] * 5)
    assert f.cell == 15
    r = g.battle_orders([{"act": "magic", "row": 8, "col": 1}])
    assert not f.log and "移不到第 8 行" in r.text, r.text
    r = g.battle_orders([{"act": "magic", "row": 2, "col": 1}])
    assert [a for a, _ in f.log] == ["s3"], r.text


def test_an_obstacle_of_long_ago_on_another_map_does_not_block_the_way(win):
    win.doors[(1, (9, 0))] = (2, (-8, 0))
    game = Game(win, World())
    game.walk_steps("right", 9)
    game.walk_steps("right", 5)
    game.world.area.name = "cave"
    game.world.area.marks["end"] = game.world.pos
    end, cave = game.world.pos, game.world.area
    game.walk_steps("left", 5)
    game.walk_steps("left", 1)
    if game.world.area is cave:  # no door back: start again on the first map
        win.room, win.pos = 1, (0, 0)
        game.world.lost()
        game.sync()
    cave.busy.add((end[0] - 2, end[1]))
    game.travel("end")
    assert game.world.area is cave and game.world.pos == end and not cave.blocked


def test_a_known_way_beats_a_guess_even_if_its_exit_failed_once():
    w = World()
    here, there = Area(1, "", {(x, 0) for x in range(6)}), Area(2, "", {(x, 0) for x in range(6)} | {(50, 0)})
    here.exits, there.exits = {(5, 0): ("right", 2, (0, 0)), (40, 0): ("up", 2, (50, 0))}, {}
    w.areas, w.area, w.pos = {1: here, 2: there}, here, (0, 0)
    assert w.route(2, (5, 0)) == [(5, 0)]
    w.shut.add((1, (5, 0)))
    assert w.route(2, (5, 0)) == [(5, 0)]


def test_old_maps_are_compared_while_the_game_is_held(win, tmp_path, monkeypatch):
    import anyio

    game = Game(win, World())
    game.walk_steps("right", 3)
    box = toolbox(game, tmp_path)
    seen = []
    monkeypatch.setattr(game.world, "rejoin", lambda f: seen.append(("compare", win.held)))
    write = box.log.write
    monkeypatch.setattr(box.log, "write", lambda kind, **kw: (seen.append((kind, win.held)) if kind in ("act", "freeze") else None, write(kind, **kw)))
    seen.clear()
    game.pause()
    for _ in range(2):  # the comparison goes on while the model thinks, and the next action waits for it
        anyio.run(box._act, "walk_steps", {"why": ""}, lambda: (seen.append(("walk", win.held)), game.world._compared.clear(), "")[2])
    box.settle()
    assert seen == 2 * [("act", True), ("walk", False), ("freeze", True), ("compare", True)]


def test_only_maps_made_of_the_same_pieces_are_looked_at_closely(monkeypatch):
    rng = np.random.default_rng(4)
    places = [rng.integers(40, 250, (12, 16, 3), np.uint8).repeat(20, 0).repeat(24, 1) for _ in range(60)]
    w = World()
    for i, big in enumerate(places, 1):  # each place with pieces of its own, all in the same range of colours
        w.areas[i] = a = Area(i, "", {(0, 0)})
        a.paint(big[:200, :320], (0, 0))
    looked = []
    locate = Area.locate
    monkeypatch.setattr(Area, "locate", lambda a, f, c: (looked.append(a.id), locate(a, f, c))[1])
    off = places[41][8:208, 16:336]  # one step to the right of where map 42 was begun
    assert w.recognise(off) and (w.area.id, w.pos) == (42, (0, 1)) and len(looked) == LIKELY
    noisy = np.clip(places[6][:200, :320].astype(int) + rng.integers(-5, 6, (200, 320, 3)), 0, 255).astype(np.uint8)
    assert [a.id for a in w._likely(noisy, list(w.areas.values()))][0] == 7  # colours at night come back within 5
    w.areas[1].paint(places[41][:200, :320], (30, 30))  # a map that grows is looked at afresh
    assert {a.id for a in w._likely(off, list(w.areas.values()))[:2]} == {1, 42}


def test_orders_after_the_fight_do_not_wait_for_a_turn(win):
    g, f = fight(win, enemies=[(60, 60, 10)])
    assert "已回到地图" in g.battle("a").text
    t = win.t
    assert "不在战斗中" in g.battle("a").text and "不在战斗中" in g.battle_orders([{"act": "attack"}]).text
    assert win.t - t < 2


def test_rooms_that_look_the_same_are_no_short_cut(tmp_path):
    street, tower, wall = Area(1, "", {(x, 0) for x in range(101)}), Area(2, "", {(0, y) for y in range(6)}), Area(3, "", {(0, 0)})
    w = World(tmp_path)
    w.areas, w.area, w.pos = {1: street, 2: tower, 3: wall}, street, (40, 0)
    w.connect(1, (100, 0), "right", 3, (0, 0))
    w.connect(1, (5, 0), "up", 2, (0, 0))  # the first tower: up to the wall
    w.connect(2, (0, 0), "down", 1, (5, 0))
    w.connect(2, (0, 5), "up", 3, (0, 0))
    w.connect(1, (39, 0), "up", 2, (0, 0))
    assert not tower.several and w.route(3) == [(39, 0), (0, 5)]
    w.connect(2, (0, 0), "down", 1, (39, 0))  # out of the same door, but somewhere else: a second tower
    assert tower.several and not street.several and w.route(3) == [(100, 0)]
    w.save(tower)
    assert World(tmp_path).areas[2].several
    del street.exits[(100, 0)]
    assert w.route(3)  # still better than nothing


def test_a_small_gap_is_crossed_before_going_round_through_rooms_that_look_the_same():
    """A story had walked the hero from a wall onto a roof. Travel went down to the street and under the wall instead."""
    wall, tower = Area(1, "", {(u, 0) for u in (*range(11), *range(14, 25))}), Area(2, "", {(0, 0)}, several=True)
    wall.exits, tower.exits = {(0, 0): ("down", 2, (0, 0))}, {(0, 0): ("up", 1, (24, 0))}
    w = World()
    w.areas, w.area, w.pos = {1: wall, 2: tower}, wall, (5, 0)
    assert w.route(1, (20, 0)) == []
    wall.blocked = {(12, 0)}  # it cannot be crossed there
    assert w.route(1, (20, 0)) == [(0, 0), (0, 0)]
    wall.blocked, tower.several = set(), False  # a way we can be sure of
    assert w.route(1, (20, 0)) == [(0, 0), (0, 0)]


@pytest.mark.parametrize("gap", (True, False))
def test_travel_goes_round_after_all_when_the_gap_cannot_be_crossed(win, gap):
    win.pos, win.doors = (-4, 0), {(1, (-9, 0)): (2, (0, 0)), (2, (9, 0)): (1, (8, 0))}
    game = Game(win, World())
    game.walk_steps("up", 12)
    game.walk_steps("down", 12)
    game.walk_steps("down", 5)
    game.walk_steps("up", 9)
    w = game.world
    assert win.room == 1 and win.pos == (8, 0) and w.area.id == 1 and w.pos == (12, 0)
    w.area.visited -= {(u, 0) for u in (3, 4, 5)}  # that part the story had walked
    w.areas[2].several, w.area.marks["roof"] = True, (6, 0)
    w.areas[2].exits = {p: e for p, e in w.areas[2].exits.items() if e[0] == "up"}
    if not gap:
        win.free[1] -= {(u, r) for u in (-1, 0, 1) for r in range(-8, 9)}
    win.pos, w.pos, w.last = (-4, 0), (0, 0), (1, (0, 0))
    rooms, stand = [], w.stand
    w.stand = lambda a, *b, **kw: (rooms.append(a.id), stand(a, *b, **kw))
    rep = game.travel("roof")
    assert win.pos == (2, 0) and win.room == 1 and (2 in rooms) != gap, rep.text


def test_a_point_on_the_big_map_on_another_floor_is_reached_by_the_stairs(win):
    win.free[1] = {(u, r) for u in range(-8, 9) for r in range(-8, 9) if abs(u) > 1}  # a wall between the floors
    win.pos, win.doors = (-4, 0), {(1, (-4, 9)): (1, (4, -8)), (1, (4, -9)): (1, (-4, 8))}
    game = Game(win, World())
    game.walk_steps("right", 9)
    game.walk_steps("right", 8)
    above = game.world.pos
    game.walk_steps("left", 9)
    game.walk_steps("left", 8)
    assert win.pos == (-4, 0) and game.world.pos == (0, 0)
    game.world.map_tile_at = lambda x, y: above
    rep = Kit(win, game=game)._walk_on_map({"x": 1, "y": 1})
    assert win.pos == (4, 0) and game.world.pos == above and not game.world.area.blocked, rep.text


def test_a_point_never_walked_beside_ground_on_another_floor_is_reached_by_the_stairs(win):
    """It was one step from walked ground outside a gate, and we ran along the inside of the wall instead."""
    win.free[1] = {(u, r) for u in range(-8, 9) for r in range(-8, 9) if abs(u) > 1}  # a wall between the floors
    win.pos, win.doors = (-4, 0), {(1, (-4, 9)): (1, (4, -8)), (1, (4, -9)): (1, (-4, 8))}
    game = Game(win, World())
    game.walk_steps("right", 9)
    game.walk_steps("right", 8)
    above = game.world.pos
    game.walk_steps("left", 9)
    game.walk_steps("left", 8)
    assert win.pos == (-4, 0)
    rep = game.walk_on_map(add(above, (1, 0)))
    assert win.pos == (5, 0) and not game.world.area.blocked, rep.text


class Bridge(FakeWindow):
    """Two scenes that show the same place overlap by two steps: the picture goes dark on (0, 2) on the way right, on (0, -1) back."""

    def __init__(self):
        super().__init__()
        self.free[1] = {(u, r) for u, r in self.free[1] if u == 0 or not -2 < r < 3}  # water on both sides
        self.doors = {(1, (0, 2)): (1, (0, 3))}

    def _step(self):
        before = self.pos
        super()._step()
        if dist(before, self.pos) > 1:
            self.doors = {(1, (0, -1)): (1, (0, -2))} if before[1] < self.pos[1] else {(1, (0, 2)): (1, (0, 3))}


def test_a_bridge_where_the_picture_goes_dark_is_a_known_way():
    """As recorded 8 times: the exits kept on the bridge shut it, and travel ran about in front of it."""
    win = Bridge()
    win.pos = (0, -6)
    game = Game(win, World())
    w = game.world
    game.walk_steps("right", 1)
    w.area.marks["left"] = w.pos
    game.walk_steps("right", 12)
    game.walk_steps("right", 3)
    w.area.marks["right"] = w.pos
    game.walk_steps("left", 12)
    game.walk_steps("left", 4)
    left, right = w.area.marks["left"], w.area.marks["right"]
    assert win.pos[1] <= -5 and len(w.area.exits) == 4 and len(w.area.guesses) == 2
    assert w.area._blinks() == set(w.area.exits)
    assert w.area.path(left, right, walked_only=True) == ["right"] * dist(left, right)
    for name in ("right", "left", "right"):
        rep = game.travel(name)
        assert w.pos == w.area.marks[name] and w.area.id == 1 and not w.area.blocked, rep.text


@pytest.mark.parametrize("walked, end, blink", [(range(4), (0, 3), True), ((0, 1, 3), (0, 3), False), (range(-3, 1), (0, -3), False)])
def test_only_an_exit_with_walked_ground_straight_ahead_is_none(walked, end, blink):
    a = Area(1, visited={(0, r) for r in walked}, exits={(0, 0): ("right", 1, end)})
    assert (a._blinks() == {(0, 0)}) == blink == (a._ways_out() == set())
    a.exits[(0, 0)] = ("right", 2, end)  # another map
    assert a._ways_out() == {(0, 0)}


def test_travel_takes_the_stairs_when_a_railing_parts_two_floors(win, tmp_path):
    win.rails = {(1, (0, r), (1, r)) for r in range(-8, 9)}  # two floors side by side in one picture
    win.doors = {(1, (-4, 9)): (1, (4, -8)), (1, (4, -9)): (1, (-4, 8))}
    game = Game(win, World(tmp_path))
    game.walk_steps("down", 4)
    game.world.area.marks["below"] = (0, 0)
    game.walk_steps("right", 9)
    assert win.pos == (4, -8)
    game.walk_steps("right", 8)
    game.walk_steps("down", 3)
    assert win.pos == (1, 0)
    rep = game.travel("below")
    assert win.pos == (0, 0) and len(game.world.areas) == 1, rep.text
    railing = {((0, 0), (1, 0)), ((1, 0), (0, 0))}
    assert railing <= game.world.area.walls and not game.world.area.blocked
    assert railing <= World(tmp_path).areas[1].walls
    win.rails = set()  # it was only somebody in the way
    game.walk_steps("up", 1)
    assert win.pos == (1, 0) and not railing & game.world.area.walls


@pytest.mark.parametrize("for_good", (True, False))
def test_travel_takes_the_long_way_round_when_a_known_step_is_refused_twice(win, monkeypatch, for_good):
    """A stone path crosses above another one. From above we had walked over the step that is refused below."""
    monkeypatch.setattr("games.xianjian.world.WALL", 5.0)  # the rooms here are small: any way round has to be longer than this
    win.free[1] = {(0, r) for r in range(-8, 9)} | {(u, 0) for u in range(9)}
    win.doors |= {(2, (9, -8)): (1, (8, 0)), (1, (9, 0)): (2, (8, -8))}
    game = Game(win, World())
    game.walk_steps("right", 9)
    game.walk_steps("up", 9)
    assert win.room == 1 and win.pos == game.world.pos == (8, 0) and game.world.area.id == 1
    game.walk_steps("down", 4)
    area = game.world.area
    area.marks["above"] = (4, 0)
    game.walk_steps("down", 4)
    assert win.pos == (0, 0) and not area.walls
    win.rails = {(1, (0, 0), (1, 0))}
    refused, rooms = area.refused, []
    monkeypatch.setattr(area, "refused", lambda p, d: (refused(p, d), for_good or win.rails.clear()))
    stand = game.world.stand
    monkeypatch.setattr(game.world, "stand", lambda a, *b, **kw: (rooms.append(a.id), stand(a, *b, **kw)))
    rep = game.travel("above")
    assert win.room == 1 and win.pos == game.world.pos == (4, 0), rep.text
    assert (2 in rooms) == for_good  # somebody who is gone in a moment is no reason to go round
    win.rails = set()
    game.walk_steps("down", 4)  # above it goes, and that is remembered
    assert win.pos == (0, 0) and not area.walls


def wall_above_a_street(win, monkeypatch):
    """One picture, two floors: a street passes twice under a city wall, and only the stairs, far off, lead from one to the other. Every
    part has been walked. Returns the game, the hero on the far end of the wall, and the steps refused from then on."""
    win.rooms[2] = win.rooms[1]
    win.free = {1: {(u, r) for u in range(-8, 9) for r in (-4, 0)} | {(-8, r) for r in range(-4, 1)}, 2: {(0, r) for r in range(-8, 9)}}
    win.doors = {(1, (9, 0)): (2, (0, 8)), (2, (0, 9)): (1, (8, 0))}
    win.pos = (8, -4)
    game = Game(win, World())
    for key, n in (("down", 16), ("right", 4), ("up", 17), ("left", 16), ("right", 17), ("up", 1), ("left", 16)):
        game.walk_steps(key, n)
    area = game.world.area
    assert win.room == 2 and win.pos == (0, -8) and len(game.world.areas) == 1 and not area.blocked and not area.walls
    area.several = True  # the way to the stairs led through towers that look the same inside
    area.marks = {"shop": (-16, 4), "tower": game.world.pos}
    steps, refused = [], area.refused
    monkeypatch.setattr(area, "refused", lambda p, d: (steps.append((p, d)), refused(p, d)))
    return game, steps


def test_travel_leaves_a_wall_by_the_stairs_and_not_into_the_street_below(win, monkeypatch):
    """Recorded three times: it bumped 10 times into the edge of the wall where the streets pass below, and gave up there."""
    game, steps = wall_above_a_street(win, monkeypatch)
    rep = game.travel("shop")
    assert win.room == 1 and win.pos == (-8, 0) and len(steps) == 2, (rep.text, steps)
    assert not game.world.area.walls  # in the street below that step goes
    for place, room, pos in (("tower", 2, (0, -8)), ("shop", 1, (-8, 0))):
        rep = game.travel(place)
        assert win.room == room and win.pos == pos and len(steps) == 2, (rep.text, steps)  # now we know


def test_travel_climbs_a_wall_by_the_stairs_and_not_from_the_street_below(win, monkeypatch):
    game, steps = wall_above_a_street(win, monkeypatch)
    game.walk_steps("right", 17)
    game.walk_steps("down", 16)
    assert win.room == 1 and win.pos == (-8, 0)
    game.world.area.floors.clear()
    rep = game.travel("tower")
    assert win.room == 2 and win.pos == (0, -8) and len(steps) == 2, (rep.text, steps)


def house_with_a_gallery(win, monkeypatch, tmp_path):
    """One picture, two floors: a gallery lies right on top of the passage below, tile on tile, and goes on where that turns aside.
    Every part has been walked. Returns the game, the hero below, and the steps refused from then on."""
    win.rooms[2] = win.rooms[1]
    both = {(u, 0) for u in range(-2, 9)}
    below = both | {(-2, r) for r in range(-8, 1)} | {(4, r) for r in range(4)}
    above = both | {(8, r) for r in range(-8, 1)} | {(-3, 0), (-3, -3)} | {(-4, r) for r in range(-8, 1)}
    win.free = {1: below, 2: above}
    win.doors = {(1, (-2, -9)): (2, (8, -8)), (2, (8, -9)): (1, (-2, -7))}
    win.pos = (4, 3)
    game = Game(win, World(tmp_path))
    for key, n in (("left", 3), ("up", 4), ("down", 10), ("left", 9), ("right", 8), ("down", 12), ("left", 3), ("up", 1), ("down", 1), ("left", 5)):
        game.walk_steps(key, n)
    area = game.world.area
    assert win.room == 2 and win.pos == (-4, -8) and len(game.world.areas) == 1 and not area.blocked and not area.walls
    area.marks = {"bedroom": game.world.pos, "kitchen": (0, 0)}
    for key, n in (("right", 8), ("up", 12), ("left", 9), ("right", 7), ("up", 6), ("right", 3)):
        game.walk_steps(key, n)
    assert win.room == 1 and win.pos == (4, 3) and game.world.pos == (0, 0) and not area.blocked and not area.walls
    steps, refused = [], area.refused
    monkeypatch.setattr(area, "refused", lambda p, d: (steps.append((p, d)), refused(p, d)))
    return game, steps


def test_travel_takes_the_stairs_to_a_gallery_right_above_the_passage(win, monkeypatch, tmp_path):
    """As recorded twice: below it bumped into the wall where only the gallery goes on, went up, and came down again to do the same."""
    game, steps = house_with_a_gallery(win, monkeypatch, tmp_path)
    for i in range(4):
        n = len(steps)
        for place, room, pos in (("bedroom", 2, (-4, -8)), ("kitchen", 1, (4, 3))):
            rep = game.travel(place)
            assert win.room == room and win.pos == pos and len(set(steps)) == len(steps), (rep.text, steps[n:])
    assert len(steps) == n <= 5  # by the last time we know: two ways out of the passage were tried from below, three from above
    game.world.save()
    a, b = game.world.area, World(tmp_path).areas[1]
    assert len(a.storeys) == 2 and b.storeys == a.storeys  # in the next run as well


def test_going_out_of_a_door_and_in_again_leads_to_no_other_floor():
    """On the recorded map of a house with a gallery the way up would have led out into the garden and straight back in."""
    a = Area(1, "", {(0, r) for r in range(10)} | {(1, r) for r in range(5, 41)})
    a.exits = {(0, 0): ("down", 2, (0, 0)), (0, 9): ("right", 1, (1, 40))}
    w = World()
    w.areas, w.area, w.pos = {1: a, 2: Area(2, "", {(0, 0)}, exits={(0, 0): ("up", 1, (0, 0))})}, a, (0, 5)
    a.tread(None, (0, 5), True)
    steps = {((0, r), (1, r)) for r in range(5, 10)}
    a.walls = steps | {(q, p) for p, q in steps}
    a.storeys, a.storey = [({(0, 4), (0, 5), (0, 6)}, set(a.walls))], 0
    assert w.route(1, (1, 5)) == [(0, 9)]
    # In by a door we have not used on this floor so far, and refused at the same step: it is the same floor
    a.trail.clear()
    a.tread(None, (0, 2), True)
    assert a.storey == -1
    a.tread((0, 2), (0, 5), False)
    a.refused((0, 5), DIRS["up"])
    assert a.storey == 0 and len(a.storeys) == 1 and (0, 2) in a.storeys[0][0]


def test_a_step_refused_on_one_floor_that_goes_after_all_is_forgotten():
    a = Area(1, "", {(u, r) for u in (0, 1) for r in range(4)})
    a.tread(None, (0, 0), True)
    a.refused((0, 0), DIRS["up"])
    assert a.storeys == [({(0, 0)}, {((0, 0), (1, 0)), ((1, 0), (0, 0))})] and a.wall((0, 0), (1, 0), a.storey) == 100
    a.trail.clear()
    a.tread((0, 0), (1, 3), True)  # by some stairs
    assert a.storey == -1 and 0 < a.wall((0, 0), (1, 0), a.storey) < 100 == a.wall((0, 0), (1, 0), a.storey_at((0, 1)))
    a.refused((1, 3), DIRS["down"])
    assert a.storey == 1 and a.storey_at((0, 0)) == 0 and a.storey_at((1, 2)) == 1
    del a.storeys[1]
    a.storeys.append(({(0, 1)}, set()))
    a.tread(None, (0, 0), True)
    assert a.storey == -2 and a.wall((0, 0), (1, 0), a.storey) == 100  # no telling where we are, but it was refused in this very walk
    a.storeys.pop()
    a.trail.clear()
    a.tread((1, 3), (0, 0), True)
    a.walked((0, 0), DIRS["up"], 1)
    assert not a.storeys and ((0, 0), (1, 0)) not in a.walls and a.storey == -1


def test_somebody_in_the_way_where_two_streets_cross_is_no_other_floor(win):
    win.free[1] = {(u, 0) for u in range(-8, 9)} | {(0, r) for r in range(-8, 9)}
    game = Game(win, World())
    for key, n in (("up", 8), ("down", 16), ("up", 8), ("right", 8), ("left", 16)):
        game.walk_steps(key, n)
    area = game.world.area
    area.marks["corner"], area.trail = (-6, 0), {game.world.pos}
    win.rails = {(1, (0, 0), (-1, 0))}
    refused = area.refused
    area.refused = lambda p, d: (refused(p, d), win.rails.clear())
    rep = game.travel("corner")
    assert win.pos == (-6, 0) and not area.floors, rep.text


def test_the_street_below_a_wall_stays_apart_though_it_ends_at_a_gate_under_it():
    """The tiles of the city wall as recorded. Somebody bars the gate at (113, -28), so the walked street ends right below the wall."""
    wall = {(96, r) for r in range(-50, -26)} | {(95, r) for r in range(-37, -26)} | {(u, -27) for u in range(96, 114)} | {(u, -28) for u in range(110, 117)}
    street = {(u, r) for u in range(60, 105) for r in (-34, -33)} | {(u, -33) for u in range(105, 114)} | {(113, r) for r in range(-33, -27)}
    street |= {(106, r) for r in range(-33, -10)}
    a = Area(1, "", wall | street)
    a.trail = wall - {(115, -28), (116, -28)} - {(95, r) for r in range(-37, -26) if r != -33}
    a.refused((95, -33), DIRS["down"])
    assert a.across((95, -33), DIRS["down"]) == 2 and not a.floors
    a.refused((96, -33), DIRS["up"])
    assert a.floor == 1 and wall <= a.floors[0] and not a.floors[0] & {(u, r) for u in range(60, 95) for r in (-34, -33)}
    assert not a.floors[0] & {(u, -33) for u in range(97, 106)} and not a.walls  # only the bit at the gate is taken for the wall
    assert a.floor_at((116, -28)) == 1 and a.floor_at((106, -20)) == a.floor_at((96, -33)) == 0
    # From below the wall is the other floor, and all the rest is ours
    b = Area(1, "", wall | street | {(0, 0)})
    b.trail = {(u, -34) for u in range(60, 97)}
    b.refused((96, -34), DIRS["left"])
    assert b.across((96, -34), DIRS["left"]) == 1 and not b.floors
    b.trail |= {(96, -33)}
    b.refused((96, -33), DIRS["right"])
    assert b.floor == 0 and len(b.floors) == 1 and (0, 0) not in b.away(0) and {(96, -50), (100, -27), (116, -28)} <= b.away(0)
    assert not b.away(0) & {(u, r) for u in range(60, 106) for r in (-34, -33)}


def test_two_floors_that_turn_out_to_be_one_are_joined():
    line, side = {(u, 0) for u in range(9)}, {(4, r) for r in range(-6, 7)}
    a = Area(1, "", line | side)
    a.floors, a.trail = [set(line)], {(4, -6)}
    for r in range(-5, 1):
        a.tread((4, r - 1), (4, r), False)
    assert a.floor == 0 and a.path((4, 0), (8, 0), walked_only=True) is None
    a.tread((4, 0), (5, 0), False)
    assert not a.floors and a.path((5, 0), (8, 0), walked_only=True)
    a.floors, a.trail, a.floor = [set(line)], set(), 0
    a.tread(None, (4, 0), True)  # loaded a game right on the crossing: which floor?
    assert a.floor == 0
    a.tread((4, 0), (5, 0), False)
    assert a.floor == 1 and len(a.floors) == 1


def test_an_exit_we_walk_right_over_is_forgotten(win):
    game = Game(win, World())
    game.walk_steps("right", 9)  # through the door
    game.walk_steps("left", 1)  # and back
    w = game.world
    w.areas[2].name = "cave"
    assert win.room == 1 and w.area.id == 1
    w.connect(1, (0, 0), "down", 2, (0, 0))  # the story had carried us off there
    game.walk_steps("left", 8)
    del w.area.exits[(0, 8)]
    rep = game.travel("cave")
    assert "没有走通" in rep.text and (0, 0) not in w.area.exits, rep.text


def test_an_assumed_exit_that_is_forgotten_leaves_nothing_behind(win):
    """It stayed among the guesses, and the next walk down those stairs, from one tile further on, ended in a KeyError."""
    game = Game(win, World())
    game.walk_steps("right", 9)  # through the door
    game.walk_steps("left", 1)  # and back
    w = game.world
    w.areas[2].name = "cave"
    w.connect(1, (0, 0), "down", 2, (0, 0))
    w.area.guesses.add((0, 0))
    game.walk_steps("left", 8)
    del w.area.exits[(0, 8)]
    game.travel("cave")
    assert (0, 0) not in w.area.exits and (0, 0) not in w.area.guesses
    w.connect(1, (-1, 0), "down", 2, (0, 0))
    assert w.area.exits[(-1, 0)] == ("down", 2, (0, 0))


@pytest.mark.parametrize("on, there", [(3, True), (5, True), (7, True), (8, False)])
def test_travel_finds_an_assumed_way_back_that_begins_further_on(win, on, there):
    """Down a road to the city the exit lay 5 tiles on from where we had arrived. Travel stopped after 4 steps and forgot it."""
    win.doors = {(1, (0, 9)): (2, (0, 0)), (2, (0, -on - 1)): (1, (0, 8))}
    win.free[2] |= {(0, -r) for r in range(12)}
    game = Game(win, World())
    game.walk_steps("right", 9)
    game.walk_steps("right", 3)
    w = game.world
    w.areas[1].name = "hall"
    assert win.room == 2 and w.area.guesses == {(0, 0)}
    rep = game.travel("hall")
    assert (win.room == 1) == there and ("没有走通" in rep.text) != there, rep.text
    assert there or (0, 0) not in w.area.exits


@pytest.mark.parametrize("opens", [True, False])
def test_travel_waits_for_a_platform_that_goes_down_with_us(win, opens):
    """It got dark 2 s after the last step onto it. Travel said the exit did not open while the hero was on his way down."""
    win.doors = {(2, (0, -9)): (1, (0, 5))}
    win.holes = {(1, (0, 8)): (2, (0, -8))}
    game = Game(win, World())
    game.walk_steps("right", 12)
    game.walk_steps("right", 2)
    game.walk_steps("left", 12)
    w = game.world
    w.areas[2].name = "cave"
    known = dict(w.areas[1].exits)
    assert win.room == w.area.id == 1 and known[(0, 8)][:2] == ("right", 2) and (0, 8) not in w.area.guesses
    win.hold_up = 2.0
    if not opens:
        win.holes = {}
    rep = game.travel("cave")
    assert (win.room == w.area.id == 2) == opens and ("没有走通" in rep.text) != opens, rep.text
    assert w.areas[1].exits == known


def test_a_long_way_with_many_turns_is_walked_to_its_end(win):
    """192 steps through a town, 42 turns, never the same tile twice: given up as going back and forth."""
    way = [p for i in range(19) for p in ((i, -i), (i + 1, -i))]
    win.free[1], win.doors = set(way), {}
    game = Game(win, World())
    game.walk_steps("up", 1)
    game.world.area.visited |= set(way)
    status, rep = game.walk_path_to(way[-1], True)
    assert status == "arrived" and win.pos == way[-1], rep.text


def test_going_back_and_forth_ends_some_time(win):
    game = Game(win, World())
    game.walk_steps("up", 1)
    w, runs = game.world, []

    def too_far(key, n, wait=0.0):
        runs.append(key)
        w.pos = add(w.pos, DIRS[key], n + 1)
        return n + 1, "ok"

    game._run = too_far
    status, rep = game.walk_path_to(add(w.pos, (1, 0)))
    assert status == "blocked" and "来回修正太多次" in rep.text and len(runs) <= 32, rep.text


@pytest.fixture
def crossing(win):
    """The hero on a tile whose surroundings he has seen from other tiles. He has turned to an obstacle before."""
    game = Game(win, World())
    for key in ("up", "down", "right", "left"):
        game.walk_steps(key, 4)
    win.free[1].discard((1, 0))
    game.walk_steps("up", 1)
    win.free[1].add((1, 0))
    game.walk_steps("up", 1)
    game.walk_steps("left", 1)
    game.walk_steps("right", 1)
    game.walk_steps("down", 1)
    game.world.area.walls.clear()
    assert win.pos == game.world.pos == (0, 0) and not game.world.area.blocked
    return game


def test_the_story_holds_the_hero(win, crossing):
    """An old woman mounted a big bird, and he could not move. Three obstacles were noted around him."""
    area, seen = crossing.world.area, set(crossing.world.area.visited)
    win.stunned = True
    rep = crossing.talk_to(*click((-3, -3)))
    assert "没有转身" in rep.text and "space" not in win.taps and not area.blocked and not area.walls and area.visited == seen, rep.text
    for rep in (crossing.walk_steps("up", 2), crossing.walk_legs([("right", 2), ("up", 2)]), crossing.walk_to(*click((3, -2))), crossing.interact("down")):
        assert "没有转身" in rep.text and "space" not in win.taps and not area.blocked and not area.walls, rep.text
    win.stunned = False
    rep = crossing.walk_to(*click((-3, -3)))
    assert win.pos == (-3, -3) and "障碍" not in rep.text, rep.text


def test_one_arrow_does_not_tell_yet_but_the_next_one_does(win, crossing):
    area = crossing.world.area
    for p in ((0, -1), (1, 0)):
        win.free[1].discard(p)
        area.visited.discard(p)
    crossing.walk_steps("right", 1)
    crossing.walk_steps("left", 1)
    assert win.facing == "left" and win.pos == (0, 0)
    crossing.walk_steps("left", 1)  # he looks that way already, and it is an obstacle
    assert area.blocked == {(0, -1)}
    crossing.walk_steps("up", 1)  # he turns
    assert area.blocked == {(0, -1), (1, 0)}
    crossing.walk_steps("up", 1)
    win.stunned = True
    rep = crossing.walk_steps("left", 1)
    assert "没有转身" in rep.text and area.blocked == {(0, -1), (1, 0)}, rep.text  # known before the story held him


def test_not_turning_tells_nothing_before_he_was_seen_to_turn(win):
    game = Game(win, World())
    for key in ("up", "down", "right", "left"):
        game.walk_steps(key, 4)
    win.stunned = True
    rep = game.walk_legs([("up", 1), ("right", 1)])
    assert "没有转身" not in rep.text and rep.text.count("被挡住") == 2, rep.text


def test_a_hidden_hero_meets_obstacles_as_before(win, crossing):
    """Behind a wall nobody sees him turn."""
    area, near = crossing.world.area, {(1, 0), (0, 1), (-1, 0), (0, -1)}
    win.free[1] -= near
    area.visited -= near
    win.behind = {(1, (0, 0))}
    rep = crossing.walk_legs([(key, 1) for key in DIRS])
    assert "没有转身" not in rep.text and area.blocked == near, rep.text


def test_he_turns_at_an_obstacle_but_not_while_the_story_holds_him(sample):
    """Recorded: beside the old woman with the bird, right, up and left pressed one after the other; and at two walls."""
    a, b = sample("held_by_story_a")[HERO], sample("held_by_story_b")[HERO]
    assert differing(a, b).sum() < TURNS
    a, b = sample("turns_at_wall_a")[HERO], sample("turns_at_wall_b")[HERO]
    assert differing(a, b).sum() > 10 * TURNS


def test_whether_the_hero_is_hidden(sample):
    for name, there in (("held_by_story", True), ("hidden_by_wall", False)):
        area = Area(1)
        area.paint(sample(name + "_a"), (0, 0))
        x, y = area._corner((0, 0))
        area.canvas[y : y + 200, x : x + 320][HERO] = sample(name + "_ground")
        area.seen[y : y + 200, x : x + 320][HERO] = True
        assert area.shows_hero(sample(name + "_a"), (0, 0)) == there


def lawn(win):
    """A wood, and outside of it nothing but grass, the same on every tile."""
    grass = np.random.default_rng(3).integers(60, 110, (8, 16, 3), dtype=np.uint8)
    win.rooms[1] = np.tile(grass, (150, 150, 1))
    x, y = 500 + 160, 350 + 112
    win.rooms[1][: y + 20, : x + 40] = room(1, (1200, 2400))[: y + 20, : x + 40]
    win.free[1] = {(u, r) for u in range(-30, 31) for r in range(-30, 31)}
    win.doors = {}


def test_walks_stop_before_all_the_ground_looks_the_same(win):
    lawn(win)
    game = Game(win, World())
    rep = game.walk_steps("right", 25)
    assert "一样的地面" in rep.text and win.pos == game.world.pos and 3 < win.pos[1] < 25, rep.text
    edge, area = win.pos, game.world.area
    for rep in (game.walk_to(*click((0, 5))), game.walk_legs([("right", 5)]), game.interact("right")):
        assert "一样的地面" in rep.text and win.pos == edge, rep.text
    assert not area.blocked  # nothing stood in the way
    game.walk_on_map((0, 0))
    assert win.pos == game.world.pos == (0, 0)


def test_out_on_the_same_ground_we_can_still_walk(win):
    lawn(win)
    win.pos = (0, 28)  # as after loading a game that was saved there
    game = Game(win, World())
    game.walk_steps("right", 1)
    assert win.pos != (0, 28)


def test_recorded_lawn_outside_a_wood(sample):
    wood, edge, grass = (daylight(sample(f"lawn_{n}")) for n in ("wood_in_sight", "wood_almost_gone", "nothing_else"))
    assert [k for k, d in DIRS.items() if blind_ahead(edge, d)] == ["right", "down"]  # the wood is up left
    assert not any(blind_ahead(f, d) for f in (wood, grass) for d in DIRS.values())


def test_recorded_map_of_the_lawn_is_tidied(sample):
    """Older programs went on counting out there: tiles up to 14 steps from the truth, obstacles where nothing is, and a bit of the wood
    and a friend drawn in the middle of the grass."""
    known = {(-4, 15), (-4, 16), (-4, 17), (-4, 18), (-2, 15), (-2, 16), (-2, 17), (1, 15), (1, 16), (2, 13), (2, 14), (2, 15), (2, 16), (3, 14), (3, 15)}
    known |= {(u, 15) for u in range(-13, -4)} | {(-13, r) for r in range(16, 26)} | {(u, 25) for u in range(-21, -13)} | {(-17, r) for r in range(26, 29)}
    edge = {(-4, 19), (-2, 18), (1, 17), (2, 17), (-17, 29)}  # the first of the plain ones
    lost = {(-16, 29), (-16, 30), (-15, 30), (-14, 30), (-13, 30), (-12, 27), (-12, 28), (-12, 29), (-12, 30), (-11, 30), (-10, 30)}
    lost |= {(-3, 19), (-3, 20), (-3, 21), (-3, 22), (-2, 19), (-2, 20), (-2, 22), (-1, 18), (-1, 19), (-1, 20), (-1, 21), (-1, 22), (0, 17), (0, 18), (0, 19)}
    lost |= {(1, 18), (1, 19), (2, 18), (2, 19)}
    a, w = Area(1, "", known | edge | lost, {(-4, 22), (-3, 23), (-1, 23), (0, 22), (2, 20), (3, 19), (4, 14)}), World()
    a.canvas = sample("lawn_map").copy()
    a.seen, a.origin, a.marks = a.canvas.any(2), (-16, -88), {"grass": (0, 19)}
    w.areas[1] = w.area = a
    w.pos = (2, 13)
    before = a.view((2, 13))
    w.tidy_lawn()
    assert a.visited == known | edge and a.blocked == {(4, 14)} and a.marks == {"grass": (0, 19)}
    assert "30 个走过的格子和 6 处障碍" in w.describe()
    v = a.view((-3, 22))
    assert (np.abs(v[8:, 16:].astype(int) - v[:-8, :-16]).max(2) <= 14).mean() > 0.97  # nothing but grass
    assert (a.view((2, 13)) != before).any(2).mean() < 0.05 and a.match(before, (2, 13)) > 0.95  # the wood itself is still there
    w._tidied.clear()
    w.tidy_lawn()
    assert a.visited == known | edge and not w.news


def test_what_was_noted_out_on_the_lawn_is_forgotten(win, tmp_path):
    lawn(win)
    w = World(tmp_path)
    game = Game(win, w)
    game.walk_steps("right", 3)
    a = w.area
    x, y = 500, 350  # of tile (0, 0) in the picture of the room, see fake_game
    for r in range(4, 40):
        dx, dy = to_px((0, r))
        a.visited.add((0, r))
        a.paint(win.rooms[1][y + dy : y + dy + 200, x + dx : x + dx + 320], (0, r))
    a.blocked |= {(1, 30), (0, 40), (1, 2)}
    w.pos = w.last[1]
    w.area, w.pos = a, (0, 30)
    w.tidy_lawn()
    assert (0, 39) in a.visited  # not while we stand there
    w.pos = (0, 3)
    game.compare_maps()
    end = max(r for _, r in a.visited)
    assert 3 < end < 30 and a.visited == {(0, r) for r in range(end + 1)} and a.blocked == {(1, 2)}
    b = World(tmp_path).areas[1]
    assert b.visited == a.visited and b.blocked == a.blocked


def test_a_guess_without_an_exit_is_dropped_when_the_map_is_loaded(win, tmp_path):
    a = Area(1, "", {(0, 0), (1, 0), (2, 0)})
    a.exits, a.guesses = {(0, 0): ("left", 2, (0, 0))}, {(0, 0), (2, 0)}
    a.paint(win.capture(), (0, 0))
    a.save(tmp_path)
    Area(2, "", {(0, 0)}).save(tmp_path)
    w = World(tmp_path)
    assert w.areas[1].guesses == {(0, 0)}
    w.connect(1, (1, 0), "down", 2, (0, 0))
    assert set(w.areas[1].exits) == {(0, 0), (1, 0)}


@pytest.mark.parametrize("change, kept", [
    (None, False),
    ("walked beside it", True),
    ("no other exit", True),
    ("comes out elsewhere", True),
    ("same direction", True),
])
def test_an_exit_on_a_tile_nobody_walked_to_is_dropped_when_the_map_is_loaded(tmp_path, change, kept):
    """As recorded: stairs lead down from (1, -36). While they went dark we were thought to be on (-2, -36), across them."""
    a = Area(1, "", {(-2, -36), *((u, -36) for u in range(1, 8))})
    a.exits = {(-2, -36): ("up", 2, (-33, -4)), (1, -36): ("down", 2, (-33, -4))}
    if change == "walked beside it":
        a.visited.add((-2, -35))
    elif change == "no other exit":
        del a.exits[(1, -36)]
    elif change == "comes out elsewhere":
        a.exits[(1, -36)] = ("down", 2, (0, 0))
    elif change == "same direction":
        a.exits[(1, -36)] = ("up", 2, (-33, -4))
    right = {p: e for p, e in a.exits.items() if p != (-2, -36)}
    a.save(tmp_path)
    Area(2, "", {(-33, -4)}).save(tmp_path)
    b = World(tmp_path).areas[1]
    assert ((-2, -36) in b.exits) == ((-2, -36) in b.visited) == kept
    assert {p: e for p, e in b.exits.items() if p != (-2, -36)} == right and (1, -36) in b.visited


@pytest.mark.parametrize("change, moved", [
    (None, True),
    ("walked beside it", False),
    ("only assumed", False),
    ("too far", False),
    ("another exit there", False),
    ("water between", False),
])
def test_an_exit_kept_too_far_down_the_stairs_is_pulled_back_when_the_maps_are_loaded(tmp_path, monkeypatch, change, moved):
    """As recorded: stairs lead down from (-33, -12). While they went dark we were thought to be on (-36, -12)."""
    if change == "water between":
        monkeypatch.setattr(Area, "_at_sea", lambda self, p: self.id == 1 and p == (-35, -12))
    far, right = (-36, -12), (-33, -12)
    a = Area(1, "", {far, right, (-32, -12), (-32, -13)})
    a.exits = {far: ("down", 2, (-67, 21))}
    b = Area(2, "", {(-67, 21), (-68, 21)})
    b.exits, b.guesses = {(-67, 21): ("up", 1, far), (-68, 21): ("left", 1, (-32, -13))}, {(-67, 21)}
    if change == "walked beside it":
        a.visited.add((-36, -13))
    elif change == "only assumed":
        a.guesses.add(far)
    elif change == "too far":
        a.visited -= {right, (-32, -12)}
    elif change == "another exit there":
        a.exits[right] = ("right", 2, (-68, 21))
    for area in (a, b):
        area.save(tmp_path)
    w = World(tmp_path)
    c, d = w.areas[1], w.areas[2]
    at = right if moved else far
    assert c.exits[at] == ("down", 2, (-67, 21)) and len(c.exits) == len(a.exits)
    assert (far in c.visited) == (far in c.exits) == (not moved)
    assert d.exits == {(-67, 21): ("up", 1, at), (-68, 21): ("left", 1, (-32, -13))} and d.guesses == {(-67, 21)}
    if moved:
        w.area, w.pos = c, (-32, -13)
        assert w._route(2, None, set()) == [right]  # on walked ground all the way
        w.area, w.pos = d, (-67, 21)
        assert w._route(1, (-32, -12), set()) == [(-67, 21)]


@pytest.mark.parametrize("cost, late", [(0.05, 0.03), (0.05, 0.09), (0.06, 0.07), (0.01, 0.0)])  # all but the last went wrong
def test_stairs_that_go_dark_are_not_walked_across(sample, cost, late):
    """Recorded: the game walks the party down some stairs while the scene fades out. One of these pictures looked a little like
    a tile 4 steps on, so travel thought it had crossed the stairs, and forgot the exit."""
    at = [0.41, 0.54, 0.72, 0.79, 0.91, 1.04, 1.1, 1.16, 1.22, 1.29, 1.35, 1.41, 1.47, 1.54, 1.6]  # when each was drawn
    film = np.split(sample("stairs_going_dark"), len(at))

    class Stairs:
        t = 0.25 + late

        def now(self):
            return self.t

        def sleep(self, s):
            self.t += s

        def capture(self):
            self.t += cost
            return film[max(0, int(np.searchsorted(at, self.t, "right")) - 1)]

        def key_down(self, k):
            pass

        key_up = key_down

    a = Area(1)
    a.canvas = sample("stairs_going_dark_map").copy()
    a.seen, a.origin = np.ones(a.canvas.shape[:2], bool), (128, 0)
    game = Game.__new__(Game)
    game.win, game.world, game.night = Stairs(), World(), False
    game.world.areas[1] = a
    game.world.stand(a, (0, 0), film[0], paint=False)
    assert game._run("down", 4) == (1, "cut")
    assert game.world.pos == (-1, 0) and a.visited == {(0, 0), (-1, 0)}


@pytest.mark.parametrize("cost, late", [(0.01, 0.2), (0.02, 0.32), (0.03, 0.28), (0.05, 0.44)])  # all went wrong
def test_half_way_up_the_stairs_is_not_where_they_lead(sample, cost, late):
    """Recorded: the game walks the party up some stairs in an inn. Every picture on the way fits some tile for 0.1 s, and one so
    near the end was taken for the end. Travel went on from there, and came down again."""
    at = [0.22, 0.28, 0.41, 0.47, 0.59, 0.72, 0.78, 0.91, 1.03, 1.1, 1.22, 1.29]  # when each was drawn
    film = np.split(sample("stairs_in_the_inn"), len(at))

    class Stairs:
        t = late

        def now(self):
            return self.t

        def sleep(self, s):
            self.t += s

        def capture(self):
            self.t += cost
            return film[max(0, int(np.searchsorted(at, self.t, "right")) - 1)]

    below, above = (-15, -30), (-12, -39)
    a = Area(1, "", {below, above})
    a.canvas = sample("stairs_in_the_inn_map").copy()
    a.seen, a.origin = a.canvas.any(2), (824, 224)
    a.exits = {below: ("left", 1, above)}
    game = Game.__new__(Game)
    game.win, game.world, game.night, game.fight = Stairs(), World(), False, FakeFight()
    game._left = game._back = None
    game.world.areas[1] = game.world.area = a
    game.world.pos, game.world.last = below, (1, below)
    rep = game._after_cut("left")
    assert game.world.pos == above and "走出了#1，来到认识的地方#1" in rep.text, rep.text
    assert a.exits[below] == ("left", 1, above) and a.exits[above] == ("right", 1, below) and len(a.exits) == 2


@pytest.mark.parametrize("change, dropped", [
    (None, True),
    ("walked beside it", False),
    ("nothing leads there", False),
    ("another direction", False),
    ("comes out elsewhere", False),
])
def test_an_exit_half_way_up_some_stairs_is_dropped_when_the_maps_are_loaded(tmp_path, change, dropped):
    """As recorded: up at (-15, -30), down again at (-12, -38). Somewhere on the stairs we were thought to be on (-13, -36)."""
    half, top, below = (-13, -36), (-12, -38), (-15, -30)
    a = Area(1, "", {half, top, (-12, -39), (-12, -40), below, (-15, -29), (-15, -28), (-14, -32)})
    a.exits = {below: ("left", 1, half), top: ("right", 1, (-15, -29)), half: ("right", 1, (-14, -32))}
    if change == "walked beside it":
        a.visited.add((-13, -35))
    elif change == "nothing leads there":
        a.exits[below] = ("left", 1, (-12, -39))
    elif change == "another direction":
        a.exits[half] = ("down", 1, (-14, -32))
    elif change == "comes out elsewhere":
        a.exits[half] = ("right", 1, (4, -32))
    a.save(tmp_path)
    w = World(tmp_path)
    b = w.areas[1]
    assert (half not in b.exits) == (half not in b.visited) == dropped
    assert b.exits[top] == a.exits[top] and b.exits[below][2] == (top if dropped else a.exits[below][2])
    if dropped:
        w.area, w.pos = b, (-15, -28)
        assert w._route(1, (-12, -40), set()) == [below]  # up the stairs, and on along walked ground


def bedroom(change=None):
    """As recorded: up into the room at (9, -8). A story walked him on to what became (0, 0), and "right" was assumed to lead back.
    The door is at (-8, -1)."""
    inn = Area(1, "", {(7, -9), (7, -8), (8, -8), (9, -8)})
    room = Area(2, "", {(0, 0), (0, 1), (0, 2), *((x, 0) for x in range(-7, 0)), (-7, -1), (-8, -1)})
    inn.exits = {(9, -8): ("up", 2, (0, 0))}
    room.exits, room.guesses = {(0, 0): ("right", 1, (9, -8)), (-8, -1): ("down", 1, (7, -8))}, {(0, 0)}
    if change == "opposite to the way in":
        room.exits[(0, 0)] = ("down", 1, (9, -8))
    elif change == "walked":
        room.guesses.clear()
    elif change == "the other one only assumed":
        room.guesses.add((-8, -1))
    elif change == "the other one comes out elsewhere":
        room.exits[(-8, -1)] = ("down", 1, (4, -8))
    elif change == "the other one in another direction":
        room.exits[(-8, -1)] = ("left", 1, (7, -8))
    elif change == "way in unknown":
        inn.exits.clear()
    return inn, room


@pytest.mark.parametrize("change, dropped", [
    (None, True),
    ("opposite to the way in", False),
    ("walked", False),
    ("the other one only assumed", False),
    ("the other one comes out elsewhere", False),
    ("the other one in another direction", False),
    ("way in unknown", False),
])
def test_a_way_back_assumed_where_a_story_led_us_is_dropped_when_the_maps_are_loaded(tmp_path, change, dropped):
    inn, room = bedroom(change)
    inn.save(tmp_path)
    room.save(tmp_path)
    w = World(tmp_path)
    b = w.areas[2]
    assert ((0, 0) not in b.exits) == dropped and b.exits[(-8, -1)] == room.exits[(-8, -1)]
    assert b.visited == room.visited and w.areas[1].exits == inn.exits
    if dropped:
        assert not b.guesses
        w.area, w.pos = b, (0, 2)
        assert w.route(1) == [(-8, -1)]


def test_a_way_back_assumed_where_a_story_led_us_is_dropped_once_the_door_is_walked():
    inn, room = bedroom()
    del room.exits[(-8, -1)]
    w = World()
    w.areas, w.area, w.pos = {1: inn, 2: room}, inn, (7, -8)
    game = Game.__new__(Game)
    game.world, game._left, game._back = w, (2, (-8, -1), "down"), None
    game._link()
    assert room.exits == {(-8, -1): ("down", 1, (7, -8))} and not room.guesses
    assert inn.exits[(9, -8)] == ("up", 2, (0, 0))


@pytest.mark.parametrize("walk, n, dropped", [
    (lambda g, n: g.walk_steps("left", n), 3, False),
    (lambda g, n: g.walk_steps("left", n), 4, True),
    (lambda g, n: g.walk_legs([("left", n)]), 4, True),
])
def test_a_way_back_assumed_where_we_walk_on_is_dropped(win, tmp_path, walk, n, dropped):
    """As recorded: a sign on the floor took us to (0, 0), "down" was assumed to lead back, and 12 steps that way were plain ground."""
    win.doors = {(1, (0, 9)): (2, (0, 0))}
    game = Game(win, World(tmp_path))
    game.walk_steps("right", 9)
    game.walk_steps("right", 1)
    w = game.world
    start = next(iter(w.area.guesses))
    assert win.room == 2 and w.area.exits[start][:2] == ("left", 1)
    game.walk_steps("left", 1)
    walk(game, n - 1 + (w.pos[1] - start[1] + 1))
    assert w.pos == add(start, (0, -n)) and w.area.name == ""
    assert (start not in w.area.exits) == (start not in w.area.guesses) == dropped
    assert (start not in World(tmp_path).areas[w.area.id].exits) == dropped


@pytest.mark.parametrize("change, dropped", [
    (None, True),
    ("one step less", False),
    ("a gap", False),
    ("a railing", False),
    ("walked", False),
    ("same map", False),
])
def test_a_way_back_assumed_on_an_older_map_is_dropped_once_we_are_there(tmp_path, change, dropped):
    tower, pool = Area(1, "", {(22, 1)}), Area(2, "", {(-u, 0) for u in range(13)})
    tower.exits = {(22, 1): ("up", 2, (0, 0))}
    pool.exits, pool.guesses = {(0, 0): ("down", 1, (22, 1))}, {(0, 0)}
    if change == "one step less":
        pool.visited = {(-u, 0) for u in range(4)}
    elif change == "a gap":
        pool.visited.discard((-2, 0))
    elif change == "a railing":
        pool.walls = {((-2, 0), (-3, 0)), ((-3, 0), (-2, 0))}
    elif change == "walked":
        pool.guesses.clear()
    elif change == "same map":  # a bridge where the picture goes dark
        pool.exits[(0, 0)] = ("down", 2, (-6, 0))
    tower.save(tmp_path)
    pool.save(tmp_path)
    w = World(tmp_path)
    w.area, w.pos = w.areas[2], (-12, 0)
    w.save()
    w = World(tmp_path)
    assert w.areas[2].exits == ({} if dropped else pool.exits) and w.areas[2].guesses == (set() if dropped else pool.guesses)
    assert w.areas[1].exits == tower.exits and w.areas[2].visited == pool.visited


@pytest.mark.parametrize("change, first", [
    (None, (-1, 1)),
    ("bumped after 3 steps", (-1, 1)),
    ("bumped after 4 steps", (0, 0)),
    ("never tried", (0, 0)),
    ("walked", (0, 0)),
    ("no other way", (0, 0)),
    ("the other way has a gap", (0, 0)),
])
def test_an_assumed_exit_with_a_wall_behind_it_is_put_off_for_good(tmp_path, change, first):
    """As recorded in a hut: "down" was assumed at (0, 0), the wall is 2 steps on, and the door is at (-1, 1). The next program knows."""
    town, hut = Area(1, "", {(31, -56), (32, -55)}), Area(2, "", {(1, 0), (0, 0), (-1, 0), (-1, 1)})
    town.exits = {(31, -56): ("up", 2, (0, 0))}
    hut.blocked = {(-2, 0)}
    hut.exits, hut.guesses = {(0, 0): ("down", 1, (31, -56)), (-1, 1): ("right", 1, (32, -55))}, {(0, 0)}
    if change and change.startswith("bumped"):
        n = int(change.split()[2])
        hut.visited |= {(-u, 0) for u in range(n + 1)}
        hut.blocked = {(-n - 1, 0)}
        town.exits = {}
    elif change == "never tried":
        hut.blocked.clear()
    elif change == "walked":
        hut.guesses.clear()
    elif change == "no other way":
        del hut.exits[(-1, 1)]
    elif change == "the other way has a gap":
        hut.visited.add((-5, 5))
        hut.exits[(-5, 5)] = hut.exits.pop((-1, 1))
    town.save(tmp_path)
    hut.save(tmp_path)
    w = World(tmp_path)
    w.area, w.pos = w.areas[2], (0, 0)
    assert w.route(1) == [first] and w.areas[2].exits == hut.exits  # put off, not forgotten: a door may have been shut


def test_travel_does_not_try_an_assumed_exit_again_in_the_next_game(win, tmp_path):
    win.doors = {(1, (0, 9)): (2, (0, 0)), (2, (4, 0)): (1, (0, 8))}
    win.free[2] -= {(0, -2)}
    for again in (False, True):
        game = Game(win, World(tmp_path))
        w = game.world
        game.walk_steps("right", 9)
        game.walk_steps("right", 1)
        if not again:
            w.areas[1].name = "hall"
            game.walk_steps("left", 1)
            game.walk_steps("up", 4)  # the real door
            assert win.room == 1
            game.walk_steps("right", 1)
        assert win.room == 2 and w.area.guesses == {(0, 0)}
        rep = game.travel("hall")
        assert win.room == 1 and w.area.id == 1, rep.text
        assert w.shut == (set() if again else {(2, (0, 0))}), rep.text


def test_an_assumed_exit_can_be_dropped_twice():
    """By World.save on the way to it, and by travel once it has walked over it."""
    a = Area(1, "", {(0, 0)})
    a.exits, a.guesses = {(0, 0): ("down", 2, (0, 0))}, {(0, 0)}
    a.forget_exit((0, 0))
    a.forget_exit((0, 0))
    assert not a.exits and not a.guesses


@pytest.mark.parametrize("what, told", [("fire", False), ("door", True), ("door and fire", True), ("nothing", None)])
def test_a_fire_that_flickers_is_nothing_that_opened(win, what, told):
    """Whenever we pressed space beside a brazier, the report said to have a look whether something had opened."""
    win.free[1] -= {(1, 0)}
    game = Game(win, World())

    def colours(f):
        f = f.copy()
        if "fire" in what:
            f[50:75, 185:205] = np.random.default_rng(int(win.t / 0.1)).integers(0, 250, (25, 20, 3))
        if "door" in what and "space" in win.taps:
            f[70:100, 112:135] = 0
        return f

    win.colours = colours
    rep = game.interact("up")
    assert ("看看是不是打开了什么" in rep.text) == bool(told), rep.text
    assert ("没看出打开了什么" in rep.text) == (told is False) and ("没有反应" in rep.text) == (told is None), rep.text


def test_a_way_that_was_only_assumed_is_tried_last():
    w = World()
    here, there = Area(1, "", {(x, 0) for x in range(6)}), Area(2, "", {(0, 0)})
    here.visited.add((20, 0))  # walked as well, but the way there has a gap
    w.areas, w.area, w.pos = {1: here, 2: there}, here, (0, 0)
    w.connect(1, (5, 0), "right", 2, (0, 0))
    w.connect(1, (20, 0), "up", 2, (0, 0))
    here.guesses.add((5, 0))
    assert w.route(2) == [(5, 0)]
    w.shut.add((1, (5, 0)))
    assert w.route(2) == [(20, 0)]


def test_a_battlefield_as_brown_as_the_panels(win):
    g, f = fight(win, enemies=((40, 60, 100),), party=((100, 100, 50, 50),))
    f.ground = np.full((200, 320, 3), (72, 36, 16), np.uint8)  # as measured where it happened: 38% of the pixels have that colour
    f.ground[np.random.default_rng(5).random((200, 320)) < 0.38] = (48, 20, 8)
    r = g.battle_orders([{"act": "attack"}])
    assert "指令：攻击" in r.text and "敌方掉血" in r.text and "我方掉血：10(" in r.text, r.text
    assert len(f.log) == 1


# --- learning what the icons of the battle wheel look like ----------------------
def by_day(f):
    return f


def forget_icons():
    battle.looks().unlink()


ONE_EACH = [{"act": "attack", "x": 90 * SX, "y": 50 * SY}, {"act": "magic", "row": 1, "col": 2, "x": 40 * SX, "y": 60 * SY}]


def same_looks(icons, names):
    assert sorted(icons) == sorted(names)
    for name in names:
        want, got = wheel_looks()[name], icons[name]
        assert (want[..., 3] == got[..., 3]).mean() > 0.97 and np.abs(want - got)[..., :3][want[..., 3] == got[..., 3]].max() <= 12, name


@pytest.mark.parametrize("night", [False, True])
@pytest.mark.parametrize("lost", [0, 1])
def test_the_first_fight_teaches_the_icons(win, night, lost):
    forget_icons()
    win.colours = tint if night else by_day
    g, f = fight(win)
    f.eaten = lost
    r = g.battle_orders(ONE_EACH)
    assert f.log == [("attack", 1), ("thunder", 0)], r.text
    same_looks(battle.Wheel().icons, battle._ICONS)  # the next program finds them
    assert battle.Wheel().by_day is not night


def test_what_was_learned_at_night_is_learned_again_by_day(win):
    forget_icons()
    win.colours = tint
    g, f = fight(win)
    g.battle_orders(ONE_EACH)
    win.colours = by_day
    g.fight.begin()
    g.fight.over, before = True, win.taps.count("left")
    g.battle_orders([{"act": "defend"}, {"act": "defend"}])
    assert g.fight.wheel.by_day and battle.Wheel().by_day and win.taps.count("left") == before + 2
    win.colours = tint  # and the night does not spoil it
    g.fight.over = True
    g.battle_orders([{"act": "defend"}, {"act": "defend"}])
    assert g.fight.wheel.by_day and win.taps.count("left") == before + 2


def test_an_icon_somebody_alone_cannot_use_is_learned_later(win):
    forget_icons()
    g, f = fight(win, enemies=[(60, 60, 500)], party=[(100, 100, 50, 50)])
    r = g.battle_orders([{"act": "attack"}])
    assert f.log == [("attack", 0)], r.text
    same_looks(g.fight.wheel.icons, ["attack", "magic", "other"])
    assert not g.fight._icon("joint")
    win.fight, g.fight.over = FakeFight(), True
    g.fight.begin()
    assert g.fight._icon("joint") and win.fight.icon == "joint"
    same_looks(battle.Wheel().icons, battle._ICONS)


def test_an_unknown_icon_that_is_chosen_is_still_the_wheel(win):
    g, f = fight(win)
    del g.fight.wheel.icons["joint"]
    f.icon = "joint"
    assert g.fight.state(g.fight.see()) == "wheel" and g.fight.wheel.chosen(g.fight.see()) == "?"


def test_known_icons_are_not_tried_out_again(win):
    g, f = fight(win)
    g.battle_orders([{"act": "defend"}, {"act": "defend"}])
    assert not {"left", "right", "down"} & set(win.taps)


def test_when_the_icons_cannot_be_learned_the_player_is_told_at_once(win, monkeypatch):
    forget_icons()
    monkeypatch.setattr(battle.Wheel, "learn", lambda self, shots, by_day=True: list(self.icons))
    g, f = fight(win)
    r = g.battle_orders(ONE_EACH)
    assert "用 press_keys" in r.text and not f.log, r.text
    taps, t = len(win.taps), win.t
    r = g.battle_orders(ONE_EACH)
    assert "用 press_keys" in r.text and win.t - t < 3 and len(win.taps) == taps, r.text


def test_an_icon_that_could_not_be_learned_can_still_be_chosen(win, monkeypatch):
    g, f = fight(win)
    del g.fight.wheel.icons["magic"]
    monkeypatch.setattr(battle.Wheel, "learn", lambda self, shots, by_day=True: list(self.icons))
    r = g.battle_orders(ONE_EACH)
    assert f.log == [("attack", 1), ("thunder", 0)], r.text
    win.fight, g.fight.over = FakeFight(party=[(100, 100, 50, 50)]), True
    del g.fight.wheel.icons["joint"]
    assert not g.fight._icon("joint")


def test_the_icons_are_learned_although_a_target_was_left_open(win):
    forget_icons()
    g, f = fight(win)
    f.mode, f.act = "aim", "attack"
    r = g.battle_orders(ONE_EACH)
    assert f.log == [("attack", 1), ("thunder", 0)], r.text
    same_looks(g.fight.wheel.icons, battle._ICONS)


def test_one_known_icon_is_not_enough_to_know_the_wheel(win):
    """This happened in a real fight: only one icon had been learned, and every order was refused."""
    g, f = fight(win)
    g.fight.wheel.icons = {"magic": g.fight.wheel.icons["magic"]}
    r = g.battle_orders(ONE_EACH)
    assert f.log == [("attack", 1), ("thunder", 0)], r.text
    same_looks(g.fight.wheel.icons, battle._ICONS)
