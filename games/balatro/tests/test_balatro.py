"""小丑牌: what the referee reads, how a run is counted, and when the game is taken to wait for the player."""

import itertools
import json
import os

import numpy as np
import pytest

from games.balatro import contest, referee, table
from games.balatro.kit import CELL, GLITTER, SIGN, SUM, Kit
from pal_llm import config, games, prompts
from pal_llm.config import Settings


def run(seed="AAAA", ante=1, round=1, played=0, won=False, chips=0, jokers=()):
    """A saved run as the game writes it."""
    hands = {"Pair": {"level": 2, "played": 3}, "Flush": {"level": 1, "played": 0}}
    cards = {i + 1: {"save_fields": {"center": k}, **({"edition": {e: True}} if e else {})} for i, (k, e) in enumerate(jokers)}
    return {
        "STATE": 1, "BLIND": {"name": "Big Blind", "boss": False, "chips": 450},
        "cardAreas": {"jokers": {"cards": cards}, "deck": {"cards": {1: {}, 2: {}}}, "hand": {"cards": {1: {}}}},
        "GAME": {
            "pseudorandom": {"seed": seed}, "round_resets": {"ante": ante}, "round": round, "won": won, "chips": chips, "dollars": -2, "hands_played": played, "hands": hands,
            "current_round": {"hands_left": 3, "discards_left": 4}, "used_vouchers": {"v_blank": True},
            "round_scores": {"hand": {"amt": 1.5e12}, "times_rerolled": {"amt": 0}, "cards_purchased": {"amt": 1}},
        },
    }  # fmt: skip


@pytest.fixture
def save(tmp_path):
    """Writes a run, every time a second after the last one: two files written at once can bear the same time."""
    path, clock = tmp_path / "save.jkr", itertools.count(1_800_000_000)

    def write(**what):
        path.write_bytes(table.packed("return " + table.lua(run(**what))))
        os.utime(path, (now := next(clock), now))
        return path

    return write


def test_a_file_of_the_game_can_be_read():
    said = {"a": 'he said "no" \\ {x}', "b": {1: True, 2: False, 3: {}}, "n": -1.25, "big": 3e20, "中": "小丑"}
    text = "return " + table.lua({k: v for k, v in said.items() if k != "a"})[:-1] + '["a"]="he said \\"no\\" \\\\ {x}",}'
    assert referee.unpacked(table.packed(text)) == said


def test_what_matters_of_a_run(save):
    now = referee.read(save(ante=3, round=8, chips=120, jokers=[("j_joker", ""), ("j_blueprint", "polychrome")]))
    assert (now["ante"], now["round"], now["need"], now["money"], now["best"], now["deck"]) == (3, 8, 450, -2, 1.5e12, 3)
    assert now["jokers"] == ["j_joker", "j_blueprint+polychrome"] and now["hands"] == {"Pair": [2, 3]} and now["vouchers"] == ["v_blank"]


def follow(save, tmp_path):
    r = referee.Referee(save(), tmp_path / "sheet.jsonl")
    r.look()
    return r


def test_a_run_is_lost_when_the_game_removes_it(save, tmp_path):
    r = follow(save, tmp_path)
    save(played=1, chips=60).unlink()
    r.look()
    assert r.outcome == "lost" and r.last["round"] == 1


def test_a_run_is_won_when_the_game_says_so(save, tmp_path):
    r = follow(save, tmp_path)
    save(ante=9, round=24, played=60, won=True)
    r.look()
    assert (r.outcome, r.back) == ("won", 0) and len((tmp_path / "sheet.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_another_run_and_a_step_back_are_noticed(save, tmp_path):
    r = follow(save, tmp_path)
    for step in {"played": 2}, {"played": 1}:
        save(**step)
        r.look()
    assert (r.outcome, r.back) == ("", 1)
    save(seed="BBBB")
    r.look()
    assert r.outcome == "restarted" and r.last["seed"] == "AAAA"


def test_a_file_that_is_just_being_written_is_read_later(save, tmp_path):
    r = follow(save, tmp_path)
    whole = save(played=5).read_bytes()
    r.save.write_bytes(whole[: len(whole) // 2])
    r.look()
    assert r.last["played"] == 0 and not r.outcome
    r.save.write_bytes(whole)
    r.look()
    assert r.last["played"] == 5


# --- waiting ------------------------------------------------------------------------------------
class Film:
    """`draw(t)` changes a grey picture as it is at time t."""

    def __init__(self, draw):
        self.draw, self.t = draw, 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def capture(self):
        f = np.full((720, 1280, 3), 90, np.uint8)
        self.draw(f, self.t)
        return f


def cards(f, t):
    """Five cards move, one after the other, until 4 s are over."""
    i = min(int(t / 0.8), 4)
    up = int(40 * abs(np.sin(t * 9))) if t < 4 else 0
    for k in range(5):
        y = 480 - (up if k == i else 0)
        f[y : y + 130, 360 + 100 * k : 440 + 100 * k] = 230


def lights(y, x):
    """Something that blinks all the time."""

    def draw(f, t):
        f[y : y + 100, x : x + 200] = 40 + 60 * (int(t * 10) % 3)

    return draw


def again(f, t):
    """The first card counts again and again for 2.5 s, and the sum with it; then the others."""
    i = 0 if t < 2.5 else min(int((t - 2.5) / 0.5) + 1, 4)
    if t < 4.5:
        f[400:440, 200:300] = 100 + int(t * 20) % 4 * 30
    for k in range(5):
        y = 480 - (int(40 * abs(np.sin(t * 9))) if t < 4.5 and k == i else 0)
        f[y : y + 130, 360 + 100 * k : 440 + 100 * k] = 230


def waited(kit, draw):
    kit.win = Film(draw)
    kit.settle()
    return kit.win.t


def test_waits_until_the_last_card_has_moved():
    assert 4.3 < waited(Kit(None), cards) < 5.2


def test_a_card_that_counts_many_times_is_not_taken_for_glitter():
    assert 4.9 < waited(Kit(None), again) < 5.6


def test_the_sign_of_the_shop_does_not_keep_it_waiting():
    sign = lights(80, 80)
    assert waited(Kit(None), sign) < 1.0
    assert 4.3 < waited(Kit(None), lambda f, t: (sign(f, t), cards(f, t))) < 5.2


def test_a_card_that_glitters_keeps_it_waiting_only_once():
    kit, foil = Kit(None), lights(60, 500)
    assert GLITTER < waited(kit, foil) < GLITTER + 1.5
    assert waited(kit, foil) < 1.0  # it knows it now
    assert 4.3 < waited(kit, lambda f, t: (foil(f, t), cards(f, t))) < 5.2


def test_places_are_told_apart():
    assert 720 % CELL == 1280 % CELL == 0
    places = np.zeros((720 // CELL, 1280 // CELL), int)
    places[SIGN] += 1
    places[SUM] += 1
    assert places.max() == 1


# --- the contest -----------------------------------------------------------------------------------
def test_the_seeds_can_be_typed_into_the_game():
    assert len(set(contest.SEEDS)) == len(contest.SEEDS) == 10
    assert all(len(s) == 8 and set(s) <= set("ABCDEFGHIJKLMNPQRSTUVWXYZ123456789") for s in contest.SEEDS)


def test_players_have_everything_to_themselves(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    a, b = (Settings(game="balatro", player=p) for p in ("gpt-6-luna-low", "gpt-6-luna-high"))
    assert a.state_dir != b.state_dir and a.runs_dir != b.runs_dir and a.seat != b.seat
    assert not b.title("Balatro").startswith(a.title("Balatro"))
    alone = Settings(game="balatro")
    assert alone.seat == "pal_llm_balatro" and alone.title("Balatro") == "Balatro" and alone.state_dir == tmp_path / "state/balatro"


def test_what_goes_on_to_the_next_run(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    s = Settings(game="balatro", player="x")
    s.state_dir.mkdir(parents=True)

    def leave():
        (s.state_dir / "handover.txt").write_text("输了", encoding="utf-8")
        (s.state_dir / "journal.json").write_text(json.dumps({"lessons": "早买小丑", "run": "同花"}), encoding="utf-8")

    leave()
    contest._clear(s, fresh=False)
    assert json.loads((s.state_dir / "journal.json").read_text(encoding="utf-8")) == {"lessons": "早买小丑", "run": ""}
    assert not (s.state_dir / "handover.txt").exists()
    leave()
    contest._clear(s, fresh=True)
    assert not list(s.state_dir.iterdir())


def test_the_share_of_the_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    s = Settings(game="balatro", player="x")
    for run, shares in {"1": (0.2, 0.5, 0.9, 0.1, 0.3), "2": (0.6, 0.7)}.items():  # the window begins anew after 0.9
        (s.runs_dir / run).mkdir(parents=True)
        lines = [{"type": "usage", "plan": {"5_hours": v}} for v in shares] + [{"type": "say"}]
        (s.runs_dir / run / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    assert contest._plan(s, ["1", "2"]) == {"5_hours": 1.1}


@pytest.mark.parametrize(
    ("why", "plan", "wait"),
    [
        ("plan usage reached 81% (limit set to 80%)", {"5_hours": 0.81, "seven_day": 0.3}, contest.PAUSE),
        ("the plan limit is used up until 12-26 05:00", {"five_hour": 1.0, "seven_day": 0.3}, contest.PAUSE),
        ("plan usage reached 81% (limit set to 80%)", {"5_hours": 0.2, "seven_day": 0.81}, None),
        ("asked to stop", {}, None),
        ("4 minutes are up", {}, None),
        ("the game has closed its window", {"seven_day": 0.3}, 5.0),
        ("", {}, 5.0),  # the program itself has gone
    ],
)
def test_a_run_that_was_broken_off_goes_on(monkeypatch, tmp_path, why, plan, wait):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    s = Settings(game="balatro", player="x")
    s.state_dir.mkdir(parents=True)
    (s.runs_dir / "1").mkdir(parents=True)
    (s.state_dir / "run.json").write_text(json.dumps({"n": 1, "runs": ["1"]}), encoding="utf-8")
    events = [{"type": "usage", "plan": plan}] + ([{"type": "stop", "why": why}] if why else [])
    (s.runs_dir / "1/steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events), encoding="utf-8")
    assert contest.pause(s, 0.8) == wait


def test_the_standing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    (tmp_path / "runs/balatro").mkdir(parents=True)
    row = lambda player, n, outcome, ante, round: {"player": player, "n": n, "outcome": outcome, "ante": ante, "round": round, "actions": 100, "minutes": 20}  # noqa: E731
    rows = [row("a", 1, "lost", 2, 5), row("a", 2, "lost", 3, 8), row("b", 1, "lost", 1, 2), row("b", 2, "won", 8, 24), row("c-trial", 1, "won", 8, 24)]
    (tmp_path / "runs/balatro/results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    lines = contest.standing().splitlines()
    assert lines[1] == "b | 2 | 1 | 2 | 白注 | 白1-2 ✓白8-24 | 13.0 | 100 | 20" and lines[2].startswith("a | 2 | 0 | — | — |") and len(lines) == 3
    assert contest.done("a") == 2


@pytest.mark.parametrize(
    ("runs", "next_"),
    [([], 1), ([("lost", 1)], 1), ([("lost", 1), ("won", 1)], 2), ([("won", None)], 2), ([("won", 1), ("won", 2)], 3), ([("won", 1), ("lost", 2)], 0), ([("won", 1), ("won", 8)], 0)],
)
def test_a_win_leads_one_stake_up_until_a_run_is_lost(monkeypatch, runs, next_):
    rows = [{"player": "a", "outcome": o, **({"stake": s} if s else {})} for o, s in runs]  # the first runs were written down without a stake
    monkeypatch.setattr(contest, "results", lambda: [*rows, {"player": "b", "outcome": "lost", "stake": 5}])
    assert contest.rung("a") == next_


def test_the_player_hears_what_the_stake_brings():
    assert contest.about(1, 5, 1) == "这是第 1 局，共 5 局。"
    said = contest.about(3, 5, 3)
    assert "上一局" in said and "上一局" not in contest.about(3, 5, 3, climbed=False)
    assert "绿注" in said and "第 3 级" in said and "小盲注没有奖励金" in said and "永恒" not in said and "共 5 局" not in said


def test_what_the_player_is_told():
    info = games.load("balatro")
    said = prompts.system_prompt(info)
    assert "不能回主菜单" in said and "读档" not in said and "工程师" not in said and "{" not in said
    from pal_llm.journal import Journal
    from pal_llm.tools import Toolbox

    kit = Kit(None, info)
    names = [t.name for t in Toolbox(kit, Journal(None, Kit.sections), None, 60).tools()]
    assert "tell_engineer" not in names and "goal_reached" in names and "click_several" in names and "hold_keys" not in names
