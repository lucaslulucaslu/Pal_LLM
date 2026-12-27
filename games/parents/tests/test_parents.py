"""中国式家长: whose saved games lie where, how a child is counted, and when the game is taken to wait for the player."""

import json

import numpy as np
import pytest

from games.parents import contest, table
from games.parents.kit import Kit
from pal_llm import config, games, prompts
from pal_llm.config import Settings


@pytest.fixture
def place(tmp_path, monkeypatch):
    """The folder the game uses, with a saved game of the owner's."""
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    start = tmp_path / "state/parents/_start/Save"
    start.mkdir(parents=True)
    (start / "child.sav").write_text("newborn")
    saves = tmp_path / "game/Save"
    saves.mkdir(parents=True)
    (saves / "child.sav").write_text("the owner's")
    return saves


def test_the_owner_gets_their_saves_back(place):
    table.lend("sol", False, place)
    assert (place / "child.sav").read_text() == "newborn"
    (place / "child.sav").write_text("turn 9")
    table.give_back(place)
    assert (place / "child.sav").read_text() == "the owner's"
    table.lend("sol", True, place)
    assert (place / "child.sav").read_text() == "turn 9"
    table.give_back(place)


def test_a_run_that_was_cut_off_loses_nothing(place):
    table.lend("sol", False, place)
    (place / "child.sav").write_text("turn 9")
    table.lend("luna", False, place)  # nobody has given anything back
    assert (place / "child.sav").read_text() == "newborn"
    table.give_back(place)
    assert (place / "child.sav").read_text() == "the owner's"
    assert (table.folder() / "_files/sol/child.sav").read_text() == "turn 9"


def test_an_owner_without_saves(place):
    (place / "child.sav").unlink()
    place.rmdir()
    table.lend("sol", False, place)
    table.give_back(place)
    assert not place.exists()


@pytest.mark.parametrize(("said", "points"), [("高考总分是612分，考上了重点大学", 612), ("画面显示总分 498，录取", 498), ("考了 703 分", 703), ("通知书上写着“你以72分数被我校录取”，学校为“家里蹲”", 72), ("孩子考完了", None), ("体魄 18，尚未出现高考总分或录取结果", None), ("中考总分 520", None)])
def test_the_total(said, points):
    assert contest.total(said) == points


def test_a_child_is_written_down_once(place):
    s = Settings(game="parents", player="sol-medium", state_dir=config.PROJECT_ROOT / "state/parents/sol", runs_dir=config.PROJECT_ROOT / "runs/parents/sol")
    s.state_dir.mkdir(parents=True)
    run = s.runs_dir / "20261226-210000"
    run.mkdir(parents=True)
    steps = [{"type": "call"}, {"type": "call"}, {"type": "stop", "why": "the goal is reached: 高考总分 655，录取到北方大学"}]
    (run / "steps.jsonl").write_text("\n".join(map(json.dumps, steps)), encoding="utf-8")
    (s.state_dir / "run.json").write_text(json.dumps({"runs": [run.name], "played": 600.0}))
    contest.record(s, "gpt-6.2-sol", "medium")
    (one,) = contest.results()
    assert (one["score"], one["actions"], one["minutes"]) == (655, 2, 10.0) and not contest._state(s)
    assert "655" in contest.standing()


class Film:
    """A window that shows one picture after another, 0.05 s each."""

    def __init__(self, picture):
        self.n, self.picture = 0, picture

    def capture(self):
        return self.picture(self.n)

    def sleep(self, seconds):
        self.n += max(1, round(seconds / 0.05))

    def now(self):
        return self.n * 0.05


def test_it_waits_for_a_scene_but_not_for_the_pointing_hand():
    def picture(n):
        f = np.zeros((720, 1280, 3), np.uint8)
        f[600:660, 100:160] = 255 if n % 4 < 2 else 0  # the hand, for ever
        if n < 60:
            f[100:300, (n * 12) % 900 : (n * 12) % 900 + 200] = 200  # a scene of 3 s
        return f

    film = Film(picture)
    Kit(film).settle()
    assert 3.0 <= film.now() < 7


def room(n, notice=(), opened=None):
    f = np.zeros((720, 1280, 3), np.uint8)
    f[400:440, 40:200] = 100 + 40 * (n % 3)  # a button that glows, for ever
    if notice and notice[0] <= n < notice[1]:
        f[410:440, 400:900] = 220
    if opened is not None and n >= opened:
        f[100:600, 300:1000] = 180
    return f


@pytest.mark.parametrize(
    ("what", "said", "pages"),
    [({"notice": (3, 40)}, "途中闪过", 1), ({}, "", 0), ({"opened": 4}, "画面变了", 0), ({"notice": (3, 20), "opened": 25}, "画面变了", 0)],
)
def test_a_notice_that_goes_by_is_shown(what, said, pages):
    film = Film(lambda n: room(n, **what))
    kit = Kit(film)
    film.click = lambda *a: film.sleep(0.05)
    for _ in range(2 if not what else 1):  # the second time it knows what glows
        report = kit.click(100, 100)
    assert said in report.text and len(report.pages) == pages and ("途中闪过" in report.text) == bool(pages)
    if pages:
        assert report.pages[0][420, 600, 0] == 220


@pytest.mark.parametrize(("why", "over"), [("the goal is reached: 尚未出现高考总分", False), ("the goal is reached: 高考总分 612", True), ("asked to stop", False)])
def test_only_a_total_ends_the_run(place, monkeypatch, why, over):
    s = Settings(game="parents", player="p", state_dir=config.PROJECT_ROOT / "s", runs_dir=config.PROJECT_ROOT / "r")
    s.state_dir.mkdir()
    s.runs_dir.mkdir()
    (s.state_dir / "run.json").write_text(json.dumps({"runs": [], "played": 0.0}))

    def run(command, **_):
        (s.runs_dir / "1").mkdir()
        (s.runs_dir / "1/steps.jsonl").write_text(json.dumps({"type": "call"}) + "\n" + json.dumps({"type": "stop", "why": why}), encoding="utf-8")
        return type("Done", (), {"returncode": 0})

    monkeypatch.setattr(contest.subprocess, "run", run)
    assert contest.bout(s, "gpt-6-luna", "medium", 10, 0, 0.95) is over
    assert contest._state(s)["runs"] == ["1"]


def test_the_game_is_woken_before_every_action():
    class Hands:
        _awake, woken = True, 0

        def wake(self):
            self.woken += not self._awake
            self._awake = True

    film = Film(room)
    film.hands, film.release = Hands(), lambda: None
    kit = Kit(film)
    kit.resume("wait")
    kit.resume("wait")
    assert film.hands.woken == 2


def test_what_the_player_reads():
    text = prompts.system_prompt(games.load("parents"))
    assert "高考总分" in text and "goal_reached" in text and "\\\n" not in text


def test_a_copy_of_the_game_goes_by_another_name(place, monkeypatch, tmp_path):
    """Two players, two folders of saved games: the game finds its files by its name."""
    game = tmp_path / "installed"
    (game / "game_Data").mkdir(parents=True)
    (game / "game.exe").write_bytes(b"exe")
    for name in table.NAMED:
        (game / name).write_bytes(b"\0moyuwan\0" + table.NAME.encode() + b"\0")
    monkeypatch.setattr(table, "game_folder", lambda: game)
    copy = table.game_at(1)
    assert table.game_at(0) == game and (copy / "game.exe").samefile(game / "game.exe")
    for name in table.NAMED:
        assert table.NAME.encode() in (game / name).read_bytes() and len((copy / name).read_bytes()) == len((game / name).read_bytes())
        assert table.called(1).encode() in (copy / name).read_bytes()
    assert len({table.saves_at(n) for n in range(3)}) == 3 and len(table.called(2)) == len(table.NAME)
    (copy / "old.txt").write_text("")
    assert table.game_at(1) == copy and (copy / "old.txt").exists()  # made once …
    (game / table.NAMED[0]).write_bytes(b"new version " + table.NAME.encode())
    assert not (table.game_at(1) / "old.txt").exists()  # … and again when Steam has brought another one


def test_two_places_do_not_mix_their_saves(place, tmp_path):
    here, there = tmp_path / "LocalLow/a/Save", tmp_path / "LocalLow/b/Save"
    table.lend("sol", again=False, saves=here)
    table.lend("opus", again=False, saves=there, place=1)
    (here / "x").write_text("sol")
    (there / "x").write_text("opus")
    table.give_back(there, 1)
    assert (here / "x").read_text() == "sol" and not there.exists()
    table.give_back(here)
    files = table.folder() / "_files"
    assert [(files / who / "x").read_text() for who in ("sol", "opus")] == ["sol", "opus"]
