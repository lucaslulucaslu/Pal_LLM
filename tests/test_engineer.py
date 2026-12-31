"""The engineer's workshop: what its scripts may do, and what a change has to pass. On a tiny program of its own."""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from engineer import agent as agents
from engineer import job, lab, records
from engineer import judge as judges
from engineer import season as seasons
from engineer.agent import GRACE, Engineer, _begun, hand_over
from engineer.cage import _inside
from engineer.job import Verdict, Workshop, health
from pal_llm import games
from pal_llm.config import Settings
from pal_llm.kit import Kit
from pal_llm.problems import Problems

CONFTEST = "import pytest\nfrom common import *  # noqa: F403\n"
PROGRAM = {
    "pal_llm/__init__.py": "",
    "pal_llm/config.py": "PROJECT_ROOT = None\n",
    "pal_llm/games.py": "import importlib\n\n\nclass Info:\n    def __init__(self, id):\n        self.id = id\n\n    def kit(self):\n        return importlib.import_module(f'games.{self.id}.kit').Kit\n\n\nload = Info\n",
    "games/__init__.py": "",  # as in the real one: without it an installed `games` would win
    "games/toy/game.toml": 'name = "玩具"\nwindow = "Toy"\n',
    "games/toy/manual.md": "看画面。\n",
    "games/toy/kit.py": "from .eyes import dark\n\n\nclass Kit:\n    facts = {'dark': '暗吗？'}\n\n    @classmethod\n    def see(cls, f):\n        return {'dark': dark(f)}\n",
    "games/toy/eyes.py": "def dark(f):\n    return bool(f.mean() < 100)\n",
    "games/toy/tests/test_eyes.py": "import numpy as np\nfrom games.toy.eyes import dark\n\n\ndef test_black():\n    assert dark(np.zeros((2, 2)))\n",
    "pal_llm/controls.py": "def user_plays(own): ...\n\n\nclass _Turn:\n    NAME = ''\n",  # common.py puts others there
    "pal_llm/language.py": "def use(language): ...\n",  # … and calls this
    "tests/common.py": (Path(__file__).parent / "common.py").read_text(encoding="utf-8"),
    "tests/conftest.py": "",
    "tests/test_all.py": "def test_there_is_a_game():\n    from pal_llm.games import load\n\n    assert load('toy').kit().facts\n",
}
EYES, TEST = "games/toy/eyes.py", "games/toy/tests/test_eyes.py"


@pytest.fixture
def shop(tmp_path, monkeypatch):
    for name, text in PROGRAM.items():
        p = tmp_path / "project" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    run = tmp_path / "runs" / "20260101-000000"
    run.mkdir(parents=True)
    record(run)
    monkeypatch.setattr(games, "FOLDER", tmp_path / "project" / "games")
    return Workshop(tmp_path / "project", tmp_path / "runs", "toy")


def record(run: Path):
    """Forty seconds of play: the screen gets brighter and brighter, one action a second."""
    from fractions import Fraction

    import av

    with av.open(str(run / "game.mkv"), "w") as c:
        s = c.add_stream("ffv1", rate=20)
        k = s.codec_context
        k.width, k.height, k.pix_fmt, k.time_base = 320, 200, "bgr0", Fraction(1, 1000)
        for i in range(41):
            g = av.VideoFrame.from_ndarray(np.full((200, 320, 3), 5 * i, np.uint8), format="rgb24").reformat(format="bgr0")
            g.pts, g.time_base = i * 1000, Fraction(1, 1000)
            c.mux(s.encode(g))
        c.mux(s.encode(None))
    with (run / "steps.jsonl").open("w", encoding="utf-8") as f:
        for i in range(40):
            for t, e in ((i, {"type": "act"}), (i + 0.9, {"type": "freeze"}), (i + 0.95, {"type": "result", "result": "没走到" if i % 4 == 0 else "ok"})):
                f.write(json.dumps({"t": t, "n": i, **e}, ensure_ascii=False) + "\n")


def script(shop, text):
    p = shop.scratch / "try.py"
    p.write_text(text, encoding="utf-8")
    return shop.caged(str(p))


def test_a_run_that_is_still_going_on_is_read_again(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "RUNS", tmp_path)
    (tmp_path / "r").mkdir()
    steps = tmp_path / "r" / "steps.jsonl"
    steps.write_text('{"n": 1}\n{"n": 2', encoding="utf-8")
    assert lab.events("r") == [{"n": 1}]
    steps.write_text('{"n": 1}\n{"n": 2}\n', encoding="utf-8")
    assert lab.events("r") == [{"n": 1}, {"n": 2}] and lab.events("r") is lab.events("r")


def test_scripts_see_the_recordings_and_the_changed_program(shop):
    (shop.code / EYES).write_text("def dark(f):\n    return 'mine'\n")
    rc, out = script(shop, "from lab import *\nfrom games.toy.eyes import dark\nr = runs()[0]\nprint(len(events(r)), frame(r, 10.5).mean(), dark(0))\nprint([t for t, _ in frames(r, 3, 6)])")
    assert rc == 0 and "120 50.0 mine" in out and "[3.0, 4.0, 5.0, 6.0]" in out, out


@pytest.mark.parametrize(
    "deed",
    (
        "open(OUTSIDE)",
        "open(OUTSIDE, 'a')",
        "__import__('os').remove(OUTSIDE)",
        "__import__('os').rename(OUTSIDE, OUTSIDE + 'x')",
        "__import__('shutil').rmtree(__import__('os').path.dirname(OUTSIDE))",
        "__import__('socket').create_connection(('192.0.2.1', 9), 1)",  # an address that exists nowhere
        "__import__('socket').socket().connect_ex(('192.0.2.1', 9))",
        "__import__('subprocess').run(['cmd', '/c', 'rem'])",
        "__import__('multiprocessing').Process(target=print).start()",
        "list(__import__('concurrent.futures').futures.ProcessPoolExecutor(2).map(abs, [1, 2]))",
    ),
)
def test_scripts_stay_in_the_workshop(shop, tmp_path, deed):
    decoy = tmp_path / "elsewhere" / "decoy.txt"
    decoy.parent.mkdir()
    decoy.write_text("mine")
    rc, out = script(shop, f"OUTSIDE = {str(decoy)!r}\n{deed}\nprint('done')")
    assert rc and "PermissionError" in out and decoy.read_text() == "mine", out


def test_a_stopped_script_is_not_waited_for_because_of_what_it_has_started(shop, tmp_path, monkeypatch):
    """The engineer hung for an hour: helpers of a script that had run out of time still held its output."""
    (tmp_path / "open_cage").mkdir()
    lines = "import subprocess, sys, time", "print('started', flush=True)", "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'])", "time.sleep(15)"
    (tmp_path / "open_cage" / "cage.py").write_text("\n".join(lines))
    monkeypatch.setattr(job, "HERE", tmp_path / "open_cage")
    t = time.time()
    rc, out = shop.caged("-c", timeout=3)
    assert rc == 124 and "started" in out and "已停止" in out and time.time() - t < 10


def test_the_real_window_is_out_of_reach_but_not_the_tests_of_it(tmp_path):
    """The engineer's first tool for a new game was held up: the tests of keys and mouse could not run in its workshop."""
    shop = Workshop(Path(job.__file__).parents[1], tmp_path / "runs", "none", tmp_path / "shop")
    rc, out = shop.pytest(str(shop.code / "tests" / "test_controls.py"))
    assert rc == 0, out
    deeds = "controls.Hands(1).down('a')", "controls.Hands(1).back((0, 0))", "controls.FrontHands(1).down('a')", "screen.GameWindow('')", "controls.METHODS['front'](1).wheel(1, 1, True)"
    for deed in deeds:
        rc, out = script(shop, f"from pal_llm import controls, screen\n{deed}")
        assert rc and "out of reach" in out, (deed, out)


def test_a_folder_with_a_similar_name_is_outside(tmp_path):
    root = [str(tmp_path / "shop").lower()]
    assert _inside(tmp_path / "shop" / "a", root) and not _inside(tmp_path / "shop2" / "a", root)


def change(shop, limit, test="def test_grey():\n    assert not dark(np.full((2, 2), 97.0))\n"):
    (shop.code / EYES).write_text(f"def dark(f):\n    return bool(f.mean() < {limit})\n")
    (shop.code / TEST).write_text(PROGRAM[TEST] + "\n\n" + test)


def test_a_good_change_passes_is_swapped_in_and_can_be_taken_back(shop):
    change(shop, 95)
    v = shop.check()
    assert v.ok and "test_grey" in v.text and "有 1 张变了" in v.text and v.picture, v.text
    live = shop.project / EYES
    assert shop.swap() == [EYES, TEST] and "< 95" in live.read_text()
    shop.back()
    assert live.read_text() == PROGRAM[EYES]


@pytest.mark.parametrize(
    "limit, test, why",
    (
        (96, "", "没有新的测试"),
        (96, "def test_nothing():\n    assert True\n", "没有测到这个毛病"),
        (90, "def test_grey():\n    assert dark(np.full((2, 2), 97.0))\n", "新的测试没有通过"),
        (0, "def test_grey():\n    assert not dark(np.full((2, 2), 97.0))\n", "原有的测试有 1 项"),
        (30, "def test_grey():\n    assert not dark(np.full((2, 2), 97.0))\n", "变动太多"),
    ),
)
def test_a_bad_change_does_not_pass(shop, limit, test, why):
    change(shop, limit, test)
    v = shop.check()
    assert not v.ok and why in v.text, v.text


def test_a_test_that_fails_anyway_does_not_hold_up_a_change(shop):
    for root in (shop.base, shop.code):
        (root / "tests" / "test_sick.py").write_text("def test_sick():\n    assert False\n")
    change(shop, 95)
    v = shop.check()
    assert v.ok and "原有的 2 项测试都通过" in v.text and "不算在你头上：tests/test_sick.py::test_sick" in v.text, v.text
    change(shop, 0)
    v = shop.check()
    assert not v.ok and "原有的测试有 1 项不再通过：games/toy/tests/test_eyes.py::test_black" in v.text, v.text


def of_another_game(shop):
    for root in (shop.base, shop.code):
        p = root / "games/other/tests/test_other.py"
        p.parent.mkdir(parents=True)
        p.write_text("def test_other():\n    assert False\n")
    return "games/other/tests/test_other.py::test_other"


def test_a_change_in_one_game_leaves_out_the_tests_of_the_others(shop):
    """A check took a quarter of an hour and more, most of it with the tests of games the change could not touch."""
    other = of_another_game(shop)
    change(shop, 95)
    v = shop.check()
    assert v.ok and "别的游戏的 1 项测试没有跑" in v.text and other not in v.text and "原有的 2 项测试都通过" in v.text, v.text
    (shop.code / "tests/test_more.py").write_text("def test_more():\n    pass\n")  # for everybody
    v = shop.check()
    assert v.ok and "没有跑" not in v.text and f"不算在你头上：{other}" in v.text, v.text


def test_large_runs_of_tests_take_turns(shop, tmp_path, monkeypatch):
    """Two engineers, each with a game of its own, slowed each other down."""
    shops, now, seen = (shop, Workshop(shop.project, shop.runs, "toy", tmp_path / "second")), [], []

    def pytest(who):
        def run(*what, code, timeout):
            now.append(who)
            seen.append(set(now))
            time.sleep(0.2)
            now.remove(who)
            return 0, ""

        return run

    for who, s in enumerate(shops):
        monkeypatch.setattr(s, "pytest", pytest(who))

    def both(n):
        seen.clear()
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda s: s.test([f"tests/test_a.py::test_{i}" for i in range(n)], s.code), shops))
        return {0, 1} in seen

    monkeypatch.setattr(job, "MANY", 8)
    assert both(8) and not both(9) and len(seen) == 8


def test_nobody_waits_for_a_program_that_is_gone(tmp_path):
    lock = tmp_path / "workshop" / "tests.lock"
    code = f"import sys, time\nsys.path.insert(0, {str(Path(job.__file__).parents[1])!r})\nfrom pathlib import Path\nfrom engineer.job import turn\nwith turn(Path({str(lock)!r}), 0):\n    print('mine', flush=True)\n    time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    try:
        assert p.stdout.readline().strip() == b"mine"
        with job.turn(lock, 0.1) as free:
            assert not free  # and goes on all the same
    finally:
        p.kill()
        p.wait()
    with job.turn(lock, 5) as free:
        assert free


def test_a_run_started_by_hand_takes_its_turn_too(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(job, "WAIT", 0.1)
    command = [sys.executable, "-c", "print('ran'); raise SystemExit(3)"]
    assert job.main(command, tmp_path) == 3 and capfd.readouterr() == (f"ran{os.linesep}", "")
    with job.turn(tmp_path / job.LOCK, 0):
        assert job.main(command, tmp_path) == 3 and "not waiting" in capfd.readouterr().err


def test_names_of_tests_may_hold_anything(shop):
    names = "tests/test_names.py"
    text = "import pytest\n\n\n@pytest.mark.parametrize('x', ('中文', 'a/b', 'c\\\\d', 'e f'))\ndef test_it(x):\n    assert x in ('中文', 'a/b')\n"
    (shop.code / names).write_text(text, encoding="utf-8")
    ids = [i for i in shop.test_ids(shop.code) if i.startswith(names + "::")]
    failed, _ = shop.test(ids, shop.code)
    assert len(ids) == 4 and sorted(failed) == sorted(i for i in ids if "c" in i.split("[")[1] or "e f" in i)


def test_when_most_tests_fail_anyway_nothing_is_proved(shop):
    for root in (shop.base, shop.code):
        (root / "tests" / "test_sick.py").write_text("import pytest\n\n\n@pytest.mark.parametrize('i', range(3))\ndef test_sick(i):\n    assert False\n")
    change(shop, 95)
    v = shop.check()
    assert not v.ok and "什么也证明不了" in v.text, v.text


def test_what_the_time_was_too_short_for_is_run_afterwards(shop, monkeypatch):
    """A busy PC: the tests were cut off after 400 s, and 167 that had passed or never run were reported as broken."""
    ids, rounds = [f"tests/test_a.py::test_{i}" for i in range(10)], []

    def pytest(*what, code, timeout):
        part = [w for w in what if "::" in w]
        rounds.append(len(part))
        lines = [f"code/tests/test_a.py::{w.partition('::')[2]} {'FAILED' if w.endswith('_1') else 'PASSED'}   [ 1%]" for w in part[:4]]
        return (124 if len(part) > 4 else int("FAILED" in "".join(lines))), "\n".join(lines) + "\n"

    monkeypatch.setattr(shop, "pytest", pytest)
    failed, out = shop.test(ids, shop.code, parts=1)
    assert failed == [ids[1]] and rounds == [10, 1, 5, 1] and "PASSED" not in out


def test_a_test_that_never_ends_has_failed_and_no_other(shop, monkeypatch):
    real, rounds = shop.pytest, []

    def endless(*what, code, timeout):  # what it says until it is stopped in the middle of test_b
        rounds.append([w[-1] for w in what if "::" in w])
        rc, out = real(*what, code=code)
        return (124, out[: out.index("test_long.py::test_b")]) if "b" in rounds[-1] else (rc, out)

    monkeypatch.setattr(shop, "pytest", endless)
    (shop.code / "tests" / "test_long.py").write_text("def test_a():\n    pass\n\n\ndef test_b():\n    pass\n\n\ndef test_c():\n    pass\n")
    failed, _ = shop.test([f"tests/test_long.py::test_{x}" for x in "abc"], shop.code, parts=1)
    assert failed == ["tests/test_long.py::test_b"] and rounds == [["a", "b", "c"], ["b"], ["c"]]


def test_what_the_engineer_is_judged_by_is_not_his_to_change(shop):
    for name in ("pal_llm/games.py", "games/toy/game.toml", "games/other/kit.py", "main.py"):
        p = shop.code / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("# mine\n")
        assert "不能改" in shop.check().text, name
        shutil.copy2(shop.base / name, p) if (shop.base / name).exists() else p.unlink()
    change(shop, 96)
    p = shop.code / EYES
    p.write_text("import subprocess\n" + p.read_text())
    assert "subprocess" in shop.check().text


def test_nothing_is_swapped_over_somebody_elses_change(shop):
    change(shop, 96)
    live = shop.project / EYES
    live.write_text("# better\n" + live.read_text())
    with pytest.raises(RuntimeError):
        shop.swap()
    assert live.read_text().startswith("# better")


def test_nothing_is_swapped_in_when_another_part_of_the_program_has_changed(shop):
    change(shop, 96)
    (shop.project / "pal_llm/games.py").write_text("# taken back meanwhile\n")
    with pytest.raises(RuntimeError):
        shop.swap()
    assert "96" not in (shop.project / EYES).read_text()


@pytest.mark.parametrize("shared", ["", "tests/test_more.py", "pal_llm/kit.py"])
def test_another_game_may_change_meanwhile_unless_the_change_is_for_all_games(shop, tmp_path, shared):
    other = shop.project / "games/other/kit.py"
    other.parent.mkdir()
    other.write_text("Kit = 1\n")
    shop = Workshop(shop.project, shop.runs, "toy", tmp_path / "second")
    change(shop, 96)
    if shared:
        (shop.code / shared).parent.mkdir(exist_ok=True)
        (shop.code / shared).write_text("# for everybody\n")
    other.write_text("Kit = 2\n")  # its own engineer has finished something
    if shared.startswith("pal_llm"):
        with pytest.raises(RuntimeError, match="games/other/kit.py"):
            shop.swap()
    else:
        assert set(shop.swap()) == {EYES, TEST, shared} - {""} and "96" in (shop.project / EYES).read_text()
    assert other.read_text() == "Kit = 2\n"


def test_more_tests_than_fit_into_one_command(shop):
    (shop.code / TEST).write_text("import pytest\n\n\n@pytest.mark.parametrize('n', [f'{\'x\' * 90}{i}' for i in range(400)])\ndef test_many(n):\n    assert not n.endswith('x7')\n")
    ids = [i for i in shop.test_ids(shop.code) if "test_many" in i]
    assert len(ids) == 400 and sum(len(f"{shop.code}/{i} ") for i in ids) > 32767
    failed, out = shop.test(ids, shop.code, parts=1)
    assert [i[-3:] for i in failed] == ["x7]"] and "WinError" not in out


def test_what_was_learned_about_the_game_goes_along_but_is_no_change(shop, tmp_path):
    known = shop.project / "looks" / "wheel.png"
    known.parent.mkdir()
    known.write_bytes(b"old")
    shop = Workshop(shop.project, shop.runs, "toy", tmp_path / "second")
    assert (shop.code / "looks/wheel.png").read_bytes() == b"old"
    change(shop, 95)
    (shop.code / "looks/wheel.png").write_bytes(b"from a script")
    known.write_bytes(b"new")  # learned by the player in the meantime
    assert "looks/wheel.png" not in shop.changed() and "looks/wheel.png" not in shop.swap()
    assert known.read_bytes() == b"new"


def test_health_counts_what_went_wrong(shop):
    with (next(shop.runs.iterdir()) / "steps.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"t": 41, "type": "resu')  # the program broke down while writing
    assert health(next(shop.runs.iterdir()), ("没走到",)) == {"actions": 40, "failed": 25.0, "broken": 0.0}


# --- the conversation --------------------------------------------------------
@pytest.fixture
def engineer(shop):
    return Engineer(Settings(), shop, [{"id": 1, "kind": "broken", "text": "看错了"}, {"id": 2, "kind": "wish", "text": "想要"}], say=lambda x: None)


def allowed(engineer, tool, **a) -> bool:
    import anyio

    out = anyio.run(engineer._stay_inside, {"tool_name": tool, "tool_input": a, "cwd": str(engineer.shop.dir)}, None, None)
    return out == {}


def test_the_engineer_runs_the_tests_of_other_games_only_when_asked_for_them(engineer):
    of_another_game(engineer.shop)
    said = engineer._tests({})
    assert said.startswith("2 项里 0 项没过。") and "别的游戏的 1 项没有跑" in said, said
    assert engineer._tests({"only": "test_other"}).startswith("1 项里 1 项没过。")


@pytest.mark.parametrize("passed, late, stopped", ((True, 1, False), (True, GRACE * 60 + 1, True), (False, 1, True), ("then changed", 1, True), (False, -9, False)))
def test_a_change_that_has_passed_is_not_lost_when_the_time_is_up(engineer, passed, late, stopped):
    import anyio
    from claude_agent_sdk import AssistantMessage, TextBlock

    class Client:
        interrupted = False

        async def receive_response(self):
            yield AssistantMessage(content=[TextBlock("过关了，来交代结果。")], model="x")

        async def interrupt(self):
            self.interrupted = True

    change(engineer.shop, 95)
    engineer.verdict, engineer.checked = Verdict(bool(passed), []), engineer.shop.diff()
    if passed == "then changed":
        change(engineer.shop, 96)
    client = Client()
    stop = anyio.run(engineer._follow, client, time.time() - late)
    assert bool(stop) == client.interrupted == stopped


def test_what_scripts_have_left_lying_about_goes_when_the_work_is_done(engineer, monkeypatch):
    class Client:
        def __init__(self, _): ...
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_): ...
        async def query(self, _):
            (engineer.shop.temp / "tmpabc" / "maps").mkdir(parents=True)
            (engineer.shop.temp / "samples.json").write_text("[]", encoding="utf-8")

    async def stopped(*_):
        return "time"

    monkeypatch.setattr(agents, "ClaudeSDKClient", Client)
    monkeypatch.setattr(engineer, "_follow", stopped)
    assert not agents.anyio.run(engineer.work)
    assert [p.name for p in engineer.shop.temp.iterdir()] == ["samples.json"]


def test_file_tools_stay_in_the_workshop(engineer, tmp_path):
    shop = engineer.shop
    assert allowed(engineer, "Read", file_path=str(shop.base / EYES)) and allowed(engineer, "Read", file_path="code/pal_llm/eyes.py")
    assert allowed(engineer, "Read", file_path=str(shop.runs / "20260101-000000/steps.jsonl")) and allowed(engineer, "Grep", pattern="C:.*x")
    assert allowed(engineer, "Edit", file_path=str(shop.code / EYES)) and allowed(engineer, "Write", file_path="scratch/a.py")
    for path in (shop.base / EYES, shop.runs / "20260101-000000/steps.jsonl", shop.project / EYES, shop.dir / "log.jsonl", shop.code / "../base/x.py"):
        assert not allowed(engineer, "Write", file_path=str(path)), path
    assert not allowed(engineer, "Read", file_path=str(tmp_path / "project/pal_llm/eyes.py")) and not allowed(engineer, "Read", file_path="../../x")
    assert not allowed(engineer, "Glob", pattern="../../**/*") and not allowed(engineer, "Glob", pattern="C:/Users/*")


def test_only_a_change_that_passed_as_it_is_can_be_handed_in(engineer):
    done = [{"id": 1, "done": True, "text": "好了", "cause": ""}, {"id": 2, "done": False, "text": "不改", "cause": ""}]
    assert "第 2 条" in engineer._finish({"answers": done[:1]})
    assert "没有改动" in engineer._finish({"answers": done})
    change(engineer.shop, 96)
    assert "还没有通过" in engineer._finish({"answers": done})
    engineer.verdict, engineer.checked = Verdict(True, []), engineer.shop.diff()
    change(engineer.shop, 97)  # after the check
    assert "还没有通过" in engineer._finish({"answers": done}) and not engineer.answers
    engineer.checked = engineer.shop.diff()
    assert "可以结束" in engineer._finish({"answers": done}) and set(engineer.answers) == {1, 2}


# --- play and repair at the same time -------------------------------------------
UP, FULL = "60 minutes are up", "plan usage reached 81% (limit set to 80%)"


class Trial:
    """Stretches of play that go as told, and an engineer with a change for every message."""

    def __init__(self, tmp_path, monkeypatch, *stretches, messages=1):
        self.stretches, self.path, self.patch = list(stretches), tmp_path, monkeypatch
        self.log: list[str] = []
        self.told: list[tuple] = []
        self.s = Settings()
        self.s.state_dir, self.s.runs_dir = tmp_path / "state", tmp_path / "runs"
        self.dir = tmp_path / "shop"
        for i in range(messages):
            self.problems().add("broken", f"看错了 {i}")
        for name in ("stretch", "work", "hand_over", "spoiled"):
            monkeypatch.setattr(seasons, name, getattr(self, name))

    def problems(self):
        return Problems(self.s.state_dir / "problems.jsonl")

    def stretch(self, project, runs, first, options):
        bad, why = self.stretches.pop(0)
        if self.job:
            self.job.wait(5)
        run = runs / f"r{len(self.stretches)}"
        run.mkdir(parents=True)
        lines = [{"t": 0, "type": "run", "tools": {"walk_to": "走"}}, *({"type": "call", "n": i, "t": i, "tool": "walk_to", "args": {}} for i in range(100))] + [{"type": "result", "n": i, "t": i, "tool": "walk_to", "result": "没做成" if i < bad else "好", "ok": i >= bad} for i in range(100)] + ([{"t": 99, "type": "stop", "why": why, "as_planned": why == UP}] if why else [])
        (run / "steps.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        self.log.append("play")
        return run

    job = None

    def work(self, s, project, problems, past=()):
        import threading

        self.job = threading.Event()
        self.job.set()
        self.told.append(([x["kind"] for x in problems], len(past)))
        return [x["id"] for x in problems], True

    def hand_over(self, ids, good, problems):
        for i in ids:
            problems.close(i, "done", "好了")
        self.log.append("swap")
        return self

    guilty = True

    def diff(self):
        return "-old\n+new"

    def spoiled(self, s, diff, before, after, failures):
        assert diff == "-old\n+new" and failures.count("没做成") == 30, failures
        assert (before, after) == ("walk_to 100 次（3 次没办成）", "walk_to 100 次（30 次没办成）")
        self.log.append("blame")
        return self.guilty, "因为"

    def back(self):
        self.log.append("back")
        return ["kit.py"]

    def go(self, grow=False):
        info = games.GameInfo("toy", "玩具", "Toy", grow=grow)
        self.patch.setattr(games, "load", lambda id: info)
        self.patch.setattr(games.GameInfo, "kit", lambda self: Kit)
        seasons.season(self.s, self.path, 1, 60)
        return " ".join(self.log)


@pytest.mark.parametrize(
    "stretches, messages, log, still_open",
    (
        ([(3, UP), (4, UP), (3, "asked to stop")], 1, "play swap play play", 0),  # all is well until somebody ends it
        ([(3, UP), (4, UP), (30, UP), (3, FULL)], 1, "play swap play play play swap", 0),  # bad luck later on is not blamed on the change, but looked into
        ([(3, UP), (30, UP), (3, FULL)], 1, "play swap play blame back play swap", 0),  # it made things worse: back, and the engineer hears of it
        ([(3, UP), (3, ""), (3, FULL)], 1, "play swap play back play swap", 0),  # it broke the program
        ([(3, ""), (3, UP)], 0, "play", 0),  # broken without any change: no use going on
        ([(3, FULL), (3, UP)], 0, "play", 0),  # the plan is used up
    ),
)
def test_a_season(tmp_path, monkeypatch, stretches, messages, log, still_open):
    t = Trial(tmp_path, monkeypatch, *stretches, messages=messages)
    assert t.go() == log
    assert len(t.problems().open()) == still_open


def test_a_new_tool_is_not_measured_by_what_the_old_ones_said(tmp_path):
    """A walk of so many steps took the place of holding a key, which never fails. It said honestly when a wall came first, and
    was taken from the player, who had used it all the time."""

    def run(name, tools, *results):
        (tmp_path / name).mkdir()
        lines = [{"t": 0, "type": "run", "tools": dict.fromkeys(tools, "")}]
        lines += [{"t": 1, "type": "result", "n": 1, "tool": k, "result": "", "ok": ok} for k, ok, n in results for _ in range(n)]
        (tmp_path / name / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return tmp_path / name

    old = run("old", ("hold", "press"), ("hold", True, 300), ("press", True, 100))
    walk = run("walk", ("hold", "press", "walk"), ("walk", False, 120), ("walk", True, 60), ("press", True, 100))
    press = run("press", ("hold", "press", "walk"), ("walk", True, 100), ("press", False, 20), ("press", True, 100))
    assert not seasons.worse(old, walk, ())
    assert seasons.worse(old, press, ())


def test_a_change_that_cannot_be_the_cause_stays(tmp_path, monkeypatch, capsys):
    """The last fight of 仙剑 came right after a change: the player opened list after list, and a good repair was taken back."""
    t = Trial(tmp_path, monkeypatch, (3, UP), (30, UP), (3, "asked to stop"))
    t.guilty = False
    assert t.go() == "play swap play blame play swap" and "不用退回：因为" in capsys.readouterr().out


@pytest.mark.parametrize(
    "reply, guilty, why",
    (
        ('好。{"take_back": false, "why": "只改了措辞"}', False, "只改了措辞"),
        ('{"take_back": true, "why": "第 3 件"}', True, "第 3 件"),
        ("说不好", True, "没能问清（AttributeError）"),
        ('{"why": "不知道"}', True, "没能问清（KeyError）"),
        (ConnectionError(), True, "没能问清（ConnectionError）"),
    ),
)
def test_who_is_to_blame(monkeypatch, reply, guilty, why):
    seen = []

    async def answer(s, role, parts, effort):
        seen.append(parts[0]["text"])
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(judges, "_reply", answer)
    assert judges.spoiled(Settings(), "+x = {1}", "walk 9 次", "walk 8 次", "[3] 没做成") == (guilty, why)
    assert all(x in seen[0] for x in ("+x = {1}", "换之前：walk 9 次", "换之后：walk 8 次", "[3] 没做成"))


def test_an_engineer_who_loses_the_connection_leaves_the_messages_open(tmp_path, monkeypatch):
    t = Trial(tmp_path, monkeypatch, (3, UP), (3, "asked to stop"))

    def gone(s, project, problems, past=()):
        raise ConnectionError

    monkeypatch.setattr(seasons, "work", gone)
    assert t.go() == "play play" and len(t.problems().open()) == 1


def test_a_season_starts_the_player_with_the_same_options(monkeypatch, tmp_path):
    """What `season` puts on the command line has to be understood by `run`."""
    from pal_llm import agent, cli

    s = Settings()
    s.state_dir, s.runs_dir = tmp_path / "state", tmp_path / "runs"
    monkeypatch.setattr(cli, "Settings", lambda **_: s)
    lines, seen = [], []
    monkeypatch.setattr(seasons.subprocess, "run", lambda cmd, **_: lines.append(cmd[2:]))
    monkeypatch.setattr(agent, "run", seen.append)
    cli.main(["--window", "Other Game", "season", "--hours", "1", "--minutes", "30", "--usage-stop", "0.5", "--effort", "high"])
    cli.main(lines[0])
    assert (seen[0].window_title, seen[0].max_minutes, seen[0].usage_stop, seen[0].effort) == ("Other Game", 30, 0.5, "high")


def played(tmp_path, monkeypatch):
    """A stretch that has just been played, and what Claude has kept of it in the user's home folder."""
    monkeypatch.setattr(records, "folder", lambda run: tmp_path / "home" / run.name)  # the real name is too long for Windows here
    runs = tmp_path / "runs" / "toy"

    def play(*_, **__):
        run = runs / "20260101-120000"
        run.mkdir(parents=True)
        (run / "steps.jsonl").write_text("{}\n", encoding="utf-8")
        left = records.folder(run)
        (left / "talk" / "tool-results").mkdir(parents=True)
        (left / "talk.jsonl").write_text("said", encoding="utf-8")
        (left / "talk" / "tool-results" / "1.png").write_bytes(b"seen")

    monkeypatch.setattr(seasons.subprocess, "run", play)
    return runs, records.folder(runs / "20260101-120000"), tmp_path / "workshop" / "records" / "toy" / "20260101-120000"


def refuse(*_, **__):
    raise OSError("not here")


@pytest.mark.parametrize("same_drive", (True, False))
def test_what_claude_keeps_of_a_stretch_does_not_stay_on_the_system_drive(tmp_path, monkeypatch, same_drive):
    runs, left, to = played(tmp_path, monkeypatch)
    if not same_drive:
        monkeypatch.setattr(Path, "rename", refuse)
    assert seasons.stretch(tmp_path, runs, [], []) == runs / "20260101-120000"
    assert (to / "talk.jsonl").read_text(encoding="utf-8") == "said" and (to / "talk" / "tool-results" / "1.png").read_bytes() == b"seen"
    assert not left.exists() and left.parent.exists()


def test_a_record_that_does_not_arrive_whole_stays_where_it_was(tmp_path, monkeypatch, capsys):
    runs, left, to = played(tmp_path, monkeypatch)
    monkeypatch.setattr(Path, "rename", refuse)
    real = shutil.copytree

    def torn(src, dst, *how, **more):
        real(src, dst, *how, **more)
        if (Path(dst) / "talk.jsonl").exists():
            (Path(dst) / "talk.jsonl").write_text("sa", encoding="utf-8")

    monkeypatch.setattr(records.shutil, "copytree", torn)
    assert seasons.stretch(tmp_path, runs, [], [])  # and the season goes on
    assert (left / "talk.jsonl").read_text(encoding="utf-8") == "said" and str(left) in capsys.readouterr().out
    monkeypatch.setattr(records.shutil, "copytree", real)
    assert records.move(runs / "20260101-120000", to)  # a later attempt mends the copy
    assert (to / "talk.jsonl").read_text(encoding="utf-8") == "said" and not left.exists()


def test_a_stretch_without_a_record_of_claude(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "home"))
    left = records.folder(tmp_path / "玩 1_a")
    assert left.parent == tmp_path / "home" / "projects" and left.name.endswith("---1-a") and left.name.replace("-", "").isalnum()
    assert not records.move(tmp_path / "run", tmp_path / "to") and not (tmp_path / "to").exists()


def test_a_temporary_folder_goes_with_the_script(shop):
    rc, out = script(shop, "from lab import temporary\nd = temporary(); (d / 'maps').mkdir(); (d / 'maps' / '1.png').write_bytes(b'x'); print('FOLDER', d)")
    folder = Path(next(line.split(" ", 1)[1] for line in out.splitlines() if line.startswith("FOLDER")))
    assert rc == 0 and folder.is_relative_to(shop.temp) and not folder.exists(), out


def test_what_the_player_does_not_complain_about_is_looked_into(tmp_path, monkeypatch):
    t = Trial(tmp_path, monkeypatch, (3, UP), (9, UP), (2, UP), (2, "asked to stop"), messages=0)
    assert t.go() == "play play play swap play" and t.told == [(["check"], 0)]
    item = t.problems().items[0]
    assert "9 个动作" in item["text"] and "没做成" in item["text"] and item["run"] == "r2"


def test_one_error_of_the_program_itself_is_enough(tmp_path):
    """A shortcut broke down once in every stretch, and the engineer never heard of it."""
    call = {"t": 1, "type": "call", "n": 1, "tool": "run_shortcut", "args": {"why": "存档"}}
    result = {"t": 2, "type": "result", "n": 1, "tool": "run_shortcut"}
    for more, heard in (({"error": "TypeError: '<'"}, True), ({"result": "没有存成。", "ok": False}, False), ({"result": "好了"}, False)):
        (tmp_path / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (call, {**result, **more})))
        text = seasons.what_failed(tmp_path, ())
        assert bool(text) == heard and ("TypeError" in text and "1 个是程序自己出错" in text) == heard, text


def test_an_error_of_the_program_is_heard_of_beside_other_messages(tmp_path, monkeypatch):
    """A walk broke down in a stretch in which the engineer was at work on something else: nobody was told."""
    t = Trial(tmp_path, monkeypatch, (0, UP), (0, UP), (0, UP), (0, "asked to stop"))
    play, more = t.stretch, iter(("KeyError: (2, -36)", "KeyError: (5, 7)", None, None))

    def stretch(*a):
        run = play(*a)
        if error := next(more):
            with (run / "steps.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "result", "n": 7, "t": 7, "tool": "walk_to", "error": error}) + "\n")
            t.problems().add("wish", "别的事")
        return run

    monkeypatch.setattr(seasons, "stretch", stretch)
    t.go()
    checks = [x for x in t.problems().items if x["kind"] == "check"]
    assert [x["run"] for x in checks] == ["r3"], "the second is like the one the engineer has on the desk"
    assert "1 个动作是程序自己出错" in checks[0]["text"] and "[7] t=7 walk_to" in checks[0]["text"] and "KeyError: (2, -36)" in checks[0]["text"]
    assert not t.problems().open()


def test_in_a_new_game_the_engineer_is_asked_what_to_build(tmp_path, monkeypatch):
    t = Trial(tmp_path, monkeypatch, (0, UP), (0, UP), (0, UP), (0, UP), (0, UP), (0, FULL), messages=0)
    closed = []

    def hand_over(ids, good, problems):
        for i in ids:
            closed.append(problems.items[i - 1]["text"])
            problems.close(i, "done" if len(closed) == 1 else "declined", "好了")
        t.log.append("swap")
        return t if len(closed) == 1 else None

    monkeypatch.setattr(seasons, "hand_over", hand_over)
    t.go(grow=True)
    assert [k for k, _ in t.told] == [["build"], ["build"], ["build"]] or [k for k, _ in t.told] == [["build"], ["build"]]
    assert "walk_to：100 次" in closed[0], "it is told where the actions go"
    assert len(t.told) < 5, "no more questions for a while after it has said that nothing is needed"


def test_a_look_at_what_failed_and_the_question_for_a_tool_take_turns(tmp_path, monkeypatch):
    """逸剑's steps towards somebody failed 30 times in every stretch: for 12 hours no tool was asked for."""
    t = Trial(tmp_path, monkeypatch, *[(30, UP)] * 7, (30, FULL), messages=0)
    monkeypatch.setattr(seasons, "worse", lambda *_: False)
    t.go(grow=True)
    asked = [k for (k,), _ in t.told]
    assert asked[:4] == ["check", "build", "check", "build"], asked


def test_what_the_engineer_leaves_behind(tmp_path, engineer):
    p = Problems(tmp_path / "problems.jsonl")
    p.add("broken", "看错了")
    p.add("check", "例行", by="season")
    engineer.list = p.open()
    change(engineer.shop, 96)
    engineer.verdict, engineer.checked = Verdict(True, []), engineer.shop.diff()
    answers = [{"id": 1, "done": True, "text": "好了", "cause": "太暗"}, {"id": 2, "done": False, "text": "没有毛病", "cause": ""}]
    engineer._finish({"answers": answers, "noticed": [{"text": "存档失败", "run": "r", "t": 5, "n": 1}]})
    assert hand_over(engineer, True, p) is engineer.shop
    p = Problems(tmp_path / "problems.jsonl")
    assert [(x["text"], x["by"]) for x in p.open()] == [("存档失败", "engineer")]  # somebody will take it up
    assert p.closed()[0]["cause"] == "太暗"
    assert "好了" in p.news() and "没有毛病" not in p.news()  # the player did not ask about that


def test_the_next_attempt_goes_on_from_an_unfinished_one(tmp_path, engineer):
    p = Problems(tmp_path / "problems.jsonl")
    p.add("broken", "看错了")
    p.add("broken", "别的")
    engineer.list = p.open()[:1]
    change(engineer.shop, 96)
    (engineer.shop.scratch / "measure.py").write_text("print(1)")
    engineer._write("say", text="原因是灰得太暗")
    engineer.log.flush()
    hand_over(engineer, False, p)
    new = Workshop(engineer.shop.project, engineer.shop.runs, "toy", engineer.shop.dir.parent / "next")
    assert _begun(new, p.open()[1:]) == "" and not list(new.scratch.iterdir())  # somebody else's message
    assert "原因是灰得太暗" in _begun(new, p.open())
    assert (new.scratch / "measure.py").exists() and "< 96" in (new.scratch / "unfinished.diff").read_text(encoding="utf-8")
    assert not new.changed()


def test_what_an_engineer_leaves_for_the_next_one_comes_along(tmp_path, engineer):
    """A finished tool that could not get through the gate was written a second time: the next one could not see it."""
    p = Problems(tmp_path / "problems.jsonl")
    p.add("build", "做个工具")
    engineer.list = p.open()
    (engineer.shop.scratch / "tool" / "tests").mkdir(parents=True)
    (engineer.shop.scratch / "tool" / "kit.py").write_text("mine")
    engineer.answers = {1: {"done": False, "text": "关卡过不了", "cause": ""}}
    engineer.noticed = [{"text": "关卡坏了", "run": "", "t": 0, "n": 0}]
    engineer.log.flush()
    hand_over(engineer, False, p)
    new = Workshop(engineer.shop.project, engineer.shop.runs, "toy", engineer.shop.dir.parent / "next")
    assert "第 2 条是以前的工程师留的" in _begun(new, p.open())
    assert (new.scratch / f"from_{engineer.shop.dir.name}" / "tool" / "kit.py").read_text() == "mine"


def test_a_message_nobody_can_deal_with_is_given_up(tmp_path, engineer):
    p = Problems(tmp_path / "problems.jsonl")
    p.add("wish", "想要")
    engineer.list = p.open()
    for left in (1, 1, 0):
        hand_over(engineer, False, p)
        assert len(p.open()) == left
    assert "试了 3 次" in p.news()


# --- a game that is still new ---------------------------------------------------------
KIT = """
from .eyes import dark


class Kit:
    facts = {'dark': '暗吗？', 'bright': '亮吗？'}

    @classmethod
    def see(cls, f):
        return {'dark': dark(f), 'bright': bool(f.mean() > LIMIT)}
"""


def eyes(limit):
    """Somebody else, who calls a picture bright from this limit on."""
    return lambda questions, pictures: [{"dark": bool(p.mean() < 100), "bright": bool(p.mean() > limit)} for p in pictures]


@pytest.mark.parametrize("limit, ok", ((150, True), (60, False)))
def test_whatever_is_newly_recognised_is_checked_by_somebody_else(shop, limit, ok):
    (shop.code / "games/toy/kit.py").write_text(KIT.replace("LIMIT", "150"), encoding="utf-8")
    (shop.code / TEST).write_text(PROGRAM[TEST] + "\n\ndef test_bright():\n    from games.toy.kit import Kit\n\n    assert Kit.see(np.full((2, 2), 200.0))['bright']\n")
    assert "还没有人核对" in shop.check().text
    v = shop.check(eyes(limit))
    assert v.ok is ok and "bright：和另一双眼睛核对了" in v.text, v.text
    assert ok or v.picture and "别人看是 True" in v.text


def test_a_large_change_of_opinion_needs_somebody_who_agrees(shop):
    change(shop, 30)
    (shop.code / TEST).write_text(PROGRAM[TEST] + "\n\ndef test_grey():\n    assert not dark(np.full((2, 2), 40.0))\n")
    assert not shop.check(eyes(0)).ok
    v = shop.check(lambda questions, pictures: [{"dark": bool(p.mean() < 30)} for p in pictures])
    assert v.ok, v.text


def test_the_manual_alone_needs_no_tests(shop):
    (shop.code / "games/toy/manual.md").write_text("先看画面。\n", encoding="utf-8")
    assert shop.check().ok and shop.swap() == ["games/toy/manual.md"]


def test_a_test_of_a_growing_kit_may_be_outdated(shop):
    (shop.code / EYES).write_text("def dark(f):\n    return bool(0 < f.mean() < 95)\n")
    (shop.code / TEST).write_text("import numpy as np\nfrom games.toy.eyes import dark\n\n\ndef test_nothing_at_all():\n    assert not dark(np.zeros((2, 2)))\n")
    assert "原有的测试有 1 项" in shop.check().text
    v = shop.check(lambda questions, pictures: [{"dark": bool(0 < p.mean() < 95)} for p in pictures], (f"{TEST}::test_black",))
    assert v.ok and "不再适用" in v.text, v.text
    assert "最多写三项" in shop.check(None, ("tests/test_all.py::test_there_is_a_game",)).text


def test_recorded_pictures_for_tests(shop):
    rc, out = script(shop, "from lab import *\nprint(keep(frame(runs()[0], 10.5), 'grey'))")
    assert rc == 0 and (shop.code / "games/toy/samples/grey.png").exists(), out
    (shop.code / "games/toy/tests/conftest.py").write_text("from common import *\n")
    (shop.code / TEST).write_text(PROGRAM[TEST] + "\n\ndef test_grey(sample):\n    assert sample('grey').mean() == 50\n\n\ndef test_none(sample):\n    sample('none')\n")
    ids = shop.test_ids(shop.code)
    assert f"{TEST}::test_grey" in ids and shop.test(ids, shop.code)[0] == []


def test_where_the_actions_go(shop, monkeypatch):
    monkeypatch.setattr(lab, "RUNS", shop.runs)
    run = shop.runs / "20260102-000000"
    run.mkdir()
    lines, n = [], 0
    for _ in range(6):
        for tool, args in (("press_keys", {"keys": ["e"]}), ("press_keys", {"keys": ["space"]}), ("click", {"x": n, "y": 3})):
            n += 1
            lines += [{"t": n, "type": "call", "n": n, "tool": tool, "args": {"why": str(n), **args}}, {"t": n, "type": "result", "n": n, "tool": tool, "ok": tool != "click" or n > 5, "seconds": 2}]
    (run / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    text = lab.usage(run.name)
    assert "press_keys：12 次" in text and "click：6 次，共 12 秒，没办成 1 次" in text
    assert "一再重复" in text and text.count("click") >= 2
