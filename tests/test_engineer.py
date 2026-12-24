"""The engineer's workshop: what its scripts may do, and what a change has to pass. On a tiny program of its own."""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from engineer import job, lab
from engineer import season as seasons
from engineer.agent import Engineer, _begun, hand_over
from engineer.cage import _inside
from engineer.job import Verdict, Workshop, health
from pal_llm.config import Settings
from pal_llm.problems import Problems

PROGRAM = {
    "pal_llm/__init__.py": "",
    "pal_llm/probes.py": "from .eyes import dark\n\n\ndef look(f):\n    return {'dark': dark(f)}\n",
    "pal_llm/eyes.py": "def dark(f):\n    return bool(f.mean() < 100)\n",
    "tests/test_eyes.py": "import numpy as np\nfrom pal_llm.eyes import dark\n\n\ndef test_black():\n    assert dark(np.zeros((2, 2)))\n",
}


@pytest.fixture
def shop(tmp_path):
    for name, text in PROGRAM.items():
        p = tmp_path / "project" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    run = tmp_path / "runs" / "20260101-000000"
    run.mkdir(parents=True)
    record(run)
    return Workshop(tmp_path / "project", tmp_path / "runs")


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
    (shop.code / "pal_llm/eyes.py").write_text("def dark(f):\n    return 'mine'\n")
    rc, out = script(shop, "from lab import *\nfrom pal_llm.eyes import dark\nr = runs()[0]\nprint(len(events(r)), frame(r, 10.5).mean(), dark(0))\nprint([t for t, _ in frames(r, 3, 6)])")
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


def test_a_folder_with_a_similar_name_is_outside(tmp_path):
    root = [str(tmp_path / "shop").lower()]
    assert _inside(tmp_path / "shop" / "a", root) and not _inside(tmp_path / "shop2" / "a", root)


def change(shop, limit, test="def test_grey():\n    assert not dark(np.full((2, 2), 97.0))\n"):
    (shop.code / "pal_llm/eyes.py").write_text(f"def dark(f):\n    return bool(f.mean() < {limit})\n")
    (shop.code / "tests/test_eyes.py").write_text(PROGRAM["tests/test_eyes.py"] + "\n\n" + test)


def test_a_good_change_passes_is_swapped_in_and_can_be_taken_back(shop):
    change(shop, 95)
    v = shop.check()
    assert v.ok and "test_grey" in v.text and "1 张看法变了" in v.text and v.picture, v.text
    live = shop.project / "pal_llm/eyes.py"
    assert shop.swap() == ["pal_llm/eyes.py", "tests/test_eyes.py"] and "< 95" in live.read_text()
    shop.back()
    assert live.read_text() == PROGRAM["pal_llm/eyes.py"]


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


def test_names_of_tests_may_hold_anything(shop):
    text = "import pytest\n\n\n@pytest.mark.parametrize('x', ('中文', 'a/b', 'c\\\\d', 'e f'))\ndef test_it(x):\n    assert x in ('中文', 'a/b')\n"
    (shop.code / "tests/test_names.py").write_text(text, encoding="utf-8")
    ids = [i for i in shop.test_ids(shop.code / "tests") if i.startswith("test_names.py::")]
    failed, _ = shop.test(ids, shop.code / "tests")
    assert len(ids) == 4 and sorted(failed) == sorted(i for i in ids if "c" in i.split("[")[1] or "e f" in i)


def test_what_the_engineer_is_judged_by_is_not_his_to_change(shop):
    (shop.code / "pal_llm/probes.py").write_text("def look(f):\n    return {}\n")
    assert "不能改" in shop.check().text
    shutil.copy2(shop.base / "pal_llm/probes.py", shop.code / "pal_llm/probes.py")
    change(shop, 96)
    p = shop.code / "pal_llm/eyes.py"
    p.write_text("import subprocess\n" + p.read_text())
    assert "subprocess" in shop.check().text


def test_nothing_is_swapped_over_somebody_elses_change(shop):
    change(shop, 96)
    live = shop.project / "pal_llm/eyes.py"
    live.write_text("# better\n" + live.read_text())
    with pytest.raises(RuntimeError):
        shop.swap()
    assert live.read_text().startswith("# better")


def test_nothing_is_swapped_in_when_another_part_of_the_program_has_changed(shop):
    change(shop, 96)
    (shop.project / "pal_llm/probes.py").write_text("# taken back meanwhile\n")
    with pytest.raises(RuntimeError):
        shop.swap()
    assert "96" not in (shop.project / "pal_llm/eyes.py").read_text()


def test_what_was_learned_about_the_game_goes_along_but_is_no_change(shop, tmp_path):
    known = shop.project / "looks" / "wheel.png"
    known.parent.mkdir()
    known.write_bytes(b"old")
    shop = Workshop(shop.project, shop.runs, tmp_path / "second")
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


def test_file_tools_stay_in_the_workshop(engineer, tmp_path):
    shop = engineer.shop
    assert allowed(engineer, "Read", file_path=str(shop.base / "pal_llm/eyes.py")) and allowed(engineer, "Read", file_path="code/pal_llm/eyes.py")
    assert allowed(engineer, "Read", file_path=str(shop.runs / "20260101-000000/steps.jsonl")) and allowed(engineer, "Grep", pattern="C:.*x")
    assert allowed(engineer, "Edit", file_path=str(shop.code / "pal_llm/eyes.py")) and allowed(engineer, "Write", file_path="scratch/a.py")
    for path in (shop.base / "pal_llm/eyes.py", shop.runs / "20260101-000000/steps.jsonl", shop.project / "pal_llm/eyes.py", shop.dir / "log.jsonl", shop.code / "../base/x.py"):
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
        self.stretches, self.path = list(stretches), tmp_path
        self.log: list[str] = []
        self.told: list[tuple] = []
        self.s = Settings()
        self.s.state_dir, self.s.runs_dir = tmp_path / "state", tmp_path / "runs"
        self.dir = tmp_path / "shop"
        for i in range(messages):
            self.problems().add("broken", f"看错了 {i}")
        for name in ("stretch", "work", "hand_over"):
            monkeypatch.setattr(seasons, name, getattr(self, name))

    def problems(self):
        return Problems(self.s.state_dir / "problems.jsonl")

    def stretch(self, project, runs, first, options):
        bad, why = self.stretches.pop(0)
        if self.job:
            self.job.wait(5)
        run = runs / f"r{len(self.stretches)}"
        run.mkdir(parents=True)
        lines = [{"type": "result", "n": i, "t": i, "tool": "walk_to", "result": "没走到" if i < bad else "ok"} for i in range(100)] + ([{"type": "stop", "why": why, "as_planned": why == UP}] if why else [])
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

    def back(self):
        self.log.append("back")
        return ["pal_llm/eyes.py"]

    def go(self):
        seasons.season(self.s, self.path, 1, 60)
        return " ".join(self.log)


@pytest.mark.parametrize(
    "stretches, messages, log, still_open",
    (
        ([(3, UP), (4, UP), (3, "asked to stop")], 1, "play swap play play", 0),  # all is well until somebody ends it
        ([(3, UP), (4, UP), (30, UP), (3, FULL)], 1, "play swap play play play swap", 0),  # bad luck later on is not blamed on the change, but looked into
        ([(3, UP), (30, UP), (3, FULL)], 1, "play swap play back play swap", 0),  # it made things worse: back, and the engineer hears of it
        ([(3, UP), (3, ""), (3, FULL)], 1, "play swap play back play swap", 0),  # it broke the program
        ([(3, ""), (3, UP)], 0, "play", 0),  # broken without any change: no use going on
        ([(3, FULL), (3, UP)], 0, "play", 0),  # the plan is used up
    ),
)
def test_a_season(tmp_path, monkeypatch, stretches, messages, log, still_open):
    t = Trial(tmp_path, monkeypatch, *stretches, messages=messages)
    assert t.go() == log
    assert len(t.problems().open()) == still_open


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
    monkeypatch.setattr(cli, "Settings", lambda: s)
    lines, seen = [], []
    monkeypatch.setattr(seasons.subprocess, "run", lambda cmd, **_: lines.append(cmd[2:]))
    monkeypatch.setattr(agent, "run", seen.append)
    cli.main(["--window", "Other Game", "season", "--hours", "1", "--minutes", "30", "--usage-stop", "0.5", "--effort", "high"])
    cli.main(lines[0])
    assert (seen[0].window_title, seen[0].max_minutes, seen[0].usage_stop, seen[0].effort) == ("Other Game", 30, 0.5, "high")


def test_what_the_player_does_not_complain_about_is_looked_into(tmp_path, monkeypatch):
    t = Trial(tmp_path, monkeypatch, (3, UP), (9, UP), (2, UP), (2, "asked to stop"), messages=0)
    assert t.go() == "play play play swap play" and t.told == [(["check"], 0)]
    item = t.problems().items[0]
    assert "9 个动作" in item["text"] and "没走到" in item["text"] and item["run"] == "r2"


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
    new = Workshop(engineer.shop.project, engineer.shop.runs, engineer.shop.dir.parent / "next")
    assert _begun(new, p.open()[1:]) == "" and not list(new.scratch.iterdir())  # somebody else's message
    assert "原因是灰得太暗" in _begun(new, p.open())
    assert (new.scratch / "measure.py").exists() and "< 96" in (new.scratch / "unfinished.diff").read_text(encoding="utf-8")
    assert not new.changed()


def test_a_message_nobody_can_deal_with_is_given_up(tmp_path, engineer):
    p = Problems(tmp_path / "problems.jsonl")
    p.add("wish", "想要")
    engineer.list = p.open()
    for left in (1, 1, 0):
        hand_over(engineer, False, p)
        assert len(p.open()) == left
    assert "试了 3 次" in p.news()
