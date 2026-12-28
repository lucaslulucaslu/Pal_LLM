"""A game in English: nothing Chinese may reach the player, because all of it is in the recording."""

import json
import re

import anyio
import pytest
from fake_window import FakeWindow

from pal_llm import games, language, minds, prompts
from pal_llm.journal import Journal, Notes
from pal_llm.kit import Kit
from pal_llm.problems import Problems
from pal_llm.recorder import RunLog
from pal_llm.shortcuts import Shortcuts
from pal_llm.tools import Toolbox

CHINESE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def english(*texts) -> None:
    for t in texts:
        assert not (found := CHINESE.search(t)), t[max(0, found.start() - 40) : found.start() + 40]


@pytest.fixture
def game(tmp_path, monkeypatch):
    monkeypatch.setattr(games, "FOLDER", tmp_path / "games")
    return games.create("some_game", "Some Game", "Some Window", language="en")


@pytest.fixture
def box(game, tmp_path, monkeypatch):
    language.use("en")
    monkeypatch.setattr("pal_llm.tools.create_sdk_mcp_server", lambda name, version, tools: {t.name: t for t in tools})
    b = Toolbox(Kit(FakeWindow(), game), Journal(tmp_path / "j.json"), RunLog(tmp_path / "runs"), 200, Shortcuts(tmp_path / "s.json"), Problems(tmp_path / "p.jsonl"))
    b.game = b.server()
    return b


def use(box, tool, **args) -> str:
    r = anyio.run(box.game[tool].handler, {"why": "Trying it", **args})
    said = " ".join(c["text"] for c in r["content"] if c["type"] == "text")
    english(said)
    return said


def test_a_new_game_in_english(game):
    assert game.language == "en" and game.goal == "finish the game" and games.load("some_game") == game
    language.use("en")
    english(prompts.system_prompt(game), game.manual, (game.folder / "tests" / "conftest.py").read_text(encoding="utf-8"))
    assert "\\" not in prompts.system_prompt(game)
    assert "Everything in English" in prompts.system_prompt(game) and "Some Game" in prompts.system_prompt(game)


def test_chinese_is_what_a_game_is_played_in_otherwise(tmp_path, monkeypatch):
    monkeypatch.setattr(games, "FOLDER", tmp_path)
    info = games.create("other", "某游戏", "Other")
    assert info.language == "zh" and info.goal == "通关" and "language" not in (info.folder / "game.toml").read_text(encoding="utf-8")
    assert "全程用中文" in prompts.system_prompt(info)


def test_an_unknown_language_is_refused(game):
    with pytest.raises(SystemExit):
        games.create("third", "x", "x", language="fr")
    toml = game.folder / "game.toml"
    toml.write_text(toml.read_text(encoding="utf-8").replace('"en"', '"fr"'), encoding="utf-8")
    with pytest.raises(SystemExit):
        games.load("some_game")


def test_every_prompt_has_an_english_text_with_the_same_blanks():
    texts = [v for m in (prompts, minds) for v in vars(m).values() if isinstance(v, language.Both)]
    assert len(texts) >= 18
    for t in texts:
        english(t.en)
        assert CHINESE.search(t) or t.startswith("{handover}")
        assert set(re.findall(r"\{\w*[:.\w]*\}", t)) == set(re.findall(r"\{\w*[:.\w]*\}", t.en))


def test_what_the_tools_say_about_themselves(box):
    english(*(t.description + json.dumps(t.input_schema, ensure_ascii=False) for t in box.game.values()))
    english(*box.labels().values(), *box.journal.titles().values(), box.journal.render(), box.journal.sizes(), box.recent_actions())
    assert box.journal.titles()["quest"] == "Quests"


def test_what_the_tools_report(box):
    assert "has not changed" in use(box, "press_keys", keys=["x"])
    assert "% of the picture changed" in use(box, "press_keys", keys=["e"])
    use(box, "press_keys", keys=["e", "space", "space"], each_picture=True)
    assert "no key called nokey" in use(box, "press_keys", keys=["nokey"])
    use(box, "hold_keys", keys=["d"], seconds=1)
    use(box, "hold_keys", keys=["nokey"], seconds=1)
    use(box, "point", x=580, y=30)
    use(box, "click", x=580, y=30)
    use(box, "drag", x=10, y=10, to_x=50, to_y=50)
    use(box, "scroll", x=100, y=100, notches=500)
    use(box, "type_text", text="Tav")
    use(box, "wait", seconds=1)
    use(box, "zoom", x=0, y=0, to_x=100, to_y=100)
    use(box, "zoom", x=0, y=0, to_x=1, to_y=1)
    for tool in ("point", "click"):
        assert "outside the picture" in use(box, tool, x=5000, y=0)
    use(box, "drag", x=5000, y=0, to_x=0, to_y=0)
    use(box, "scroll", x=5000, y=0, notches=1)
    use(box, "look")
    use(box, "tell_engineer", kind="wish", text="A map")
    use(box, "goal_reached", seen="Credits")
    assert "limit" in use(box, "look")


def test_shortcuts(box):
    step = {"tool": "press_keys", "args": {"keys": ["{key}"]}}
    assert "to be filled in when used: key" in use(box, "make_shortcut", name="open", what="Opens the box.", steps=[step])
    use(box, "make_shortcut", name="open", what="Opens the box.", steps=[step, {"tool": "press_keys", "args": {"keys": ["space"]}}])
    for bad in ([], [step] * 13, [{"tool": "look", "args": {}}], [{**step, "then": "fight"}]):
        assert "Not made" in use(box, "make_shortcut", name="bad", what="", steps=bad)
    assert "still to be filled in: key" in use(box, "run_shortcut", name="open")
    assert '"open" is done' in use(box, "run_shortcut", name="open", values={"key": "e"})
    assert "stopped at" in use(box, "run_shortcut", name="open", values={"key": "x"}, times=3)
    use(box, "make_shortcut", name="hit", what="Clicks.", steps=[{"tool": "click", "args": {"x": "{x}", "y": 1}}])
    assert "has to be a number" in use(box, "run_shortcut", name="hit", values={"x": "left"})
    use(box, "run_shortcut", name="nothing")
    english(box.shortcuts.render())
    use(box, "drop_shortcut", name="open")
    use(box, "drop_shortcut", name="open")


def test_the_journal(box):
    old = Notes(box.journal)
    use(box, "write_journal", section="places", text="Inn: east\nPort: south")
    use(box, "edit_journal", section="places", changes=[{"old": "Inn: east", "new": "Inn: closed"}, {"old": "Bank", "new": ""}, {"old": "o", "new": "x"}])
    said = old.write("places", "All new")
    assert "Not written" in said and "New: Inn: closed" in said
    english(said, box.journal.render())


def test_nothing_new_for_a_long_time(box):
    box.kit.news = lambda r: False
    box._news, box.actions = 0, 25
    said = box._hint(None)
    assert "In the last 25 actions nothing new has come on screen." in said
    box.actions = 50
    box._hint(None)
    english(said, box.think_first)
    assert "50 actions" in box.think_first


def test_the_engineer_answers_in_english(tmp_path, game):
    from engineer.agent import system_prompt

    language.use("en")
    p = Problems(tmp_path / "p.jsonl")
    n = p.add("broken", "The map is wrong")
    p.tried([n], 1)
    p.items[0]["told"] = False
    english(p.news())
    assert "这个游戏用英文" in system_prompt(game) and "games/some_game/" in system_prompt(game)
    assert "这个游戏用英文" not in system_prompt(games.GameInfo("x", "某游戏", "x"))
