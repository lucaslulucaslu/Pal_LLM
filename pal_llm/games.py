"""The games this program can play: one folder each in games/, with

    game.toml    what a person has to say about it: its name, the goal, the title of its window
    kit.py       what the program can do in it, a class Kit made from pal_llm.kit.Kit; looked after by the engineer
    manual.md    the part of the player's instructions about this game's screen and tools; the engineer keeps it up to date
    playing.md   only where the usual words on how to go about a game (prompts.PLAYING) do not fit, as in a contest
    tests/       tests for the kit

A new game starts with a kit that only sees, presses keys and moves the mouse, see `create`."""

from __future__ import annotations

import importlib
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from .config import PROJECT_ROOT
from .language import LANGUAGES

FOLDER = PROJECT_ROOT / "games"
GOAL = {"zh": "通关", "en": "finish the game"}


@dataclass(frozen=True)
class GameInfo:
    id: str  # its folder in games/, also in state/, runs/ and workshop/
    name: str  # as the player calls it
    window: str  # how the title of its window begins
    goal: str = GOAL["zh"]
    language: str = "zh"  # what the player reads and writes in, see language.py
    about: str = ""  # one sentence more for the player, such as which version it is
    start: str = ""  # how to begin a new game, if there is anything to be careful about
    input: str = "background"  # how keys and mouse reach it, see controls.METHODS
    grow: bool = True  # the engineer looks for tools to build even when nobody has asked for one
    engineer: bool = True  # is there one to whom the player can turn? False: everybody has to make do with the same tools
    film: int = 0  # height of the recorded video, such as 1080; 0: the frames as the player gets them
    sign: bool = False  # a small sign over the game while the player thinks and the game is held; not in the recording, see sign.py
    aloud: bool = False  # record its sound as loud as it is played: for a game that does not wholly obey its slider in the volume mixer, see sound.py
    saves: str = ""  # folder with its saved games, only for a copy before a run; %NAME% stands for environment variables

    @property
    def folder(self) -> Path:
        return FOLDER / self.id

    @property
    def manual(self) -> str:
        return (self.folder / "manual.md").read_text(encoding="utf-8").strip()

    @property
    def playing(self) -> str:
        path = self.folder / "playing.md"
        return path.read_text(encoding="utf-8").replace("\\\n", "") if path.exists() else ""

    def kit(self) -> type:
        return importlib.import_module(f"games.{self.id}.kit").Kit


def known() -> list[str]:
    return sorted(p.parent.name for p in FOLDER.glob("*/game.toml"))


def load(id: str) -> GameInfo:
    path = FOLDER / id / "game.toml"
    if not path.exists():
        raise SystemExit(f"没有叫 {id} 的游戏。现有：{'、'.join(known()) or '无'}。新游戏先用 pal-llm new 登记。")
    said = tomllib.loads(path.read_text(encoding="utf-8"))
    if strange := set(said) - {f.name for f in fields(GameInfo)}:
        raise SystemExit(f"{path} 里有不认识的项：{'、'.join(sorted(strange))}")
    if (language := said.get("language", "zh")) not in LANGUAGES:
        raise SystemExit(f"{path} 里的 language 只能是 {' 或 '.join(LANGUAGES)}，现在是“{language}”。")
    return GameInfo(**{"goal": GOAL[language], **said, "id": id})


KIT = '''\
"""What the program knows about this game. It starts with nothing: see pal_llm/kit.py for what can be made better here."""

from __future__ import annotations

from pal_llm import kit


class Kit(kit.Kit):
    pass
'''

CONFTEST = "from common import *  # noqa: F403\n"
CONFTEST_EN = """\
import pytest
from common import *  # noqa: F403

from pal_llm import language


@pytest.fixture(autouse=True)
def in_english(own_turn):
    \"\"\"The general tools report in the language of the game.\"\"\"
    language.use("en")
    yield
    language.use("zh")
"""

MANUAL = """\
# 画面
- 你看到的画面带淡淡的像素标尺，位置用画面里的 (x, y) 表示。看不清的小字和图标用 zoom 放大。
- 你思考时整个游戏都是暂停的：人、怪物和动画只在你行动时才动。画面停在半途就用 wait 让它接着走。

# 行动
- 程序还不认识这个游戏，只会按键、动鼠标和等待。哪个键、点哪里会发生什么，要你自己弄清楚：\
留意画面上的提示，找一找设置里的按键说明，再一样一样试。弄清一样就记进笔记本的 controls。
- 每个动作都会告诉你画面变了多少。没有变化，就是游戏没理会它。
- 点一下和按住是两回事：press_keys 按一下就松开，hold_keys 一直按着，走路多半要按住。
- 一次可以依次按好几个键，each_picture 会把每一步的画面都留给你看，翻长对话时能省很多步。
"""

MANUAL_EN = """\
# The picture
- The picture you see has faint pixel rulers; places are given as (x, y) in the picture. Use zoom to read small text and icons.
- The whole game is paused while you think: people, monsters and animations only move while you act. If the picture stopped halfway, let it go on with wait.

# Acting
- The program does not know this game yet. It can only press keys, move the mouse and wait. What each key and click does is for you to find out: \
watch for hints on the screen, look for the list of keys in the settings, then try one after the other. Write each thing you find out into the journal, under controls.
- Every action tells you how much of the picture has changed. No change means that the game took no notice.
- A tap and a hold are two things: press_keys lets go at once, hold_keys keeps the key down. Walking mostly needs a hold.
- You can press several keys in one go, and with each_picture you see the picture after every one of them, which saves many steps in long dialogues.
"""


def create(id: str, name: str, window: str, goal: str = "", start: str = "", input: str = "background", language: str = "zh") -> GameInfo:
    """A folder for a game the program has never seen."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", id):
        raise SystemExit("代号只能用小写字母、数字和下划线，并以字母开头，例如 wandering_sword。")
    if language not in LANGUAGES:
        raise SystemExit(f"language 只能是 {' 或 '.join(LANGUAGES)}，现在是“{language}”。")
    folder = FOLDER / id
    if folder.exists():
        raise SystemExit(f"已经有 {folder} 了。")
    (folder / "tests").mkdir(parents=True)
    said = {"name": name, "window": window, "goal": goal or GOAL[language], "start": start, "input": input, "language": "" if language == "zh" else language}
    manual, conftest = (MANUAL_EN, CONFTEST_EN) if language == "en" else (MANUAL, CONFTEST)
    text = "".join(f"{k} = {_quoted(v)}\n" for k, v in said.items() if v)
    for file, content in (("game.toml", text), ("kit.py", KIT), ("manual.md", manual), ("tests/conftest.py", conftest), ("__init__.py", "")):
        (folder / file).write_text(content, encoding="utf-8", newline="\n")
    return load(id)


def _quoted(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
