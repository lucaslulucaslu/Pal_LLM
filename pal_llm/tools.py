"""The tools the model plays with. Each one runs a Game action and returns text plus pictures."""

from __future__ import annotations

import contextlib
import json
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import anyio
from claude_agent_sdk import create_sdk_mcp_server, tool
from PIL import Image

from . import vision
from .battle import ACTS
from .controls import ARROWS, KEYS
from .game import Game, Report
from .journal import SECTIONS, Journal, Notes, differences
from .problems import KINDS, Problems
from .prompts import AGAIN, CONTROLS_OFF, DEFEAT, NO_PROGRESS, STUCK
from .recorder import RunLog
from .shortcuts import STATES, Shortcuts, repeated
from .world import add, tile_at

NUM, INT, STR = {"type": "number"}, {"type": "integer"}, {"type": "string"}
PAGES_PER_SHEET = 8
MOVES = ("press_keys", "walk_to", "walk_steps", "walk_legs","travel_to", "talk_to", "interact", "wait", "battle_orders", "battle_round", "save_game")
STALE_AFTER = 25  # actions without anything new before hinting
FINISH_WITHIN = 25  # more actions to get out of a fight or a scene once the conversation should end
STUCK_AFTER = 50  # …and before asking the player to stop and think


class Toolbox:
    def __init__(self, game: Game, journal: Journal, log: RunLog, session_actions: int, shortcuts: Shortcuts | None = None, problems: Problems | None = None):
        self.game, self.journal, self.log = game, journal, log
        self.shortcuts, self.problems = shortcuts or Shortcuts(), problems or Problems()
        self.moves: dict = {}  # what shortcuts are made of: name → function of its arguments
        self._signs: deque[str] = deque(maxlen=30)  # what was done, to notice when the same is done over and over
        self.session_actions = session_actions
        self.actions = 0  # whole run
        self.end_at = session_actions  # the conversation ends after this action
        self.think_first = ""  # a question for the player to think over before it acts again
        self.session = 0  # which conversation has the game in its hands
        self.notes = Notes(journal)  # the journal as that conversation knows it
        self.tidying = 0  # earlier conversations still at work on the journal
        self._recent: deque[str] = deque(maxlen=10)
        self._lock = anyio.Lock()
        self._maps = ThreadPoolExecutor(1)  # compares old maps while the model thinks
        self._comparing: Future | None = None
        self._news = 0  # action number when something new last happened
        self._known = self._knowledge()

    # --- bookkeeping -------------------------------------------------------
    def new_session(self) -> None:
        """From here on only the tools of the next server() reach the game."""
        self.settle()
        self.session += 1
        self.notes = Notes(self.journal)
        self.end_at = self.actions + self.session_actions
        self._recent.clear()
        self._signs.clear()

    def close(self) -> None:
        """End the conversation early (limits, time, a request to stop)."""
        self.end_at = min(self.end_at, self.actions)

    def settle(self) -> None:
        """Wait until the old maps have been compared. Nothing else may use the maps or the game before that."""
        if comparing := self._comparing:
            self._comparing = None
            comparing.result()

    def recent_actions(self) -> str:
        """For the next conversation when this one broke off without a handover."""
        return "\n".join(self._recent) or "无"

    @property
    def full(self) -> bool:
        n = self.actions - self.end_at
        return n >= 0 and (self.game.world.area is not None or n >= FINISH_WITHIN)  # preferably out on a map

    def _knowledge(self) -> tuple[int, int]:
        areas = self.game.world.areas.values()
        return len(areas), sum(len(a.visited) for a in areas)

    def _hint(self, report: Report) -> str:
        known = self._knowledge()
        if report.pages or known[0] > self._known[0] or known[1] >= self._known[1] + 5:
            self._known, self._news = known, self.actions
        n = self.actions - self._news
        if n and n % STUCK_AFTER == 0:
            self.think_first = STUCK.format(n=n)
            return ""
        return "\n" + NO_PROGRESS.format(n=n) if n and n % STALE_AFTER == 0 else ""

    def _again(self, name: str, args: dict) -> str:
        """Point out once that the same few actions have just been done several times in a row."""
        if name not in ("look", "view_map"):
            self._signs.append(name + json.dumps({k: v for k, v in args.items() if k != "why"}, ensure_ascii=False, sort_keys=True))
        if n := repeated(list(self._signs)):
            self._signs.clear()
            return "\n" + AGAIN.format(n=n)
        return ""

    async def _act(self, name: str, args: dict, fn, picture: bool = True) -> dict:
        """Run one game action in a thread and package what the model gets to see.

        `picture`: True = act in the game and show the screen; otherwise the game stays as it is
        (held still), and a function may supply another picture."""
        async with self._lock:
            if self.full:
                return {**_text(CONTROLS_OFF), "is_error": True}
            self.actions += 1
            n = self.actions
            print(f"\n[{n}] {args.get('why', '')}\n    {name} " + " ".join(f"{k}={v}" for k, v in args.items() if k != "why"), flush=True)

            self.log.write("call", n=n, tool=name, args=args)

            def work():
                self.settle()
                if picture is True:
                    self.log.write("act", n=n)  # the video goes on from here
                    self.game.resume(keep_menu=name in ("press_keys", "look", "run_shortcut"))
                rep = fn()
                rep = Report(rep) if isinstance(rep, str) else rep
                if picture is not True:
                    return rep, picture() if picture else None
                hold()
                return rep, self.game.picture()

            def hold():
                t = self.log.now()
                self.game.pause()
                self.log.write("freeze", t=t, n=n, held=True)

            t = time.time()
            try:
                rep, img = await anyio.to_thread.run_sync(work)
            except Exception as e:
                with contextlib.suppress(Exception):  # the window may be gone
                    hold()
                self.log.write("result", n=n, tool=name, error=f"{type(e).__name__}: {e}")
                print(f"    !! {type(e).__name__}: {e}", flush=True)
                return {**_text(f"动作失败：{e}"), "is_error": True}
            if self.game.fight.lost:
                self.game.fight.lost = False
                rounds = "\n".join(self.game.fight.history) or "（没有记录：这一仗的指令是用 press_keys 下的。）"
                self.think_first = DEFEAT.format(rounds=rounds)
                self._news = self.actions
            text = rep.text + "\n" + self.game.world.describe() + self._hint(rep) + self._again(name, args) + ("" if self.tidying else self.notes.news())
            print(f"    → {rep.text}  ({time.time() - t:.1f}s)", flush=True)
            self._recent.append(f"- {args.get('why', '')} [{name}] → {rep.text}")
            content = [{"type": "text", "text": text}]
            for i in range(0, len(rep.pages), PAGES_PER_SHEET):
                sheet = vision.page_sheet(rep.pages[i : i + PAGES_PER_SHEET])
                sheet.save(self.log.dir / "frames" / f"{n:05d}-text{i // PAGES_PER_SHEET}.png")
                content.append(_image(sheet))
            if img is not None:
                img.save(self.log.dir / "frames" / f"{n:05d}.png")
                content.append(_image(img))
            self.log.write("result", n=n, tool=name, result=rep.text, text=text, pages=len(rep.pages), seconds=round(time.time() - t, 1))
            if picture is True:  # the game is held, and the model needs a moment
                self._comparing = self._maps.submit(self.game.compare_maps)
            return {"content": content}

    def _run_shortcut(self, a: dict) -> Report:
        def move(name, fn):
            def go(args):
                if name != "press_keys":
                    self.game.resume()  # as before any other action: a menu left open would swallow the keys
                return fn(args)

            return go

        note = lambda tool, args: self.log.write("sub", n=self.actions, tool=tool, args=args)  # noqa: E731
        w = self.game.world
        place = lambda: (w.area.id, w.pos) if w.area else None  # noqa: E731
        moves = {k: move(k, f) for k, f in self.moves.items()}
        text, pages, ok = self.shortcuts.run(a["name"], a.get("values") or {}, a.get("times", 1), moves, self.game.situation, place, note)
        return Report(text, pages, ok)

    def _tell(self, a: dict) -> str:
        w = self.game.world
        n = self.problems.add(a["kind"], a["text"], run=self.log.dir.name, t=round(self.log.now(), 1), n=self.actions, area=w.area.id if w.area else None, pos=w.pos if w.area else None)
        return f"已记下，这是第 {n} 条。"

    # --- definitions ---------------------------------------------------------
    def server(self):
        """The tools for one conversation. Once the next one has begun, only those for the journal still work."""
        g, w, mine, notes = self.game, self.game.world, self.session, self.notes

        def define(name, description, props, fn, required=None, picture=True):
            schema = {
                "type": "object",
                "properties": {"why": {**STR, "description": "一句中文：看到什么、打算做什么"}, **props},
                "required": ["why", *(props if required is None else required)],
            }
            if name in MOVES:
                self.moves[name] = fn

            @tool(name, description, schema)
            async def handler(args):
                if mine != self.session:
                    return {**_text(CONTROLS_OFF), "is_error": True}
                return await self._act(name, args, lambda: fn(args), picture)

            return handler

        direction = {**STR, "enum": list(ARROWS), "description": "up ↗右上，right ↘右下，down ↙左下，left ↖左上"}

        def on_map():
            return None if w.area else g._begin_walk()

        def mark(a):
            if r := on_map():
                return r
            here = add(w.pos, tile_at(a["x"], a["y"])) if "x" in a and "y" in a else w.pos
            w.area.marks[a["name"]] = here
            w.save()
            return f"已在 {here} 标记“{a['name']}”。"

        def name_area(a):
            if r := on_map():
                return r
            w.area.name = a["name"]
            w.save()
            return f"这里命名为“{a['name']}”。"

        def walk_on_map(a):
            if r := g._begin_walk():
                return r
            tile = w.map_tile_at and w.map_tile_at(a["x"], a["y"])
            if not tile:
                return "没有走动：请先用 view_map 看这个区域的大地图。"
            return g._walk_known(tile)[1]

        def big_map():
            return w.map_picture((960, 720))

        def save(a):
            return g.save_game(a["label"], dict(self.journal.sections))

        def load(a):
            ok, rep = g.load_game(a["slot"])
            old = g.saves.get(str(a["slot"]), {}).get("journal") or {}
            gone, _ = differences(old.get("quest", ""), self.journal.sections["quest"])
            if ok:  # what was learned since is still true, what was done is undone: only the player can tell them apart
                rep.text += "笔记本没有变，写的仍是读档前的事，和现在对不上的请改掉。"
                rep.text += "\n存档时任务部分里不同的几行：\n" + "\n".join(gone) if gone else ""
            return rep

        tools = [
            define("look", "只看画面，不做动作。", {}, lambda a: "当前画面。"),
            define(
                "walk_to",
                "走到当前画面里的某个地面位置。",
                {"x": NUM, "y": NUM},
                lambda a: g.walk_to(a["x"], a["y"]),
            ),
            define(
                "walk_steps",
                "朝一个方向走几格，用于微调位置和穿过出口。",
                {"direction": direction, "steps": INT},
                lambda a: g.walk_steps(a["direction"], a["steps"]),
            ),
            define(
                "walk_legs",
                "按给定的几段方向一口气连续走。画面上有文字或战斗后的提示时，先按空格关掉，接着马上走：不等画面停稳，不认识的地方也能走（但不会记进地图）。"
                "某一段被挡住就接着走下一段；进了战斗、换了场景或出现文字就停。菜单或选项开着时不走。",
                {
                    "legs": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"direction": direction, "steps": INT}, "required": ["direction", "steps"]},
                    }
                },
                lambda a: g.walk_legs([(x["direction"], int(x["steps"])) for x in a["legs"]]),
            ),
            define(
                "talk_to",
                "走到脚在 (x, y) 的人或物旁边，面对它按空格，并把文字读完。",
                {"x": NUM, "y": NUM},
                lambda a: g.talk_to(a["x"], a["y"]),
            ),
            define(
                "interact",
                "面朝一个方向按空格，并把文字读完。不填方向就保持现在的朝向。",
                {"direction": direction},
                lambda a: g.interact(a.get("direction")),
                required=[],
            ),
            define(
                "press_keys",
                "依次按键，用于菜单、选项和战斗指令。",
                {"keys": {"type": "array", "items": {**STR, "enum": list(KEYS)}}},
                lambda a: g.press(a["keys"]),
            ),
            define(
                "battle_round",
                "省事的打法。a = 全体自动普攻，一直打到战斗结束（只用普攻，适合弱小的怪；我方掉血过半会自动停下）；"
                "r = 全体重复上一回合的指令，打 rounds 回合（一次最多 5 回合；我方有人倒下或有人说话时，看完那一回合就停下）。",
                {"key": {**STR, "enum": ["a", "r"]}, "rounds": INT},
                lambda a: g.battle(a["key"], a.get("rounds", 1)),
                required=["key"],
            ),
            define(
                "battle_orders",
                "给每个能行动的人各下一条指令，然后看完这一回合，报告打出的数字和体力变化。按出手选择的顺序（头上有 ▲ 的先）排列。"
                "act：attack 普攻，magic 仙术，joint 合击（全队一起出手，这一回合只下这一条），item 用道具，throw 投掷道具，defend 防御，best 让游戏自动挑最强的仙术，flee 逃跑。"
                "magic、item、throw 要用 row、col 指明第几行第几列（从整个列表的第一行数起；列表长了会滚动，滚出画面的行也算），name 写它的名字，记录里会用到；都不填就只打开列表给你看。"
                "x、y 是目标在画面上的位置（敌人或自己人都行），不填就用默认目标。",
                {
                    "orders": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"act": {**STR, "enum": list(ACTS)}, "name": STR, "row": INT, "col": INT, "x": NUM, "y": NUM},
                            "required": ["act"],
                        },
                    }
                },
                lambda a: g.battle_orders(a["orders"]),
            ),
            define("wait", "让游戏自己走一会儿：等动画、过场，或等人走开。", {"seconds": NUM}, lambda a: g.wait(a["seconds"])),
            define(
                "view_map",
                "看这个区域拼出来的大地图。绿点是走过的格子，红点是被挡住的格子，黄点是现在的位置。"
                "蓝色的地面：没走过，但颜色和走过的地面一样，又和它连着（离走过的格子 3 步以内的不涂）。橙点：这样的地面或走过的地面到了看过的画面的边上，再过去还没看过。"
                "紫色的地面和紫点：同样的意思，但拿不准能不能走。这些只是按颜色猜的：标了的可能走不通，没标的也可能能走。"
                "出口通到本区域别处时，有蓝线从出口连到出来的那一格（蓝圈）。标签挤不下时会挪开，用灰色细线连着它的位置。",
                {},
                lambda a: "本区域的地图。",
                picture=big_map,
            ),
            define(
                "walk_on_map",
                "走到上一张 view_map 大地图上的某个位置。",
                {"x": NUM, "y": NUM},
                walk_on_map,
            ),
            define("travel_to", "前往已知的标记或已命名的区域。", {"place": STR}, lambda a: g.travel(a["place"])),
            define(
                "mark_place",
                "给一个位置起名记住：脚下的格子，或当前画面 (x, y) 处的格子。",
                {"name": STR, "x": NUM, "y": NUM},
                mark,
                required=["name"],
                picture=False,
            ),
            define("name_area", "给当前区域命名。", {"name": STR}, name_area, picture=False),
            define("save_game", "存档（只能在地图上）。进度栏位由程序安排。", {"label": STR}, save),
            define("load_game", "读取一个进度，没存的内容会丢失。", {"slot": INT}, load),
            define(
                "run_shortcut",
                "执行你自己做的快捷动作，可以连着做 times 遍。遇到要你拿主意的情况会自己停下，并说明停在哪一步。",
                {"name": STR, "values": {"type": "object", "description": "花括号里要填的内容：名字 → 内容"}, "times": INT},
                self._run_shortcut,
                required=["name"],
            ),
            define(
                "make_shortcut",
                "把一串动作存成一个快捷动作，以后一次就能做完。重名就是修改。"
                f"steps 里每一步写 tool（{'、'.join(MOVES)}）和它的 args（不用写 why）。"
                "每次不同的内容用花括号留空，例如 {地点}。then 可以不写；写了就会在这一步之后核对状态，不符就停。",
                {
                    "name": STR,
                    "what": {**STR, "description": "一句话：做什么用，什么情况下能用"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "tool": {**STR, "enum": list(MOVES)},
                                "args": {"type": "object"},
                                "then": {**STR, "enum": list(STATES), "description": "；".join(f"{k}：{v}" for k, v in STATES.items())},
                            },
                            "required": ["tool", "args"],
                        },
                    },
                },
                lambda a: self.shortcuts.make(a["name"], a["what"], a["steps"], self.moves),
                picture=False,
            ),
            define("drop_shortcut", "删掉一个快捷动作。", {"name": STR}, lambda a: self.shortcuts.drop(a["name"]), picture=False),
            define(
                "tell_engineer",
                "给写程序的工程师留一句话。" + "；".join(f"{k}：{v}" for k, v in KINDS.items()) + "。他隔一阵才处理，现在照样要自己想办法。"
                "他看得到录像和你的每一步，但不懂游戏剧情，也不会回答游戏里的问题。",
                {"kind": {**STR, "enum": list(KINDS)}, "text": {**STR, "description": "你做了什么、看到了什么、本来应该怎样"}},
                self._tell,
                picture=False,
            ),
        ]

        section = {**STR, "enum": list(SECTIONS), "description": "；".join(f"{k}：{v}" for k, v in SECTIONS.items())}

        def noted(k: str, before: str, reply: str, what: str) -> dict:
            if self.journal.sections[k] != before:
                self.log.write("journal", changed=k, sections=dict(self.journal.sections))
                print(f"    📓 {k}: {what[:120].replace(chr(10), ' / ')}", flush=True)
            return _text(reply)

        @tool(
            "edit_journal",
            "改笔记本里的几句话，没提到的都不动。一次可以改同一部分的好几处。"
            "old 照抄原文里要换掉的那一小段（要一字不差，而且在这一部分里只出现一次），new 是换成的内容，留空就是删掉。old 留空就把 new 加在这一部分的末尾。",
            {
                "type": "object",
                "properties": {
                    "section": section,
                    "changes": {"type": "array", "items": {"type": "object", "properties": {"old": STR, "new": STR}, "required": ["old", "new"]}},
                },
                "required": ["section", "changes"],
            },
        )
        async def edit_journal(a):
            before = self.journal.sections[a["section"]]
            return noted(a["section"], before, notes.edit(a["section"], a["changes"]), " / ".join(c["new"] or f"删掉：{c['old']}" for c in a["changes"]))

        @tool(
            "write_journal",
            "把笔记本的一个部分整块重写。只改几句时用 edit_journal，快得多。",
            {"type": "object", "properties": {"section": section, "text": STR}, "required": ["section", "text"]},
        )
        async def write_journal(a):
            before = self.journal.sections[a["section"]]
            return noted(a["section"], before, notes.write(a["section"], a["text"]), a["text"])

        return create_sdk_mcp_server("pal", "3.0.0", [*tools, edit_journal, write_journal])


def _text(s: str) -> dict:
    return {"content": [{"type": "text", "text": s}]}


def _image(img: Image.Image) -> dict:
    return {"type": "image", "data": vision.b64png(img), "mimeType": "image/png"}
