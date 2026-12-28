"""The tools the model plays with: those every game has (looking, shortcuts, notes, a word to the engineer) and those of the
game's kit. Each one runs an action and returns text plus pictures."""

from __future__ import annotations

import contextlib
import json
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import anyio
from claude_agent_sdk import create_sdk_mcp_server, tool
from PIL import Image

from .journal import Journal, Notes
from .kit import INT, STR, Kit, Report, Tool
from .language import Both, listed, say
from .pictures import content, encode
from .problems import KINDS, Problems
from .prompts import AGAIN, CONTROLS_OFF, DISTURBED, GAME_CLOSED, NO_PROGRESS, STUCK, WAITED, WRAP_UP
from .recorder import RunLog
from .shortcuts import Shortcuts, repeated

PAGES_PER_SHEET = 8
STALE_AFTER = 25  # actions without anything new before hinting
STUCK_AFTER = 50  # …and before asking the player to stop and think
FINISH_WITHIN = 25  # more actions to get out of a fight or a scene once the conversation should end
OURS = {
    "look": Both("看画面", "Look"), "run_shortcut": Both("快捷动作", "Shortcut"), "make_shortcut": Both("做快捷动作", "Make shortcut"),
    "drop_shortcut": Both("删快捷动作", "Drop shortcut"), "tell_engineer": Both("告诉工程师", "Tell the engineer"),
    "goal_reached": Both("目标达成", "Goal reached"), "edit_journal": Both("改笔记", "Edit journal"), "write_journal": Both("记笔记", "Write journal"),
}  # fmt: skip


class Toolbox:
    def __init__(self, kit: Kit, journal: Journal, log: RunLog, session_actions: int, shortcuts: Shortcuts | None = None, problems: Problems | None = None):
        self.kit, self.journal, self.log = kit, journal, log
        kit.journal = journal
        self.shortcuts, self.problems = shortcuts or Shortcuts(), problems or Problems()
        self.moves: dict = {}  # what shortcuts are made of: name → function of its arguments
        self._signs: deque[str] = deque(maxlen=30)  # what was done, to notice when the same is done over and over
        self.session_actions = session_actions
        self.actions = 0  # whole run
        self.end_at = session_actions  # the conversation ends after this action
        self.over = False  # … or right now
        self.ended = ""  # why there is nothing more to play
        self.think_first = ""  # a question for the player to think over before it acts again
        self.session = 0  # which conversation has the game in its hands
        self.notes = Notes(journal)  # the journal as that conversation knows it
        self.tidying = 0  # earlier conversations still at work on the journal
        self._recent: deque[str] = deque(maxlen=10)
        self._lock = anyio.Lock()
        self._aside = ThreadPoolExecutor(1)  # for what the kit can do while the model thinks
        self._idling: Future | None = None
        self._news = 0  # action number when something new last happened

    # --- bookkeeping -------------------------------------------------------
    def new_session(self) -> None:
        """From here on only the tools of the next server() reach the game."""
        self.settle()
        self.session += 1
        self.notes = Notes(self.journal)
        self.end_at = self.actions + self.session_actions
        self.over = False
        self._recent.clear()
        self._signs.clear()

    def close(self) -> None:
        """End the conversation early (limits, time, a request to stop). Without a kit that can save the game by itself the
        player gets a few more actions to do so."""
        if self.ended:
            return
        self.end_at = min(self.end_at, self.actions + self.kit.wrap_up)
        if self.kit.wrap_up:
            self.think_first = say(WRAP_UP).format(n=self.end_at - self.actions)

    def settle(self) -> None:
        """Wait until the kit is done with what it does in between. Nothing else may use the kit or the game before that."""
        if idling := self._idling:
            self._idling = None
            idling.result()

    def recent_actions(self) -> str:
        """For the next conversation when this one broke off without a handover."""
        return "\n".join(self._recent) or say("无", "none")

    @property
    def full(self) -> bool:
        n = self.actions - self.end_at
        return self.over or n >= 0 and (n >= FINISH_WITHIN or self.kit.calm())

    def _hint(self, report: Report) -> str:
        if self.kit.news(report):
            self._news = self.actions
        n = self.actions - self._news
        if n and n % STUCK_AFTER == 0:
            self.think_first = say(STUCK).format(n=n)
            return ""
        return "\n" + say(NO_PROGRESS).format(n=n, what=say(self.kit.no_news)) if n and n % STALE_AFTER == 0 else ""

    def _again(self, name: str, args: dict, tool: Tool | None) -> str:
        """Point out once that the same few actions have just been done several times in a row."""
        if name != "look" and not (tool and callable(tool.picture)):
            self._signs.append(name + json.dumps({k: v for k, v in args.items() if k != "why"}, ensure_ascii=False, sort_keys=True))
        if n := repeated(list(self._signs)):
            self._signs.clear()
            return "\n" + say(AGAIN).format(n=n)
        return ""

    def _keep(self, img: Image.Image, name: str) -> dict:
        """A picture as the model gets it, with a copy for the recording."""
        data, ending = encode(img, self.kit.crisp)
        (self.log.dir / "frames" / f"{name}.{ending}").write_bytes(data)
        return content(data, ending)

    async def _act(self, name: str, args: dict, fn, picture=True, tool: Tool | None = None) -> dict:
        """Run one action in a thread and package what the model gets to see. `picture`: see Tool."""
        async with self._lock:
            if self.full:
                return {**_text(say(CONTROLS_OFF)), "is_error": True}
            self.actions += 1
            n = self.actions
            print(f"\n[{n}] {args.get('why', '')}\n    {name} " + " ".join(f"{k}={v}" for k, v in args.items() if k != "why"), flush=True)

            self.log.write("call", n=n, tool=name, args=args)

            def work():
                self.settle()
                if picture is True:
                    self.log.write("act", n=n)  # the game goes on from here
                    self.kit.resume(name)
                rep = fn()
                rep = Report(rep) if isinstance(rep, str) else rep
                if (s := hands.waited - waited) >= 3:
                    rep.text += "\n" + say(WAITED).format(s=s)
                while hands.absences:  # for whoever cuts the recording
                    start, end = hands.absences.pop(0)
                    self.log.write("away", start=round(start - self.log.t0, 3), end=round(end - self.log.t0, 3))
                if hands.disturbed:
                    rep.text, hands.disturbed = rep.text + "\n" + say(DISTURBED), False
                if picture is not True:
                    return rep, picture() if picture else None
                hold()
                return rep, self.kit.picture()

            def hold():
                t = self.log.now()
                self.kit.pause()
                self.log.write("freeze", t=t, n=n, held=True)

            hands = self.kit.win.hands
            if picture is True:  # better now than in the middle of the action: the game is still held
                await anyio.to_thread.run_sync(hands.leave_to_user)
            t, waited = time.time(), hands.waited
            try:
                rep, img = await anyio.to_thread.run_sync(work)
                if question := self.kit.question():
                    self.think_first, self._news = question, self.actions
                facts, hint = self.kit.describe(), self._hint(rep)
            except Exception as e:
                if self.kit.win.gone:
                    self.ended, self.over = "the game has closed its window", True
                    self.log.write("result", n=n, tool=name, result=say(GAME_CLOSED), ok=True, text=say(GAME_CLOSED), pages=0, seconds=round(time.time() - t, 1))
                    print(f"    → {GAME_CLOSED}", flush=True)
                    return _text(say(GAME_CLOSED))
                with contextlib.suppress(Exception):
                    hold()
                self.log.write("result", n=n, tool=name, error=f"{type(e).__name__}: {e}")
                print(f"    !! {type(e).__name__}: {e}", flush=True)
                return {**_text(say(f"动作失败：{e}", f"The action failed: {e}")), "is_error": True}
            text = "\n".join(x for x in (rep.text, facts) if x) + hint + self._again(name, args, tool) + ("" if self.tidying else self.notes.news())
            print(f"    → {rep.text}  ({time.time() - t:.1f}s)", flush=True)
            self._recent.append(f"- {args.get('why', '')} [{name}] → {rep.text}")
            parts = [{"type": "text", "text": text}]
            for i in range(0, len(rep.pages), PAGES_PER_SHEET):
                parts.append(self._keep(self.kit.sheet(rep.pages[i : i + PAGES_PER_SHEET]), f"{n:05d}-text{i // PAGES_PER_SHEET}"))
            if img is not None:
                parts.append(self._keep(img, f"{n:05d}"))
            self.log.write("result", n=n, tool=name, result=rep.text, ok=rep.ok, text=text, pages=len(rep.pages), seconds=round(time.time() - t, 1))
            if picture is True:  # the game is held, and the model needs a moment
                self._idling = self._aside.submit(self.kit.idle)
            return {"content": parts}

    def _run_shortcut(self, a: dict) -> Report:
        def move(name, fn):
            def go(args):
                self.kit.resume(name)  # as before any other action
                return fn(args)

            return go

        note = lambda tool, args: self.log.write("sub", n=self.actions, tool=tool, args=args)  # noqa: E731
        moves = {k: move(k, f) for k, f in self.moves.items()}
        text, pages, ok = self.shortcuts.run(a["name"], a.get("values") or {}, a.get("times", 1), moves, self.kit, note)
        return Report(text, pages, ok)

    def _tell(self, a: dict) -> str:
        area, pos = self.kit.here() or (None, None)
        n = self.problems.add(a["kind"], a["text"], run=self.log.dir.name, t=round(self.log.now(), 1), n=self.actions, area=area, pos=pos)
        return say(f"已记下，这是第 {n} 条。", f"Noted, this is no. {n}.")

    def _reached(self, a: dict) -> str:
        self.ended, self.over = f"the goal is reached: {a['seen']}", True
        return say("好，这一次就玩到这里。", "Good, this run ends here.")

    # --- definitions ---------------------------------------------------------
    def tools(self) -> list[Tool]:
        """Everything that counts as an action, in the order the model reads it."""
        kit = self.kit.tools()
        self.moves = {t.name: t.do for t in kit if t.move}
        steps = {
            "type": "object",
            "properties": {"tool": {**STR, "enum": list(self.moves)}, "args": {"type": "object"}},
            "required": ["tool", "args"],
        }
        then = ""
        if states := self.kit.states:
            steps["properties"]["then"] = {**STR, "enum": list(states), "description": _each(states)}
            then = say("then 可以不写；写了就会在这一步之后核对状态，不符就停。", " then may be left out; if given, the situation is checked after this step, and the shortcut stops if it is another.")
        engineer = Tool(
            "tell_engineer",
            say(OURS["tell_engineer"]),
            say("给写程序的工程师留一句话。", "Leave a message for the engineer who writes this program. ")
            + _each(KINDS)
            + say(
                "。他隔一阵才处理，现在照样要自己想办法。他看得到录像和你的每一步，但不懂游戏剧情，也不会回答游戏里的问题。",
                ". It takes a while until it is dealt with, so for now you have to manage by yourself. The engineer can see the recording and every step you took, but does not know the story and will not answer questions about the game.",
            ),
            {"kind": {**STR, "enum": list(KINDS)}, "text": {**STR, "description": say("你做了什么、看到了什么、本来应该怎样", "What you did, what you saw, what should have happened")}},
            self._tell,
            picture=False,
        )
        return [
            Tool("look", say(OURS["look"]), say("只看画面，不做动作。", "Only look at the screen, without doing anything."), {}, lambda a: say("当前画面。", "The screen as it is now.")),
            *kit,
            Tool(
                "run_shortcut",
                say(OURS["run_shortcut"]),
                say(
                    "执行你自己做的快捷动作，可以连着做 times 遍。遇到要你拿主意的情况会自己停下，并说明停在哪一步。",
                    "Run a shortcut you have made, times times in a row if you like. It stops by itself when something comes up that you have to decide, and says at which step.",
                ),
                {"name": STR, "values": {"type": "object", "description": say("花括号里要填的内容：名字 → 内容", "What to fill in for the curly brackets: name → content")}, "times": INT},
                self._run_shortcut,
                ["name"],
            ),
            Tool(
                "make_shortcut",
                say(OURS["make_shortcut"]),
                say(
                    "把一串动作存成一个快捷动作，以后一次就能做完。重名就是修改。"
                    f"steps 里每一步写 tool（{listed(self.moves)}）和它的 args（不用写 why）。"
                    "每次不同的内容用花括号留空，例如 {地点}。",
                    "Store a series of actions as one shortcut, to be done in one go from then on. Using a name again changes that shortcut. "
                    f"Each of the steps has a tool ({listed(self.moves)}) and its args (without why). "
                    "Put what differs from time to time in curly brackets, such as {place}.",
                )
                + then,
                {"name": STR, "what": {**STR, "description": say("一句话：做什么用，什么情况下能用", "One sentence: what it is for, and when it can be used")}, "steps": {"type": "array", "items": steps}},
                lambda a: self.shortcuts.make(a["name"], a["what"], a["steps"], self.moves, states),
                picture=False,
            ),
            Tool("drop_shortcut", say(OURS["drop_shortcut"]), say("删掉一个快捷动作。", "Delete a shortcut."), {"name": STR}, lambda a: self.shortcuts.drop(a["name"]), picture=False),
            *([engineer] if getattr(self.kit.info, "engineer", True) else []),
            Tool(
                "goal_reached",
                say(OURS["goal_reached"]),
                say(
                    "报告整个目标已经达成，这一次游戏和录像就此结束。要亲眼看到游戏自己的结局才算，打赢一仗、过了一章都不算。先把结局从头看到尾再用。",
                    "Report that the whole goal has been reached, which ends this run and the recording. It only counts if you have seen the ending of the game itself; winning a fight or finishing a chapter does not. Watch the ending from start to finish first.",
                ),
                {"seen": {**STR, "description": say("凭画面上的什么知道的", "What on the screen tells you so")}},
                self._reached,
                picture=False,
            ),
        ]

    def labels(self) -> dict[str, str]:
        """What the recording calls the tools."""
        return {**{k: say(v) for k, v in OURS.items()}, **{t.name: t.label for t in self.kit.tools()}}

    def server(self):
        """The tools for one conversation with Claude."""
        return create_sdk_mcp_server("pal", "4.0.0", self.offers())

    def offers(self) -> list:
        """The tools for one conversation. Once the next one has begun, only those for the journal still work."""
        mine, notes = self.session, self.notes

        def offer(t: Tool):
            schema = {
                "type": "object",
                "properties": {"why": {**STR, "description": say("一句中文：看到什么、打算做什么", "One sentence in English: what you see and what you are going to do")}, **t.props},
                "required": ["why", *(t.props if t.required is None else t.required)],
            }

            @tool(t.name, t.description, schema)
            async def handler(args):
                if mine != self.session:
                    return {**_text(say(CONTROLS_OFF)), "is_error": True}
                return await self._act(t.name, args, lambda: t.do(args), t.picture, t)

            return handler

        about = self.journal.about
        section = {**STR, "enum": list(about), "description": _each(about)}

        def noted(k: str, before: str, reply: str, what: str) -> dict:
            if self.journal.sections[k] != before:
                self.log.write("journal", changed=k, sections=dict(self.journal.sections))
                print(f"    📓 {k}: {what[:120].replace(chr(10), ' / ')}", flush=True)
            return _text(reply)

        @tool(
            "edit_journal",
            say(
                "改笔记本里的几句话，没提到的都不动。一次可以改同一部分的好几处。"
                "old 照抄原文里要换掉的那一小段（要一字不差，而且在这一部分里只出现一次），new 是换成的内容，留空就是删掉。old 留空就把 new 加在这一部分的末尾。",
                "Change single sentences in the journal; whatever you do not mention stays. You can make several changes to one section at once. "
                "old: the short piece to be replaced, copied exactly and found only once in this section. new: what to put there; empty means delete it. With old empty, new is added at the end of the section.",
            ),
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
            return noted(a["section"], before, notes.edit(a["section"], a["changes"]), " / ".join(c["new"] or say("删掉：", "deleted: ") + c["old"] for c in a["changes"]))

        @tool(
            "write_journal",
            say("把笔记本的一个部分整块重写。只改几句时用 edit_journal，快得多。", "Rewrite a whole section of the journal. For single sentences use edit_journal, which is much faster."),
            {"type": "object", "properties": {"section": section, "text": STR}, "required": ["section", "text"]},
        )
        async def write_journal(a):
            before = self.journal.sections[a["section"]]
            return noted(a["section"], before, notes.write(a["section"], a["text"]), a["text"])

        return [*map(offer, self.tools()), edit_journal, write_journal]


def _each(meanings: dict[str, str]) -> str:
    return say("；", "; ").join(f"{k}{say('：', ': ')}{say(v)}" for k, v in meanings.items())


def _text(s: str) -> dict:
    return {"content": [{"type": "text", "text": s}]}
