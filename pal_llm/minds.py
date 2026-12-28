"""Who plays: Claude, GPT or Gemini, each on its maker's subscription and through its maker's own program.

    claude-…   the Claude Agent SDK (see agent.py)
    gpt-…      OpenAI's Codex, `codex app-server`, signed in with ChatGPT
    gemini-…   Google's Antigravity CLI, `agy acp`, signed in with a Google account

All of them get the same instructions and the same tools, and none of the tools those programs bring along: no web, no
files, no shell. The two classes here behave like ClaudeSDKClient as far as agent.py uses it, so a conversation does not
know who is playing."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import secrets
import shutil
import socket
import time
from collections.abc import AsyncIterator
from pathlib import Path

import jsonschema
from claude_agent_sdk import AssistantMessage, RateLimitEvent, ResultMessage, SdkMcpTool, TextBlock, ThinkingBlock, UserMessage, create_sdk_mcp_server, tool
from claude_agent_sdk.types import RateLimitInfo

from .language import Both, say

EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAKERS = {"claude-": "claude", "gpt-": "gpt", "gemini-": "gemini"}
HOME = Path(os.environ.get("LOCALAPPDATA", ""))
PROGRAMS = {"gpt": ("codex", "PAL_CODEX", HOME / "Programs/codex-cli/bin/codex.exe"), "gemini": ("agy", "PAL_AGY", HOME / "agy/bin/agy.exe")}
LOGIN = {"gpt": "codex login", "gemini": "agy login"}
LINE = 64 << 20  # longest line a program may send: they repeat our pictures


def maker(model: str) -> str:
    for start, who in MAKERS.items():
        if model.startswith(start):
            return who
    raise SystemExit(f"不认识模型 {model}。名字要以 {'、'.join(MAKERS)} 开头。")


def program(who: str) -> str:
    name, variable, usual = PROGRAMS[who]
    found = os.environ.get(variable) or shutil.which(name) or (str(usual) if usual.exists() else "")
    if not found:
        raise RuntimeError(f"没有找到 {name}。装好以后运行一次 {LOGIN[who]}；装在别处就在 .env 里写 {variable}=路径。")
    return found


def client(model: str, effort: str, system_prompt: str, tools: list[SdkMcpTool], folder: Path):
    """A conversation with a model that is not Claude. `folder`: for what its program wants to have on disk."""
    return {"gpt": Codex, "gemini": Antigravity}[maker(model)](model, effort, system_prompt, tools, folder)


async def use(t: SdkMcpTool | None, args) -> dict:
    """Call one of our tools. Whatever goes wrong is an answer the model can read."""
    try:
        if t is None:
            raise ValueError("no such tool")
        args = json.loads(args) if isinstance(args, str) else args or {}
        jsonschema.validate(args, t.input_schema)
        return await t.handler(args)
    except jsonschema.ValidationError as e:
        return {"content": [{"type": "text", "text": f"Input validation error: {e.message}"}], "is_error": True}
    except Exception as e:
        return {"content": [{"type": "text", "text": str(e) or type(e).__name__}], "is_error": True}


def limits(windows: dict[str, float], rejected: bool = False, resets_at: int | None = None) -> RateLimitEvent:
    raw = {"unifiedWindows": {k: {"utilization": v} for k, v in windows.items()}}
    return RateLimitEvent(RateLimitInfo("rejected" if rejected else "allowed", resets_at=resets_at, raw=raw), "", "")


def result(began: float, usage: dict | None, error: str = "", cut: bool = False) -> ResultMessage:
    ms = round((time.time() - began) * 1000)
    return ResultMessage("interrupted" if cut else "error" if error else "success", ms, ms, bool(error or cut), 1, "", usage=usage, result=error or None)


class Program:
    """A program that is spoken to in lines of JSON (JSON-RPC) over its standard input and output."""

    def __init__(self, command: list[str], folder: Path, header: dict):
        self.command, self.folder, self.header = command, folder, header
        self.news: asyncio.Queue[dict | None] = asyncio.Queue()  # what it says without being asked; None: it is gone
        self._answers: dict[int, asyncio.Future] = {}
        self._ids = itertools.count(1)
        self._tasks: set[asyncio.Task] = set()
        self.last_words = ""

    async def asked(self, method: str, params: dict) -> dict:
        """The program wants something from us."""
        raise NotImplementedError

    async def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        pipe = asyncio.subprocess.PIPE
        self.process = await asyncio.create_subprocess_exec(*self.command, stdin=pipe, stdout=pipe, stderr=pipe, cwd=self.folder, limit=LINE, creationflags=0x08000000)
        self._do(self._listen())
        self._do(self._overhear())

    def _do(self, work) -> None:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _overhear(self) -> None:
        while line := await self.process.stderr.readline():
            self.last_words = line.decode("utf-8", "replace").strip() or self.last_words

    async def _listen(self) -> None:
        try:
            while line := await self.process.stdout.readline():
                with contextlib.suppress(ValueError):
                    self._sort(json.loads(line))
        finally:
            for f in self._answers.values():
                if not f.done():
                    f.set_exception(ConnectionError(self._gone()))
                    f.exception()  # nobody may be waiting for this one any more
            self.news.put_nowait(None)

    def _gone(self) -> str:
        return f"{Path(self.command[0]).stem} 自己退出了：{self.last_words[:300]}"

    def _sort(self, m: dict) -> None:
        if "method" not in m:
            f = self._answers.pop(m.get("id"), None)
            if f and not f.done():
                f.set_exception(RuntimeError(_error(m["error"]))) if "error" in m else f.set_result(m.get("result") or {})
        elif "id" in m:
            self._do(self._answer(m))
        else:
            self.news.put_nowait(m)

    async def _answer(self, m: dict) -> None:
        try:
            await self.tell({"id": m["id"], "result": await self.asked(m["method"], m.get("params") or {})})
        except NotImplementedError:
            await self.tell({"id": m["id"], "error": {"code": -32601, "message": "not offered"}})

    async def tell(self, message: dict) -> None:
        self.process.stdin.write((json.dumps({**self.header, **message}) + "\n").encode())
        await self.process.stdin.drain()

    async def ask(self, method: str, params: dict) -> asyncio.Future:
        """Send a request; the answer comes later."""
        n = next(self._ids)
        self._answers[n] = f = asyncio.get_running_loop().create_future()
        await self.tell({"id": n, "method": method, "params": params})
        return f

    async def call(self, method: str, params: dict, within: float = 60) -> dict:
        return await asyncio.wait_for(await self.ask(method, params), within)

    async def next(self) -> dict:
        if (m := await self.news.get()) is None:
            raise ConnectionError(self._gone())
        return m

    async def stop(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.process.kill()
            await self.process.wait()


def _error(e: dict) -> str:
    more = e.get("data")
    return f"{e.get('message')}" + (f" ({json.dumps(more, ensure_ascii=False)[:300]})" if more else "")


# --- GPT -------------------------------------------------------------------------------------------------------------


class Codex(Program):
    """Our tools are "dynamic tools": Codex asks us to run them, and takes pictures as part of the answer.
    "Isolated" threads have nothing else, neither tools nor instructions."""

    def __init__(self, model: str, effort: str, system_prompt: str, tools: list[SdkMcpTool], folder: Path):
        super().__init__([program("gpt"), "app-server"], folder, {})
        self.model, self.effort, self.system_prompt = model, effort, system_prompt
        self.tools = {t.name: t for t in tools}
        self.thread = self.turn = ""
        self.usage: dict | None = None

    async def __aenter__(self) -> Codex:
        await self.start()
        try:
            me = {"name": "pal_llm", "title": "pal-llm", "version": "4"}
            await self.call("initialize", {"clientInfo": me, "capabilities": {"experimentalApi": True}})
            await self.tell({"method": "initialized", "params": {}})
            started = await self.call(
                "thread/start",
                {
                    "model": self.model,
                    "baseInstructions": self.system_prompt,
                    "developerInstructions": say("用给你的工具玩，照上面的说明做。", "Play with the tools you are given, and follow the instructions above."),  # an isolated thread wants both
                    "ephemeral": True,
                    "isolatedDynamicTools": True,
                    "dynamicTools": [{"type": "function", "name": t.name, "description": t.description, "inputSchema": t.input_schema} for t in self.tools.values()],
                    "environments": [],
                    "approvalPolicy": "never",
                    "sandbox": "read-only",
                    "cwd": str(self.folder),
                },
            )
            self.thread = started["thread"]["id"]
        except BaseException:
            await self.stop()
            raise
        return self

    async def __aexit__(self, *_) -> None:
        await self.stop()

    async def asked(self, method: str, params: dict) -> dict:
        if method != "item/tool/call":
            raise NotImplementedError
        said = await use(self.tools.get(params["tool"]), params.get("arguments"))
        parts = [
            {"type": "inputImage", "imageUrl": f"data:{c['mimeType']};base64,{c['data']}"} if c["type"] == "image" else {"type": "inputText", "text": c["text"]}
            for c in said["content"]
        ]
        return {"success": not said.get("is_error"), "contentItems": parts}

    async def plan(self) -> RateLimitEvent | None:
        """How much of the subscription is used."""
        return _codex_limits((await self.call("account/rateLimits/read", {})).get("rateLimits") or {})

    async def query(self, prompt: str) -> None:
        self.began = time.time()
        asked = {"threadId": self.thread, "input": [{"type": "text", "text": prompt}], "effort": self.effort, "summary": "auto"}
        self.turn = (await self.call("turn/start", asked))["turn"]["id"]

    async def interrupt(self) -> None:
        with contextlib.suppress(RuntimeError):  # it may just have come to its end
            await self.call("turn/interrupt", {"threadId": self.thread, "turnId": self.turn})

    async def receive_response(self) -> AsyncIterator:
        while True:
            m = await self.next()
            method, p = m["method"], m.get("params") or {}
            if method == "account/rateLimits/updated":
                if event := _codex_limits(p["rateLimits"]):
                    yield event
            elif method == "thread/tokenUsage/updated":
                self.usage = p["tokenUsage"]["total"]
            elif method == "item/completed":
                item = p["item"]
                if item["type"] == "agentMessage":
                    yield AssistantMessage([TextBlock(item["text"])], self.model)
                elif item["type"] == "reasoning":
                    yield AssistantMessage([ThinkingBlock("\n".join(item.get("summary") or []), "")], self.model)
                elif item["type"] == "dynamicToolCall":
                    yield UserMessage("")
            elif method == "turn/completed" and p["turn"]["id"] == self.turn:
                turn, error = p["turn"], p["turn"].get("error") or {}
                if error.get("codexErrorInfo") == "usageLimitExceeded":
                    yield limits({}, rejected=True)
                yield result(self.began, self.usage, error.get("message", ""), cut=turn["status"] == "interrupted")
                return


def _codex_limits(r: dict) -> RateLimitEvent | None:
    windows = {}
    for w in (r.get("primary"), r.get("secondary")):
        if w:
            minutes = w.get("windowDurationMins") or 0
            windows["seven_day" if minutes >= 7 * 1440 else f"{minutes / 60:g}_hours"] = w["usedPercent"] / 100
    return limits(windows) if windows else None


# --- Gemini ----------------------------------------------------------------------------------------------------------

AGENT = """\
---
name: player
description: Plays a game with nothing but the tools of the game
tools: []
excludeDefaultComponents: true
mainAgent: true
---
{prompt}
{pictures}
"""
HOW_PICTURES_COME = Both(
    """\
# 画面怎么送到
工具的结果里只有文字。动作之后的画面放在紧接着的下一条消息里。所以用过一次工具就停下，什么也不用说，等画面来了再决定下一步。""",
    """\
# How you get the picture
The result of a tool is text only. The picture after the action comes in the very next message. So stop after using one tool, without saying anything, and decide on the next step when the picture is there.""",
)
PICTURE_COMES = Both("（画面在下一条消息里。）", "(The picture is in the next message.)")
AFTER = Both("动作之后的画面。", "The picture after the action.")
WARM_UP = Both("游戏马上开始。先只回答一个“好”字，不要用工具。", "The game is about to begin. For now just answer OK, without using a tool.")


class Antigravity(Program):
    """Our tools are served over HTTP on this PC. Pictures of more than about 10 KB in the result of a tool never reach the
    model, but those in a message do: after an action we end the turn, and the picture opens the next one. For agent.py all
    of this is one answer.

    The limit is a known fault of agy (github.com/google-antigravity/antigravity-cli, issues 1828 and 2547, both open in
    December 2026; 1.6.4 still has it, and no setting changes it). Once it is gone, pictures can stay where they are.
    Sending the picture as a message while the tool is still at work needs no cancelling and is as fast, but it may come
    too late for the next decision: with nothing to wait for, 5 of 6 steps were made on the picture before."""

    def __init__(self, model: str, effort: str, system_prompt: str, tools: list[SdkMcpTool], folder: Path):
        super().__init__([program("gemini"), "acp", "--agent", "player"], folder, {"jsonrpc": "2.0"})
        self.model = model if model.rpartition("-")[2] in EFFORTS else f"{model}-{effort}"  # the effort is part of the name
        self.system_prompt, self.tools = system_prompt, tools
        self.pictures: list[dict] = []  # not yet shown
        self.usage: dict[str, int] = {}
        self.cut = False

    async def __aenter__(self) -> Antigravity:
        try:
            await self._open_shop()
            await self.start()
            await self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
            self.session = (await self.call("session/new", {"cwd": str(self.folder), "mcpServers": []}))["sessionId"]
            await self.call("session/set_model", {"sessionId": self.session, "modelId": self.model})
            await self.query(say(WARM_UP))  # in the first turn of a session our tools are not there yet
            async for _ in self.receive_response():
                pass
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *_) -> None:
        if hasattr(self, "process"):
            await self.stop()
        if hasattr(self, "shop"):
            self.shop.should_exit = True
            await self._shop_task

    async def _open_shop(self) -> None:
        """Serve the tools, to those who know the address."""
        import uvicorn

        app = create_sdk_mcp_server("pal", "4.0.0", [self._without_pictures(t) for t in self.tools])["instance"]
        door = socket.socket()
        door.bind(("127.0.0.1", 0))
        path = f"/{secrets.token_urlsafe(24)}"
        self.shop = uvicorn.Server(uvicorn.Config(app.streamable_http_app(streamable_http_path=path, session_idle_timeout=None), log_level="error", lifespan="on"))
        self.shop.install_signal_handlers = lambda: None
        self._shop_task = asyncio.create_task(self.shop.serve([door]))
        while not self.shop.started:
            if self._shop_task.done():
                self._shop_task.result()
            await asyncio.sleep(0.02)
        server = {"serverUrl": f"http://127.0.0.1:{door.getsockname()[1]}{path}", "timeoutSeconds": 86400, "tools": {t.name: {"eager": True} for t in self.tools}}
        home = self.folder / ".agents"
        (home / "agents").mkdir(parents=True, exist_ok=True)
        (home / "mcp_config.json").write_text(json.dumps({"mcpServers": {"pal": server}}), encoding="utf-8")
        (home / "agents" / "player.md").write_text(AGENT.format(prompt=self.system_prompt, pictures=say(HOW_PICTURES_COME)), encoding="utf-8")

    def _without_pictures(self, t: SdkMcpTool) -> SdkMcpTool:
        @tool(t.name, t.description, t.input_schema)
        async def handler(args):
            said = await t.handler(args)
            pictures = [c for c in said["content"] if c["type"] == "image"]
            self.pictures += pictures
            words = [c for c in said["content"] if c["type"] != "image"]
            return {**said, "content": [*words, {"type": "text", "text": say(PICTURE_COMES)}] if pictures else words}

        return handler

    async def asked(self, method: str, params: dict) -> dict:
        if method != "session/request_permission":
            raise NotImplementedError
        ours = str((params.get("toolCall") or {}).get("name", "")).startswith("mcp_pal_")
        pick = next((o["optionId"] for o in params["options"] if o["kind"] == ("allow_once" if ours else "reject_once")), None)
        return {"outcome": {"outcome": "selected", "optionId": pick} if pick else {"outcome": "cancelled"}}

    async def plan(self) -> RateLimitEvent | None:
        """How much of the subscription is used. Asked of a second program: a session does not tell."""
        p = await asyncio.create_subprocess_exec(self.command[0], "usage", "--json", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, creationflags=0x08000000)
        try:
            out, _ = await asyncio.wait_for(p.communicate(), 60)
        except TimeoutError:
            p.kill()
            return None
        groups = json.loads(out)["command"]["data"]["groups"]
        names = {"weekly": "seven_day", "5h": "5_hours"}
        used = {names.get(b["window"], b["window"]): 1 - b["remaining_fraction"] for g in groups for b in g["buckets"] if b["id"].startswith("gemini")}
        return limits(used)

    async def query(self, prompt: str) -> None:
        self.began, self.cut = time.time(), False
        await self._send(prompt)

    async def _send(self, text: str) -> None:
        shown, self.pictures = self.pictures, []
        parts = [{"type": "text", "text": text}, *({"type": "image", "mimeType": c["mimeType"], "data": c["data"]} for c in shown)]
        self.done = await self.ask("session/prompt", {"sessionId": self.session, "prompt": parts})
        self.done.add_done_callback(lambda f: self.news.put_nowait({"method": "done"}))

    async def interrupt(self) -> None:
        self.cut = True
        await self._cancel()

    async def _cancel(self) -> None:
        await self.tell({"method": "session/cancel", "params": {"sessionId": self.session}})

    async def receive_response(self) -> AsyncIterator:
        words = {"agent_message_chunk": "", "agent_thought_chunk": ""}

        def said() -> AssistantMessage | None:
            """What has been said up to here, as one message."""
            thought, text = words["agent_thought_chunk"].strip(), words["agent_message_chunk"].strip()
            words.update(agent_message_chunk="", agent_thought_chunk="")
            blocks = [ThinkingBlock(thought, "")] * bool(thought) + [TextBlock(text)] * bool(text)
            return AssistantMessage(blocks, self.model) if blocks else None

        while True:
            m = await self.next()
            if m["method"] == "session/update":
                u = m["params"]["update"]
                kind = u["sessionUpdate"]
                if kind in words:
                    words[kind] += (u.get("content") or {}).get("text", "")
                elif kind == "tool_call" and (message := said()):
                    yield message
                elif kind == "tool_call_update" and u.get("status") in ("completed", "failed"):
                    yield UserMessage("")
                    if self.pictures and not self.cut:  # else it would first say that it is waiting: twice the time
                        await self._cancel()
            elif m["method"] == "done":
                if message := said():
                    yield message
                if error := self.done.exception():
                    if "quota" in str(error).lower() or "RESOURCE_EXHAUSTED" in str(error):
                        yield limits({}, rejected=True)
                    yield result(self.began, self.usage, str(error))
                    return
                for k, v in (self.done.result().get("usage") or {}).items():
                    self.usage[k] = self.usage.get(k, 0) + (v or 0)
                if self.pictures and not self.cut:
                    await self._send(say(AFTER))
                    continue
                yield result(self.began, self.usage, cut=self.cut)
                return
