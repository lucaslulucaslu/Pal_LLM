"""Stand-ins for the makers' programs: `python fake_mind.py codex|agy`. They speak the real protocol and play a fixed part:
look twice, then say what arrived. A second message is answered in words."""

import asyncio
import json
import sys
from pathlib import Path

who = sys.argv[1]
out = sys.stdout.buffer
waiting: dict[int, asyncio.Future] = {}


def tell(**m):
    out.write((json.dumps(m) + "\n").encode())
    out.flush()


async def ask(method, params, ids=iter(range(900, 999))):
    n = next(ids)
    waiting[n] = asyncio.get_running_loop().create_future()
    tell(id=n, method=method, params=params)
    return await waiting[n]


class Codex:
    turns, cut = 0, None

    async def handle(self, method, p):
        if method == "initialize":
            return {}
        if method == "thread/start":
            assert p["isolatedDynamicTools"] and p["baseInstructions"] and p["developerInstructions"] and not p["environments"]
            self.tools = [t["name"] for t in p["dynamicTools"]]
            return {"thread": {"id": "T"}}
        if method == "account/rateLimits/read":
            return {"rateLimits": {"primary": {"usedPercent": 12, "windowDurationMins": 300}, "secondary": {"usedPercent": 34, "windowDurationMins": 10080}}}
        if method == "turn/start":
            self.turns += 1
            asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(self.play(f"turn{self.turns}", p["input"][0]["text"])))
            return {"turn": {"id": f"turn{self.turns}"}}
        if method == "turn/interrupt":
            self.cut.set()
            return {}

    def done(self, turn, item=None, status="completed", error=None):
        if item:
            return tell(method="item/completed", params={"item": item})
        tell(method="turn/completed", params={"turn": {"id": turn, "status": status, "error": error}})

    async def play(self, turn, text):
        self.cut = asyncio.Event()
        if text == "limit":
            return self.done(turn, status="failed", error={"message": "used up", "codexErrorInfo": "usageLimitExceeded"})
        if text != "play":
            self.done(turn, {"type": "agentMessage", "text": f"heard {text}"})
            return self.done(turn)
        got = []
        for args in ({"why": "看"}, {}):
            r = await ask("item/tool/call", {"tool": "look", "arguments": args, "callId": "c", "threadId": "T", "turnId": turn})
            got.append([r["success"], *(c.get("text") or c["imageUrl"][:22] for c in r["contentItems"])])
            self.done(turn, {"type": "dynamicToolCall"})
            await asyncio.sleep(0.05)
            if self.cut.is_set():
                return self.done(turn, status="interrupted")
        tell(method="thread/tokenUsage/updated", params={"tokenUsage": {"total": {"totalTokens": 7}, "last": {}}})
        self.done(turn, {"type": "reasoning", "summary": ["hm"]})
        self.done(turn, {"type": "agentMessage", "text": json.dumps(got, ensure_ascii=False)})
        self.done(turn)


class Agy:
    turns, steps, got = 0, 0, []

    async def handle(self, method, p):
        if method == "session/new":
            assert "tools: []" in Path(".agents/agents/player.md").read_text(encoding="utf-8")
            return {"sessionId": "S"}
        if method == "session/cancel":
            return self.cut.set()
        if method != "session/prompt":
            return {}
        self.turns += 1
        self.cut = asyncio.Event()
        text, pictures = p["prompt"][0]["text"], [c["mimeType"] for c in p["prompt"][1:]]
        self.got.append([text, *pictures])
        if self.turns == 1:
            return self.say("好")
        if text == "limit":
            raise RuntimeError("RESOURCE_EXHAUSTED: quota")
        if text == "play" or pictures and self.steps < 2:
            self.steps += 1
            return await self.act()
        return self.say(json.dumps(self.got, ensure_ascii=False) if pictures else f"heard {text}")

    def update(self, **u):
        tell(jsonrpc="2.0", method="session/update", params={"update": u})

    def say(self, text):
        self.update(sessionUpdate="agent_message_chunk", content={"type": "text", "text": text})
        return {"stopReason": "end_turn", "usage": {"totalTokens": 7}}

    async def act(self):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        options = [{"optionId": "yes", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"}]
        for name in ("run_command", "mcp_pal_look"):
            r = await ask("session/request_permission", {"toolCall": {"name": name}, "options": options})
            self.got.append([name, r["outcome"]["optionId"]])
        self.update(sessionUpdate="tool_call", title="look")
        server = json.loads(Path(".agents/mcp_config.json").read_text(encoding="utf-8"))["mcpServers"]["pal"]
        async with streamable_http_client(server["serverUrl"]) as s, ClientSession(s[0], s[1]) as session:
            await session.initialize()
            r = await session.call_tool("look", {"why": "看"})
        self.got.append([c.type if c.type != "text" else c.text for c in r.content])
        self.update(sessionUpdate="tool_call_update", status="completed")
        await asyncio.wait_for(self.cut.wait(), 5)
        return {"stopReason": "cancelled", "usage": {"totalTokens": 7}}


async def main():
    mind = {"codex": Codex, "agy": Agy}[who]()
    extra = {"jsonrpc": "2.0"} if who == "agy" else {}

    async def answer(m):
        try:
            tell(**extra, id=m["id"], result=await mind.handle(m["method"], m["params"]))
        except RuntimeError as e:
            tell(**extra, id=m["id"], error={"code": 1, "message": str(e)})

    while line := await asyncio.to_thread(sys.stdin.buffer.readline):
        m = json.loads(line)
        if "method" not in m:
            waiting.pop(m["id"]).set_result(m.get("result"))
        elif "id" in m:
            asyncio.ensure_future(answer(m))
        elif m["method"] == "session/cancel":
            await mind.handle(m["method"], m["params"])
        elif m["method"] == "die":
            print("out of memory", file=sys.stderr, flush=True)
            sys.exit(3)


asyncio.run(main())
