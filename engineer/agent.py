"""The conversation with the engineer. It reads and edits its copy of the program with the ordinary file tools, kept inside
the workshop, and looks into the recordings with a few tools of its own."""

from __future__ import annotations

import base64
import io
import json
import shutil
import time
from pathlib import Path

import anyio
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    RateLimitEvent,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    create_sdk_mcp_server,
    tool,
)

from pal_llm import games
from pal_llm.config import Settings, prepare_auth
from pal_llm.language import use
from pal_llm.problems import Problems

from . import lab
from .job import OPEN, Verdict, Workshop
from .judge import model_judge

STR, NUM, INT = {"type": "string"}, {"type": "number"}, {"type": "integer"}
PAST = 15  # how many earlier jobs it gets to know about
TRIES = 3  # then a message is given up
GRACE = 5  # minutes to finish in, for a change that has passed when the time is up
FILE_TOOLS = ["Read", "Grep", "Glob", "Edit", "Write"]

SYSTEM_PROMPT = """\
你是工程师。另一个 AI（玩家）正在玩电脑游戏《{name}》，它只能通过你维护的程序看画面、按键。玩家发现工具不对劲，或者想要新工具时，会留话给你。\
你的工作是从录像里查出真正的原因，改好程序，让它以后不再出这种问题。没有人能回答你的问题，自己拿主意。

# 规矩
- 程序只能依据画面上看得见的东西。不能读游戏的文件和内存，不能上网，不能查攻略。
- 你帮的是玩家的眼睛和手脚，不替它想剧情、找路、定打法。工具的说明和报告里只写事实，不写游戏该怎么玩。
- 原因要亲眼查证：先在录像里找到出事的那几秒，看画面、跑脚本、量数字，再动手。玩家说的是它的感受，不一定是原因。
- 改动要小，写得和周围的程序一样。
- 程序分两层。pal_llm/ 是所有游戏共用的，games/{id}/ 只管这个游戏：kit.py 是工具包（可以拆成几个文件），manual.md 是给玩家的说明书，tests/ 是测试。\
这个游戏特有的东西只写在 games/{id}/ 里。共用的 {open} 也能改，但要对每个游戏都成立。
- 数值要在好的和坏的画面上都量过，取在中间，并在注释里写清为什么。
- 每处改动都要有测试，放在 code/games/{id}/tests：旧程序过不了，新程序能过。可以用那里和 code/tests 里现成的假窗口，也可以扩充它们。\
用录像里的真画面做测试最可靠：脚本里 keep(画面, "名字") 存下来，测试里用 sample("名字") 取回。
- 加了、改了、去掉了工具，就同时改 manual.md 和工具自己的说明：有什么、怎么用、会报告什么。
- 有的话不用改程序：玩家看错了、已经有办法、或代价太大。那就不改，说明理由。
- 例行检查时，单子上多数是玩家自己指错了地方，工具照实回答而已。只找程序真有的毛病，没有就说没有，别为了交差去改。
- 查的时候碰到别的毛病，这次又不处理，就在 finish 的 noticed 里写下来，下次会有人接手。

# 工作间
- code/ 是你改的副本，base/ 是原样，scratch/ 放你的脚本。只能读写这里，录像只读。
- 录像里的时间 t 是秒，动作有编号 n。steps 看玩家做了什么、程序回了什么；pictures 看画面；find 在记录里搜字。
- run_script 运行 scratch/ 里的脚本。脚本里可以 from lab import runs, events, action, frames, frame, state_before, sheet, keep, temporary，也可以 import pal_llm 和 games.{id}，用到的是你改过的副本。\
脚本要在一分钟左右跑完。要一个临时文件夹（比如复制地图来试），用 temporary()，脚本结束它就自己删掉。print 的内容会给你看；存到 scratch/ 的图片可以用 Read 打开。
- usage 统计玩家在一次录像里把动作花在哪些工具上、哪些步骤一再重复。
- run_tests 跑测试；只改了这个游戏时，别的游戏的测试不用跑，它会自己略过。check 是正式的关卡：原有的测试、新的测试、以前所有录像的对照都要过。过了关才会换给玩家用。
- 全部弄完后用 finish 交代每一条的结果，一次交代完。

# 工具包
先读 code/pal_llm/kit.py，那里写着一个工具包能做什么、怎么扩充。还没有工具的游戏从最省步数、最有把握的一件做起，做小、做稳，一次一件，用过见效了再做下一件。
- facts 和 see() 是程序从一张画面里认出来的东西，每一样都要写清楚问的是什么。先在录像里找这种画面固定不变的标志（边框、图标、固定位置的颜色），在有它和没有它的画面上都量过。\
新加的判断，关卡会抽录像里的画面，交给另一个只看图、不知道你答案的模型来答，九成一致才算数。
- 工具在真的游戏里动作之前，没有办法完全验证：动作要看着画面做，没有按预期反应就停下，如实报告停在哪一步，不要接着盲按。
- 拿不准的识别不要影响玩家：认不出就回答 None，让玩家自己看。

全程用中文，话说得简短。"""


IN_ENGLISH = """

# 这个游戏用英文
玩家和看录像的观众只看英文。凡是会给他们看到的都写英文：工具的名称（label）、说明和参数说明，工具的报告，facts 和 states 里的文字，manual.md，finish 里给玩家的那句话。\
games/{id}/ 里的英文直接写，不用 say()；共用的 pal_llm/ 里每句话都是 say(中文, 英文) 两份，改了就两份一起改。\
测试里通用工具的报告也是英文。你自己说的话、原因和 noticed 仍然用中文。"""


def system_prompt(info: games.GameInfo) -> str:
    out = SYSTEM_PROMPT
    for k, v in {"name": info.name, "id": info.id, "open": "、".join(sorted(OPEN))}.items():
        out = out.replace("{" + k + "}", v)
    return out + (IN_ENGLISH.replace("{id}", info.id) if info.language == "en" else "")


CALLED = {"broken": "工具不对劲", "wish": "想要的", "check": "例行检查", "build": "扩建工具"}

TASK = """\
玩家留下了这些话：

{problems}

{past}{begun}请逐条查清并处理。先看 code/games/{game} 里有哪些文件，再从录像查起。"""


class Engineer:
    def __init__(self, s: Settings, shop: Workshop, problems: list[dict], minutes: float = 60, say=print):
        self.s, self.shop, self.list, self.minutes, self.say = s, shop, problems, minutes, say
        self.game = games.load(shop.game)
        use(self.game.language)  # for the answers to the player
        self.judge = model_judge(s)
        lab.RUNS = shop.runs
        self.verdict: Verdict | None = None
        self.checked = ""  # the change the verdict is about
        self.checking, self.passed = False, 0.0  # is the gate at work, and when did the change pass it
        self.answers: dict[int, dict] = {}
        self.noticed: list[dict] = []  # other faults it came across
        self.cost = 0.0
        self.log = (shop.dir / "log.jsonl").open("a", encoding="utf-8")

    def _write(self, type: str, **what) -> None:
        self.log.write(json.dumps({"time": time.strftime("%H:%M:%S"), "type": type, **what}, ensure_ascii=False) + "\n")
        self.log.flush()

    # --- tools -----------------------------------------------------------------
    def _steps(self, a: dict) -> str:
        out = []
        for e in lab.events(a["run"]):
            if not (a["first"] <= e.get("n", self._n) <= a["last"]):
                continue
            t = f"{e['t']:.1f}"
            if e["type"] == "call":
                out.append(f"[{e['n']}] t={t} {e['tool']} {json.dumps(e['args'], ensure_ascii=False)}")
            elif e["type"] == "result":
                out.append(f"    t={t} → {e.get('text') or e.get('error')}")
            elif e["type"] == "say":
                out.append(f"    t={t} 玩家说：{e['text']}")
            self._n = e.get("n", self._n)
        return _short("\n".join(out) or "没有这些动作。")

    _n = 0

    def _find(self, a: dict) -> str:
        out, n = [], 0
        for run in [a["run"]] if a.get("run") else lab.runs():
            for e in lab.events(run):
                n = e.get("n", n)
                s = json.dumps({k: v for k, v in e.items() if k in ("tool", "args", "result", "error", "text")}, ensure_ascii=False)
                if e["type"] in ("call", "result", "say") and a["text"] in s:
                    i = s.index(a["text"])
                    out.append(f"{run} t={e['t']:.1f} [{n}] {e['type']}: …{s[max(0, i - 80) : i + 160]}…")
        return _short(f"{len(out)} 处：\n" + "\n".join(out[-60:]))

    def _pictures(self, a: dict) -> dict:
        n = max(1, min(20, a.get("count", 8)))
        every = (a["end"] - a["start"]) / n
        got = [(f"t={t:.2f}", f) for t, f in lab.frames(a["run"], a["start"], a["end"], every)][:n] or [(f"t={a['start']:.2f}", lab.frame(a["run"], a["start"]))]
        im = lab.sheet(got, 1 if len(got) == 1 else 2 if len(got) <= 4 else 4)
        h, w = got[0][1].shape[:2]
        small = w <= 400 and len(got) <= 4
        return _content(f"录像的画面是 {w}x{h}，拼图里可能缩小了，只要一张就是原大。录像只在画面变了时才存一张。", im.resize((im.width * 2, im.height * 2), 0) if small else im)

    def _script(self, a: dict) -> str:
        p = (self.shop.scratch / a["name"]).resolve()
        if p.parent != self.shop.scratch.resolve() or not p.exists():
            return "scratch/ 里没有这个脚本。"
        rc, out = self.shop.caged(str(p), timeout=min(180, a.get("seconds", 90)))
        return _short(out or "（没有输出）") + (f"\n退出码 {rc}" if rc else "")

    def _tests(self, a: dict) -> str:
        every = [i for i in self.shop.test_ids(self.shop.code) if a.get("only", "") in i]
        ids = self.shop.concerned(every) or every  # unless it asks for those of another game by name
        if not ids:
            return "没有这样的测试，或者测试文件读不进来。\n" + self.shop.pytest("--collect-only", str(self.shop.code / "tests"), str(self.shop.code / "games" / self.shop.game))[1][-1500:]
        failed, out = self.shop.test(ids, self.shop.code)
        left = f"别的游戏的 {len(every) - len(ids)} 项没有跑，这次的改动碰不到它们。" if len(every) > len(ids) else ""
        return f"{len(ids)} 项里 {len(failed)} 项没过。{left}" + _short("\n" + out if failed else "")

    def _usage(self, a: dict) -> str:
        return lab.usage(a["run"])

    def _check(self, a: dict) -> dict:
        again, self.checking = self._passed(), True
        try:
            self.verdict, self.checked = self.shop.check(self.judge, tuple(a.get("outdated") or ())), self.shop.diff()
            if self.verdict.ok and not again:  # to check the same once more buys no time
                self.passed = time.time()
        finally:
            self.checking = False
        self._write("check", ok=self.verdict.ok, text=self.verdict.text)
        self.say(f"关卡：{self.verdict.text[:600]}")
        note = "\n下面是这些画面，请亲眼核对：看法变了的是不是都变对了，和别人看法不一样的是谁错了。" if self.verdict.picture else ""
        return _content(_short(self.verdict.text) + note, self.verdict.picture)

    def _passed(self) -> bool:
        """Has the program, as it is now, passed the gate?"""
        return bool(self.verdict and self.verdict.ok and self.checked == self.shop.diff())

    def _late(self, end: float) -> bool:
        """Is its time up? Changes that had passed were lost, for nobody had said what became of the messages: twice they had passed just
        before the end, and once the gate, begun in time, had taken longer than the minutes of grace. So the gate is waited for, and the
        grace counts from when it was passed."""
        now = time.time()
        if now <= end or self.checking:
            return False
        return not self._passed() or now > max(end, self.passed) + 60 * GRACE

    def _finish(self, a: dict) -> str:
        ids = {x["id"] for x in self.list}
        given = {x["id"]: x for x in a["answers"] if x["id"] in ids}
        if missing := ids - set(given):
            return f"还没有交代第 {'、'.join(map(str, sorted(missing)))} 条。"
        if self.shop.changed() and not self._passed():
            return "程序改过了，但最后这个样子还没有通过 check。先 check；实在过不了，就把改动还原再 finish。"
        if any(x["done"] for x in given.values()) and not self.shop.changed():
            return "说处理好了，可是程序没有改动。"
        self.answers, self.noticed = given, a.get("noticed") or []
        return "收到，可以结束了。"

    def _server(self):
        def define(name, description, props, fn, required=None):
            @tool(name, description, {"type": "object", "properties": props, "required": list(props) if required is None else required})
            async def handler(args):
                try:
                    out = await anyio.to_thread.run_sync(lambda: fn(args))
                except Exception as e:
                    out = f"出错了：{type(e).__name__}: {e}"
                return out if isinstance(out, dict) else _content(out)

            return handler

        answer = {"type": "object", "properties": {"id": INT, "done": {"type": "boolean"}, "text": {**STR, "description": "给玩家的一句话：改了什么、怎么用；没改就说为什么。只说工具，不提示游戏"}, "cause": {**STR, "description": "给以后的工程师：真正的原因和证据"}}, "required": ["id", "done", "text", "cause"]}
        where = {"run": STR, "t": NUM, "n": INT}
        other = {"type": "object", "properties": {"text": {**STR, "description": "另外发现、这次没处理的程序毛病：看到什么，本来应该怎样"}, **where}, "required": ["text", *where]}
        return create_sdk_mcp_server(
            "shop",
            "1.0.0",
            [
                define("steps", "玩家第 first 到 last 个动作：做了什么、程序回了什么、说了什么。", {"run": STR, "first": INT, "last": INT}, self._steps),
                define("find", "在记录里搜一段字，可以用来找同样的毛病还在哪里出现过。不填 run 就搜全部录像。", {"text": STR, "run": STR}, self._find, ["text"]),
                define("pictures", "录像里 start 到 end 秒的画面，均匀取 count 张（最多 20）。", {"run": STR, "start": NUM, "end": NUM, "count": INT}, self._pictures, ["run", "start", "end"]),
                define("run_script", "运行 scratch/ 里的一个脚本，seconds 最多 180。只能用一个进程，不能开子进程：要看的录像多，就每段抽样，或分几次跑。", {"name": STR, "seconds": INT}, self._script, ["name"]),
                define("usage", "一次录像里玩家用了哪些工具、各几次、花了多久，哪些步骤一再重复。", {"run": STR}, self._usage),
                define("run_tests", "跑测试，可以只跑名字里含 only 的。", {"only": STR}, self._tests, []),
                define("check", "正式的关卡。要一两分钟。outdated 是这个游戏里不再适用的旧测试，一般不用填；只在你有意改掉了那项行为时才写上它的全名。", {"outdated": {"type": "array", "items": STR}}, self._check, []),
                define("finish", "交代每一条的结果。", {"answers": {"type": "array", "items": answer}, "noticed": {"type": "array", "items": other}}, self._finish, ["answers"]),
            ],
        )

    async def _stay_inside(self, data, tool_use_id, context) -> dict:
        """File tools reach the workshop and the recordings, nothing else."""
        a, name = data["tool_input"], data["tool_name"]
        if name not in FILE_TOOLS:
            return {}
        path = a.get("file_path") or a.get("path") or str(self.shop.dir)
        p = Path(path) if Path(path).is_absolute() else Path(data.get("cwd") or self.shop.dir) / path
        p = p.resolve()
        reads = name in ("Read", "Grep", "Glob")
        roots = [self.shop.dir, self.shop.runs] if reads else [self.shop.code, self.shop.scratch]
        pattern = a.get("pattern", "") if name == "Glob" else ""
        if any(p.is_relative_to(r.resolve()) for r in roots) and ".." not in pattern and ":" not in pattern:
            return {}
        why = "只能读工作间和录像。" if reads else "只能改 code/ 和 scratch/ 里的文件。"
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": why}}

    # --- conversation ------------------------------------------------------------
    def _options(self) -> ClaudeAgentOptions:
        return ClaudeAgentOptions(
            model=self.s.model,
            effort=self.s.engineer_effort,
            system_prompt=system_prompt(self.game),
            tools=FILE_TOOLS,
            mcp_servers={"shop": self._server()},
            allowed_tools=["mcp__shop", *FILE_TOOLS],
            strict_mcp_config=True,
            setting_sources=[],
            cwd=str(self.shop.dir),
            hooks={"PreToolUse": [HookMatcher(hooks=[self._stay_inside])]},
            env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
            max_buffer_size=32 << 20,
        )

    async def work(self, past: list[dict] = ()) -> bool:
        """`past`: what was dealt with before. Returns whether there is a change that passed the gate."""
        told = "\n".join(f"- 第 {x['id']} 条（{CALLED[x['kind']]}）：{x['text']}\n  录像 {x.get('run')}，第 {x.get('n')} 个动作，t={x.get('t')}" for x in self.list)
        before = "\n".join(f"- {x['text'][:80]} → {'改了' if x['state'] == 'done' else '没改'}：{(x.get('cause') or x.get('answer') or '')[:300]}" for x in past)
        prompt, end = TASK.format(game=self.shop.game, problems=told, past=before and f"以前处理过的（新的在后）：\n{before}\n\n", begun=_begun(self.shop, self.list)), time.time() + 60 * self.minutes
        self._write("task", text=prompt)
        async with ClaudeSDKClient(self._options()) as client:
            for _ in range(6):
                await client.query(prompt)
                stop = await self._follow(client, end)
                if self.answers or stop:
                    break
                prompt = "还没有用 finish 交代结果。接着做，做完再 finish。"
        self.log.close()
        self.shop.tidy()
        return bool(self.answers) and bool(self.shop.changed())

    async def _follow(self, client: ClaudeSDKClient, end: float) -> str:
        stop = ""
        async for m in client.receive_response():
            if isinstance(m, AssistantMessage):
                for b in m.content:
                    if isinstance(b, TextBlock) and b.text.strip():
                        self._write("say", text=b.text.strip())
                        self.say(b.text.strip())
                    elif isinstance(b, ToolUseBlock):
                        self._write("call", tool=b.name, args=b.input)
                        self.say(f"{b.name.replace('mcp__shop__', '')} " + json.dumps(b.input, ensure_ascii=False).replace(json.dumps(str(self.shop.dir))[1:-1] + "\\\\", "")[:160])
            elif isinstance(m, RateLimitEvent):
                windows = (m.rate_limit_info.raw or {}).get("unifiedWindows") or {}
                used = max((v.get("utilization") or 0 for v in windows.values()), default=0)
                if m.rate_limit_info.status == "rejected" or used >= self.s.usage_stop:
                    stop = f"订阅用量到了 {used:.0%}"
                    await client.interrupt()
            elif isinstance(m, ResultMessage):
                self.cost = m.total_cost_usd or self.cost
                self._write("cost", usd=m.total_cost_usd, usage=m.usage)
                if m.is_error and not stop:
                    stop = str(m.result or m.subtype)
            if not stop and self._late(end):
                stop = f"{self.minutes:g} 分钟用完了"
                await client.interrupt()
        if stop:
            self.say(f"■ 工程师停下：{stop}")
            self._write("stop", why=stop)
        return stop


def _content(text: str, picture=None) -> dict:
    out = [{"type": "text", "text": text}]
    if picture is not None:
        b = io.BytesIO()
        picture.save(b, "PNG")
        out.append({"type": "image", "data": base64.b64encode(b.getvalue()).decode(), "mimeType": "image/png"})
    return {"content": out}


def _short(s: str, most: int = 12000) -> str:
    return s if len(s) <= most else s[: most // 2] + f"\n…（省略 {len(s) - most} 字）…\n" + s[-most // 2 :]


def work(s: Settings, project: Path, problems: list[dict], minutes: float = 60, past: list[dict] = ()) -> tuple[Engineer, bool]:
    """Work through these messages in a copy of the program. The player may be playing meanwhile. Returns the engineer,
    with its answers, and whether it has a change that passed."""
    prepare_auth(s.auth)
    shop = Workshop(project, s.runs_dir, s.game)
    print(f"🔧 工程师开工：{len(problems)} 条留言，工作间 {shop.dir}", flush=True)
    # The player talks on the same screen: mark every line as the engineer's.
    e = Engineer(s, shop, problems, minutes, say=lambda x: print("\n".join(f"   🔧│ {line}" for line in x.strip("\n").splitlines()), flush=True))
    good = anyio.run(e.work, past[-PAST:])
    print(f"🔧 工程师收工：{'有改动要换上' if good else '没有改动'}，按 API 价折合 ${e.cost:.2f}", flush=True)
    return e, good


def _leave(e: Engineer) -> None:
    """The work was not finished, or not swapped in: keep what there is for the next attempt."""
    (e.shop.dir / "unfinished.diff").write_text(e.shop.diff(), encoding="utf-8")
    (e.shop.dir / "unfinished.json").write_text(json.dumps([x["id"] for x in e.list]), encoding="utf-8")


def _begun(shop: Workshop, problems: list[dict]) -> str:
    """What was done before about these messages, brought into the new workshop: by the last unfinished attempt at them (its
    change, its scripts and its last remarks), and by engineers who left a message themselves (all of their scratch)."""
    left = []
    for name in dict.fromkeys(x["shop"] for x in problems if x.get("shop")):
        if (old := shop.dir.parent / name / "scratch").is_dir():
            shutil.copytree(old, shop.scratch / f"from_{name}", dirs_exist_ok=True)
            ids = "、".join(str(x["id"]) for x in problems if x.get("shop") == name)
            left.append(f"第 {ids} 条是以前的工程师留的，他的脚本和没用上的东西都在 scratch/from_{name}/，先看看哪些能用。\n\n")
    ids = {x["id"] for x in problems}
    for note in sorted(shop.dir.parent.glob("*/unfinished.json"), reverse=True):
        if not ids & set(json.loads(note.read_text(encoding="utf-8"))):
            continue
        for f in [*(note.parent / "scratch").glob("*.py"), note.with_suffix(".diff")]:
            shutil.copy2(f, shop.scratch)
        said = "\n".join(x["text"] for x in lab.read(note.with_name("log.jsonl")) if x["type"] == "say")
        left.append(
            "上次有人做过，时间不够没做完。他的改动在 scratch/unfinished.diff（还没用到 code/ 里，也没过关），脚本也在 scratch/。"
            f"先看看哪些能用，别从头再来。他最后说的话：\n{said[-1500:]}\n\n"
        )
        break
    return "".join(left)


def hand_over(e: Engineer, good: bool, problems: Problems) -> Workshop | None:
    """Swap the change in and tell the player what became of its messages. Only while nobody is playing: the player's
    program keeps its own copy of the messages. Returns the workshop if there is something to take back later."""
    if good:
        try:
            e.shop.swap()
        except RuntimeError as why:
            print(f"🔧 没有换上：{why}。这些留言下次再处理。", flush=True)
            _leave(e)
            return None
    if not e.answers:
        problems.tried([x["id"] for x in e.list], TRIES)  # out of time, or the gate was too much
        _leave(e)
    for id, x in e.answers.items():
        problems.close(id, "done" if x["done"] else "declined", x["text"], x["cause"])
        print(f"🔧 第 {id} 条{'已处理' if x['done'] else '没有改'}：{x['text']}", flush=True)
    for x in e.noticed:
        n = problems.add("broken", x["text"], run=x["run"], t=x["t"], n=x["n"], by="engineer", shop=e.shop.dir.name)
        print(f"🔧 另外发现，记为第 {n} 条：{x['text']}", flush=True)
    return e.shop if good else None
