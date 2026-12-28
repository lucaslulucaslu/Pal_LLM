"""The run: one conversation after another, each picking up from what the one before hands over.
A conversation that has handed over brings the journal up to date while the next one already plays.

Claude plays through the Claude Agent SDK, which signs in with the Claude subscription on this PC, or with
ANTHROPIC_API_KEY when auth is "api"; for GPT and Gemini see minds.py. The model gets our game tools and nothing else.
"""

from __future__ import annotations

import shutil
import time

import anyio
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    RateLimitEvent,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    UserMessage,
)

from . import archive, games, minds, monitors
from .config import Settings, prepare_auth
from .journal import Journal
from .language import say, use
from .problems import Problems
from .prompts import CARRY_ON, HAND_OVER, NEW_GAME, OPENING, THINKING, TIDY, system_prompt
from .recorder import Recorder, RunLog
from .screen import GameWindow, SingleInstance
from .shortcuts import Shortcuts
from .sign import Sign
from .tools import Toolbox

TIDY_WITHIN = 400  # seconds for bringing the journal up to date


class Player:
    def __init__(self, s: Settings):
        self.s = s
        self.game = games.load(s.game)
        use(self.game.language)
        kind = self.game.kit()
        self._instance = SingleInstance(s.seat)
        self.window = GameWindow(s.title(self.game.window), kind.native, self.game.input)
        s.state_dir.mkdir(parents=True, exist_ok=True)
        self.kit = kind(self.window, self.game, s.state_dir)
        self.journal = Journal(s.state_dir / "journal.json", kind.sections)
        self.log = RunLog(s.runs_dir)
        self.recorder = Recorder(self.window, self.kit, self.log) if s.record else None
        self.system_prompt = system_prompt(self.game)
        shortcuts, problems = Shortcuts(s.state_dir / "shortcuts.json"), Problems(s.state_dir / "problems.jsonl")
        self.box = Toolbox(self.kit, self.journal, self.log, s.session_actions, shortcuts, problems)
        self.started = time.time()
        self.costs: dict[int, float] = {}  # by conversation
        self.stop_reason = ""
        self.stop_file = s.state_dir / "stop"  # made by `pal-llm stop`
        self.stop_file.unlink(missing_ok=True)

    # --- limits --------------------------------------------------------------
    def _check_limits(self) -> None:
        s = self.s
        if s.max_actions and self.box.actions >= s.max_actions:
            self._stop(f"{s.max_actions} actions done", as_planned=True)
        if s.max_minutes and time.time() - self.started - self.window.hands.waited >= s.max_minutes * 60:
            self._stop(f"{s.max_minutes:g} minutes are up", as_planned=True)
        if self.stop_file.exists():
            self.stop_file.unlink()
            self._stop("asked to stop")
        if self.box.ended:
            self._stop(self.box.ended)

    def _stop(self, why: str, as_planned: bool = False) -> None:
        if not self.stop_reason:
            self.stop_reason = why
            self.box.close()
            self.log.write("stop", why=why, as_planned=as_planned)
            print(f"\n■ 准备停止：{why}", flush=True)

    def _on_rate_limit(self, info) -> None:
        windows = (info.raw or {}).get("unifiedWindows") or {}
        used = {k: v.get("utilization") or 0 for k, v in windows.items()}
        if used:
            print("    订阅用量：" + "，".join(f"{k} {v:.0%}" for k, v in used.items()), flush=True)
            self.log.write("usage", plan=used)
        if info.status == "rejected":
            reset = time.strftime("%m-%d %H:%M", time.localtime(info.resets_at)) if info.resets_at else "?"
            self._stop(f"the plan limit is used up until {reset}")
        elif used and self.s.auth == "subscription" and max(used.values()) >= self.s.usage_stop:
            self._stop(f"plan usage reached {max(used.values()):.0%} (limit set to {self.s.usage_stop:.0%})")

    def _save_at_end(self) -> None:
        self.box.settle()
        if not self.window.gone:
            self.kit.finish()

    # --- conversations ---------------------------------------------------------
    def _options(self) -> ClaudeAgentOptions:
        return ClaudeAgentOptions(
            model=self.s.model,
            effort=self.s.effort,
            thinking={"type": "adaptive", "display": "summarized"},  # only what we get to see changes, for the recording
            system_prompt=self.system_prompt,
            tools=[],  # no shell, no files, no web: only the game
            mcp_servers={"pal": self.box.server()},
            allowed_tools=["mcp__pal"],
            strict_mcp_config=True,
            setting_sources=[],
            cwd=str(self.log.dir),
            env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
            max_buffer_size=32 << 20,  # the default 1 MiB is too small for a large map picture
        )

    def _client(self):
        s = self.s
        if minds.maker(s.model) == "claude":
            return ClaudeSDKClient(self._options())
        return minds.client(s.model, s.effort, self.system_prompt, self.box.offers(), self.log.dir / "mind" / f"{self.box.session:03d}")

    async def _conversation(self, handover: str, *, task_status=anyio.TASK_STATUS_IGNORED) -> None:
        """Play until the conversation is full. "Started" once it has handed over: the next one may play from then on."""
        self.box.new_session()
        n, notes, place = self.box.session, self.box.notes, self.kit.opening()
        prompt = say(OPENING).format(
            handover=f"# {say('上一段对话的交接', 'Handover from the last conversation')}\n{handover}\n\n" if handover else "",
            journal=self.journal.render(),
            tools="".join(f"# {head}\n{text}\n\n" for head, text in ((say("你做的快捷动作", "Shortcuts you have made"), self.box.shortcuts.render()), (say("工程师的回话", "Answers from the engineer"), self.box.problems.news())) if text),
            place=f"# {say('你在哪里', 'Where you are')}\n{place}\n\n" if place else "",
            start=say(CARRY_ON) if handover or not self.kit.fresh() or any(self.journal.sections.values()) else self.game.start or say(NEW_GAME),
        )
        idle, handed_over = 0, False
        try:
            async with self._client() as client:
                if hasattr(client, "plan") and (event := await client.plan()):  # Claude tells by itself
                    self._on_rate_limit(event.rate_limit_info)
                while True:
                    before = self.box.actions
                    await self._turn(client, n, prompt)
                    if self.stop_reason and self.kit.wrap_up and not self.box.think_first:
                        self.box.over = True  # it was told that the time is up, and has seen to it
                    if self.box.full:
                        break
                    idle = idle + 1 if self.box.actions == before else 0
                    if idle >= 3:
                        raise RuntimeError("The model stopped acting.")
                    prompt, self.box.think_first = self.box.think_first or say("继续玩。", "Play on."), ""
                said = await self._turn(client, n, say(HAND_OVER), playing=False)
                self.box.tidying += 1
                handed_over = True
                task_status.started(said)
                with anyio.fail_after(TIDY_WITHIN):
                    await self._turn(client, n, say(TIDY).format(sizes=self.journal.sizes(), news=notes.news()), playing=False, aside=True)
        except Exception as e:
            if not handed_over:
                raise
            self.log.write("error", text=f"journal: {type(e).__name__}: {e}")  # the game goes on without it
            print(f"\n!! 上一段对话没有整理完笔记本：{type(e).__name__}: {e}", flush=True)
        finally:
            self.box.tidying -= handed_over

    async def _turn(self, client: ClaudeSDKClient, n: int, prompt: str, playing: bool = True, aside: bool = False) -> str:
        """Send one message to conversation `n` and follow the model until it finishes, until a limit is reached, or
        until there is something to think over first. Returns its last words. `aside`: another one is playing meanwhile."""
        said, interrupted = "", False

        def note(kind: str, text: str) -> None:
            self.log.write("aside" if aside else kind, text=text, **({"kind": kind} if aside else {}))

        note("user", prompt)
        await client.query(prompt)
        async for m in client.receive_response():
            self._check_limits()
            if isinstance(m, AssistantMessage):
                for b in m.content:
                    if isinstance(b, ThinkingBlock) and b.thinking.strip():
                        note("think", b.thinking.strip())
                    if isinstance(b, TextBlock) and b.text.strip():
                        said = b.text.strip()
                        note("say", said)
                        print(f"\n{'📓' if aside else '💬'} {said}", flush=True)
            elif isinstance(m, RateLimitEvent):
                self._on_rate_limit(m.rate_limit_info)
            elif isinstance(m, ResultMessage):
                self.costs[n] = m.total_cost_usd or 0
                self.log.write("cost", session_cost=m.total_cost_usd, usage=m.usage, error=m.is_error or None)
                if m.is_error and not interrupted:
                    raise RuntimeError(f"{m.subtype}: {m.result or m.errors}")
            # A UserMessage here carries a tool result, so the last action is complete.
            if isinstance(m, UserMessage) and (self.box.full or self.box.think_first) and playing and not interrupted:
                interrupted = True
                await client.interrupt()
        return said

    async def play(self) -> None:
        s = self.s
        print(f"{self.game.name} · 窗口 {self.window.title!r} · {s.model} · {s.effort} · {'订阅' if s.auth == 'subscription' else 'API'} · 日志 {self.log.dir}")
        self.log.write("run", game=s.game, model=s.model, effort=s.effort, auth=s.auth, system_prompt=self.system_prompt, words=self.kit.words, tools=self.box.labels(), notes=self.journal.titles())
        self.log.write("journal", changed=None, sections=dict(self.journal.sections))
        if self.recorder:
            self.recorder.start()
        # Maps and notes as they were: whoever looks into the recording later needs them.
        shutil.copytree(s.state_dir, self.log.dir / "state_before", ignore=shutil.ignore_patterns("backup*", "v2"), dirs_exist_ok=True)
        if self.game.sign:
            self.window.sign = Sign(self.window.hwnd, say(THINKING))
        self.window.hands.come_forward()
        self.kit.pause()
        handover_path, failures = s.state_dir / "handover.txt", 0
        handover = handover_path.read_text(encoding="utf-8") if handover_path.exists() else ""
        async with anyio.create_task_group() as conversations:  # not left before the last one has tidied up
            while not self.stop_reason:
                try:
                    handover = await conversations.start(self._conversation, handover)
                    failures = 0
                except Exception as e:  # connection or service trouble: start a fresh conversation
                    failures += 1
                    self.log.write("error", text=f"{type(e).__name__}: {e}")
                    print(f"\n!! 对话中断：{type(e).__name__}: {e}", flush=True)
                    broke_off = say("（写完这份交接之后的那段对话中断了，它最后的动作是：", "(The conversation after this handover broke off. Its last actions were:")
                    handover = f"{handover}\n\n{broke_off}\n{self.box.recent_actions()}{say('）', ')')}"
                    if failures >= 3 or self.stop_reason:
                        break
                    await anyio.sleep(10 * failures)
                handover_path.write_text(handover, encoding="utf-8")
                print(f"\n── 换对话 · 共 {self.box.actions} 个动作 · {(time.time() - self.started) / 60:.0f} 分钟" + (f" · 按 API 价折合 ${cost:.2f}" if (cost := sum(self.costs.values())) else ""), flush=True)
        await anyio.to_thread.run_sync(self._save_at_end)
        print(f"\n已停止：{self.stop_reason or 'too many failures'}")


def run(s: Settings) -> None:
    prepare_auth(s.auth)
    monitors.keep_awake()
    monitors.stay_lit()
    player = Player(s)
    try:
        anyio.run(player.play)
    except KeyboardInterrupt:
        player.kit.remember()
        print("\n已手动停止。")
    finally:
        if not player.window.gone:
            player.window.release()
        if sign := getattr(player.window, "sign", None):
            sign.close()
        if player.recorder:
            player.recorder.stop()
            archive.start(s, player.log.dir.name)
