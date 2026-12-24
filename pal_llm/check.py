"""`pal-llm check`: is everything there that a run needs? Each line says what is wrong and what to do about it."""

from __future__ import annotations

import shutil
import sys
import time
from collections.abc import Callable, Iterator

import anyio
import numpy as np

from .config import Settings, prepare_auth

GOOD, NOTE, BAD = "✓", "！", "✗"
GB_PER_HOUR = 0.6  # of recording


def exact(frame: np.ndarray) -> float:
    """Share of pixels in the game's own colours, which are multiples of 4. Smoothing, HDR and colour filters spoil them."""
    return float((frame % 4 == 0).all(2).mean())


def windows() -> tuple[str, str]:
    build = sys.getwindowsversion().build
    return (GOOD, f"Windows 11（{build}）") if build >= 22000 else (BAD, f"Windows 版本 {build}：思考时停住游戏的功能需要 Windows 11（22000 以上）。")


def disk(s: Settings) -> tuple[str, str]:
    s.runs_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(s.runs_dir).free / 1e9
    text = f"磁盘剩 {free:.0f} GB，录像每小时约 {GB_PER_HOUR} GB"
    return (GOOD, text) if free > 20 else (NOTE, text + "，可能不够录很久。")


def game(s: Settings) -> Iterator[tuple[str, str]]:
    from .screen import AlreadyRunning, GameWindow, SingleInstance
    from .vision import to_native

    try:
        one = SingleInstance()
    except AlreadyRunning:
        yield NOTE, "已经有一局在玩，跳过对游戏窗口的检查。"
        return
    try:
        w = GameWindow(s.window_title)
    except RuntimeError as e:
        yield BAD, f"找不到游戏窗口，或者控制不了它。先打开游戏；标题不同就设 PAL_WINDOW_TITLE。（{e}）"
        return
    yield GOOD, f"游戏窗口：{w.title}"
    shots = []
    for _ in range(5):  # one may fall into a fade
        shots.append(w.capture_full())
        time.sleep(0.3)
    width, height = shots[0].size
    if abs(width / height - 4 / 3) > 0.02 or height < 400:
        yield BAD, f"窗口大小是 {width}x{height}。要 4:3，至少 640x480：关掉全屏，把 sdlpal.cfg 里的 WindowWidth / WindowHeight 设成 1024 / 768。"
    else:
        yield GOOD, f"窗口大小 {width}x{height}"
    if max(exact(to_native(x)) for x in shots) < 0.95:
        yield BAD, "画面的颜色和游戏原来的不一样：关掉平滑、HDR（sdlpal.cfg 里 EnableGLSL=0、EnableHDR=0）、滤镜和 Windows 的 HDR。"
    else:
        yield GOOD, "画面颜色没有走样"
    try:
        w.hold()
        time.sleep(0.3)
        w.release()
        yield GOOD, "能停住和放开游戏"
    except RuntimeError as e:
        yield BAD, f"停不住游戏：{e}"
    yield sound(w.pid)
    del one


def sound(pid: int) -> tuple[str, str]:
    from . import sound as snd

    try:
        snd.com_here()
        if snd.sliders(pid):
            return GOOD, "能录到游戏的声音"
    except Exception as e:
        return NOTE, f"录不了声音（{type(e).__name__}: {e}），录像会没有声音。"
    return NOTE, "游戏还没有出过声。进到有音乐的画面再查一次；一直这样就看看游戏里是不是关了声音。"


async def _hello(s: Settings) -> tuple[str, str]:
    from claude_agent_sdk import ClaudeAgentOptions, RateLimitEvent, ResultMessage, query

    used, answer = {}, None
    options = ClaudeAgentOptions(model=s.model, effort="low", system_prompt="只回答一个字。", tools=[], setting_sources=[], max_turns=1)
    async for m in query(prompt="在吗？", options=options):
        if isinstance(m, RateLimitEvent):
            used = {k: v.get("utilization") or 0 for k, v in ((m.rate_limit_info.raw or {}).get("unifiedWindows") or {}).items()}
        elif isinstance(m, ResultMessage):
            answer = m
    if answer is None or answer.is_error:
        return BAD, f"{s.model} 没有回话：{answer and (answer.result or answer.subtype)}"
    plan = "，订阅用量 " + "，".join(f"{k} {v:.0%}" for k, v in used.items()) if used else ""
    full = used and max(used.values()) >= s.usage_stop
    return (NOTE if full else GOOD), f"{s.model} 能用（{'订阅' if s.auth == 'subscription' else 'API'}）{plan}" + (f"。已经超过上限 {s.usage_stop:.0%}，一开始就会停。" if full else "")


def claude(s: Settings) -> tuple[str, str]:
    try:
        prepare_auth(s.auth)
        return anyio.run(_hello, s)
    except (Exception, SystemExit) as e:
        how = "先装好 Claude Code，运行 claude，用 /login 登录" if s.auth == "subscription" else "在 .env 里填 ANTHROPIC_API_KEY"
        return BAD, f"Claude 用不了：{type(e).__name__}: {e}。{how}。"


def check(s: Settings, say: Callable[[str], None] = print) -> bool:
    """Go through everything; returns whether a run can start."""

    def steps() -> Iterator[tuple[str, str]]:
        yield windows()
        yield disk(s)
        yield from game(s)
        yield claude(s)

    well = True
    for mark, text in steps():
        say(f"{mark} {text}")
        well = well and mark != BAD
    say("\n可以开始：uv run pal-llm run" if well else "\n先把打 ✗ 的解决掉，再查一次。")
    return well
