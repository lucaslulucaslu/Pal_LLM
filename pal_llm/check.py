"""`pal-llm check`: is everything there that a run needs? Each line says what is wrong and what to do about it."""

from __future__ import annotations

import shutil
import sys
import time
from collections.abc import Callable, Iterator

import anyio

from . import games
from .config import Settings, prepare_auth

GOOD, NOTE, BAD = "✓", "！", "✗"
GB_PER_HOUR = 1.5  # of recording, at most; pixel graphics need less
GB_PER_HOUR_FILM = 4  # with `film` in game.toml


def windows() -> tuple[str, str]:
    build = sys.getwindowsversion().build
    return (GOOD, f"Windows 11（{build}）") if build >= 22000 else (BAD, f"Windows 版本 {build}：思考时停住游戏的功能需要 Windows 11（22000 以上）。")


def disk(s: Settings) -> tuple[str, str]:
    s.runs_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(s.runs_dir).free / 1e9
    text = f"磁盘剩 {free:.0f} GB，录像每小时最多约 {GB_PER_HOUR_FILM if games.load(s.game).film else GB_PER_HOUR} GB"
    return (GOOD, text) if free > 20 else (NOTE, text + "，可能不够录很久。")


def game(s: Settings) -> Iterator[tuple[str, str]]:
    from .screen import AlreadyRunning, GameWindow, SingleInstance

    info = games.load(s.game)
    kind = info.kit()
    try:
        one = SingleInstance(s.seat)
    except AlreadyRunning:
        yield NOTE, "已经有一局在玩，跳过对游戏窗口的检查。"
        return
    try:
        w = GameWindow(s.title(info.window), kind.native, info.input)
    except RuntimeError as e:
        yield BAD, f"找不到游戏窗口，或者控制不了它。先打开游戏；标题不同就改 games/{s.game}/game.toml 里的 window。（{e}）"
        return
    yield GOOD, f"游戏窗口：{w.title}"
    shots = []
    for _ in range(5):  # one may fall into a fade
        shots.append(w.capture())
        time.sleep(0.3)
    for well, text in kind.check(shots, w.capture_full().size):
        yield GOOD if well else BAD, text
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
        if levels := [snd.read(x) for x in snd.sliders(pid)]:
            if all(mute or not level for level, mute in levels) or _heard(snd.Tap(pid)):  # a run turns a muted slider up a little by itself
                return GOOD, "能录到游戏的声音"
            return NOTE, "游戏连着两秒没有出声。它此刻要是该有音乐，就是窗口不在最前面时会自己静音，录像会没有声音：看看游戏设置里有没有“后台播放声音”。虚幻引擎的游戏可以在它的 Engine.ini 里加 [Audio] 和 UnfocusedVolumeMultiplier=1.0。"
    except Exception as e:
        return NOTE, f"录不了声音（{type(e).__name__}: {e}），录像会没有声音。"
    return NOTE, "游戏还没有出过声。进到有音乐的画面再查一次；一直这样就看看游戏里是不是关了声音。"


def _heard(tap, seconds: float = 2.0) -> bool:
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            if any(x.any() for _, x in tap.packets()):
                return True
            time.sleep(0.005)
        return False
    finally:
        tap.close()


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
    return _usable(s, used, "订阅" if s.auth == "subscription" else "API")


async def _hello_other(s: Settings) -> tuple[str, str]:
    """Can GPT or Gemini play? It has to read a number off a picture and call one of our tools."""
    import random
    import tempfile
    from pathlib import Path

    from claude_agent_sdk import ResultMessage, tool
    from PIL import Image, ImageDraw

    from . import minds, pictures

    number, seen = random.randint(1000, 9999), []

    @tool("show", "给你看一张画面。", {"type": "object", "properties": {}})
    async def show(args):
        img = Image.new("RGB", (1280, 720), (40, 90, 60))
        ImageDraw.Draw(img).text((500, 320), str(number), font=pictures.font(72), fill=(255, 255, 255))
        return {"content": [{"type": "text", "text": "画面来了。"}, pictures.content(*pictures.encode(img))]}

    @tool("answer", "报告画面里的数字。", {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]})
    async def answer(args):
        seen.append(args["number"])
        return {"content": [{"type": "text", "text": "好，到此为止。"}]}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        async with minds.client(s.model, "low", "用 show 看画面，再用 answer 报告里面的四位数，然后结束。", [show, answer], Path(folder)) as mind:
            event = await mind.plan()
            await mind.query("开始。")
            async for m in mind.receive_response():
                if isinstance(m, ResultMessage) and m.is_error:
                    return BAD, f"{s.model} 出错了：{m.result}"
    if seen != [number]:
        return BAD, f"{s.model} 没有看清画面：上面是 {number}，它报告的是 {seen or '（什么也没报告）'}。"
    used = {k: v["utilization"] for k, v in event.rate_limit_info.raw["unifiedWindows"].items()} if event else {}
    return _usable(s, used, "订阅")


def _usable(s: Settings, used: dict[str, float], how: str) -> tuple[str, str]:
    plan = "，订阅用量 " + "，".join(f"{k} {v:.0%}" for k, v in used.items()) if used else ""
    full = used and max(used.values()) >= s.usage_stop
    return (NOTE if full else GOOD), f"{s.model} 能用（{how}）{plan}" + (f"。已经超过上限 {s.usage_stop:.0%}，一开始就会停。" if full else "")


def mind(s: Settings) -> tuple[str, str]:
    """Whoever is to play."""
    from . import minds

    who = minds.maker(s.model)
    if who == "claude":
        return claude(s)
    try:
        return anyio.run(_hello_other, s)
    except Exception as e:
        return BAD, f"{s.model} 用不了：{type(e).__name__}: {e}。登录过期的话，运行一次 {minds.LOGIN[who]}。"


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
        yield mind(s)

    well = True
    for mark, text in steps():
        say(f"{mark} {text}")
        well = well and mark != BAD
    say(f"\n可以开始：uv run pal-llm --game {s.game} run" if well else "\n先把打 ✗ 的解决掉，再查一次。")
    return well
