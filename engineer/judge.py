"""Somebody else's eyes: a model that knows nothing about the engineer's work answers questions about pictures.

For a new game there are no old tests and no old opinion to compare with. So whatever the program claims to recognise is
put as a question, with pictures from the recordings, to a fresh conversation that never hears what the program says."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import anyio
import numpy as np
from PIL import Image

from pal_llm.config import Settings
from pal_llm.pictures import content, encode, fit

AGREE = 0.9  # share of the pictures on which program and judge must say the same
LEAST = 10  # pictures a judgement needs
MOST = 24  # pictures for one question
BATCH = 12  # pictures in one message
UNCLEAR = 1 / 3  # if the judge cannot tell more often than this, the question is no good

ASK = """\
下面是同一个电脑游戏的 {n} 张截图，按顺序编号 1 到 {n}。请逐张回答这些问题：

{questions}

只看图说话，每张图单独判断。看不出来就答 null。只输出一个 JSON 对象，不要写别的，格式：
{{"1": {{{example}}}, "2": {{…}}, …}}"""

Judge = Callable[[dict[str, str], list[np.ndarray]], list[dict]]  # questions, pictures → answers for each picture


def model_judge(s: Settings) -> Judge:
    def judge(questions: dict[str, str], pictures: list[np.ndarray]) -> list[dict]:
        out: list[dict] = []
        for i in range(0, len(pictures), BATCH):
            out += anyio.run(_ask, s, questions, pictures[i : i + BATCH])
        return out

    return judge


async def _ask(s: Settings, questions: dict[str, str], pictures: list[np.ndarray]) -> list[dict]:
    text = ASK.format(n=len(pictures), questions="\n".join(f"- {k}：{q}" for k, q in questions.items()), example=", ".join(f'"{k}": …' for k in questions))
    parts: list[dict] = [{"type": "text", "text": text}]
    for i, p in enumerate(pictures, 1):
        c = content(*encode(fit(Image.fromarray(p), (1280, 960)), exact=False))
        parts += [{"type": "text", "text": f"第 {i} 张"}, {"type": "image", "source": {"type": "base64", "media_type": c["mimeType"], "data": c["data"]}}]
    return read_answer(await _reply(s, "你仔细看图，如实回答。", parts, "low"), len(pictures))


async def _reply(s: Settings, role: str, parts: list[dict], effort: str) -> str:
    """What a fresh conversation without any tools says to this."""
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage

    async def message():
        yield {"type": "user", "message": {"role": "user", "content": parts}}

    options = ClaudeAgentOptions(model=s.model, effort=effort, system_prompt=role, tools=[], setting_sources=[], max_buffer_size=32 << 20)
    answer = ""
    async with ClaudeSDKClient(options) as client:
        await client.query(message())
        async for m in client.receive_response():
            if isinstance(m, ResultMessage):
                if m.is_error:
                    raise RuntimeError(f"the judge did not answer: {m.result or m.subtype}")
                answer = m.result or ""
    return answer


BLAME = """\
一个玩游戏的 AI 用一套程序做工具。这套程序刚换上一处改动，换上之后的一段里，原有的工具没办成的次数或者玩家的抱怨比换之前明显多。\
请你决定要不要把这处改动退回去。

只有一种情况该退：它弄坏了原来好用的东西，或者新东西根本没法用，玩家有它还不如没有它。
下面这些都不该退：
- 和改动不相干，只是碰上了不同的情形，比如打首领、剧情里不能存档，或者玩家有意打开一个列表来看；
- 只是报得更老实了：以前没办成也不说，现在说了。比如让人走 40 步，走到墙边停下，本来就是玩家要的；
- 有毛病，但玩家一直在用，多数时候帮上了忙。毛病会另外交给工程师去修。

# 改动
{diff}

# 每件工具用了几次、其中几次报告没办成
换之前：{before}
换之后：{after}

# 换之后没办成的动作和玩家的抱怨
{failures}

要对着改动的代码想清楚它管到哪里。拿不准就退。\
只输出一个 JSON 对象，不要写别的：{{"take_back": true 或 false, "why": "一句话，说是哪一件、为什么"}}"""


def spoiled(s: Settings, diff: str, before: str, after: str, failures: str) -> tuple[bool, str]:
    """Is the player worse off with this change than without it? Without a clear answer: yes."""
    try:
        question = BLAME.format(diff=diff, before=before, after=after, failures=failures)
        text = anyio.run(_reply, s, "你判断一处程序改动该不该退回，如实回答。", [{"type": "text", "text": question}], "medium")
        given = json.loads(re.search(r"\{.*\}", text, re.S).group())
        return given["take_back"] is not False, str(given.get("why", ""))
    except Exception as e:  # no connection, or no answer that can be read
        return True, f"没能问清（{type(e).__name__}）"


def read_answer(text: str, n: int) -> list[dict]:
    found = re.search(r"\{.*\}", text, re.S)
    given = json.loads(found.group()) if found else {}
    return [given.get(str(i)) or {} for i in range(1, n + 1)]


def same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b
    x, y = (re.sub(r"[\s，。、：:,.!！?？…\"“”'‘’\-—]", "", str(v)).lower() for v in (a, b))
    if x == y:
        return True
    return len(x) >= 6 and SequenceMatcher(None, x, y, autojunk=False).ratio() >= 0.85  # a long text with a letter misread


@dataclass
class Opinion:
    ok: bool = True
    lines: list[str] = field(default_factory=list)
    wrong: list[tuple[str, tuple]] = field(default_factory=list)  # (what about it, (run, t))


def spread(seen: list[tuple[tuple, object]], attempt: int) -> list[tuple[tuple, object]]:
    """Pictures for one question: evenly from all the answers the program gives, other ones in every attempt."""
    by = defaultdict(list)
    for where, value in seen:
        if value is not None:
            by[json.dumps(value, ensure_ascii=False)].append((where, value))
    rng = random.Random(attempt)
    groups = sorted(by.values(), key=len, reverse=True)
    for g in groups:
        rng.shuffle(g)
    out = []
    while len(out) < MOST and any(groups):
        out += [g.pop() for g in groups if g][: MOST - len(out)]
    return out


def compare(judge: Judge, questions: dict[str, str], seen: dict[str, list[tuple[tuple, object]]], picture: Callable[[tuple], np.ndarray], attempt: int, settled: tuple[str, ...] = ()) -> Opinion:
    """`seen`: for each question (where, what the program says) for many pictures. Does somebody else see the same?
    `settled`: questions the program has answered before, so it need not be shown again that it knows both a yes and a no."""
    out, chosen = Opinion(), {}
    for k, all_ in seen.items():
        kinds = {json.dumps(v, ensure_ascii=False) for _, v in all_ if v is not None}
        chosen[k] = spread(all_, attempt)
        if k not in settled and (len(chosen[k]) < LEAST or len(kinds) < 2):
            out.ok = False
            out.lines.append(f"{k}：没法核对。抽到的 {len(all_)} 张画面里程序只给出 {'、'.join(sorted(kinds)) or '看不出'}，要至少两种答案、{LEAST} 张画面。录像里还没有的情况，先别做。")
    if not out.ok:
        return out
    # The same picture serves several questions.
    places = list(dict.fromkeys(where for c in chosen.values() for where, _ in c))
    random.Random(attempt).shuffle(places)  # in no telling order
    answers = dict(zip(places, judge(questions, [picture(p) for p in places])))
    for k, c in chosen.items():
        told = [(where, mine, answers[where].get(k)) for where, mine in c]
        clear = [x for x in told if x[2] is not None]
        good = [x for x in clear if same(x[1], x[2])]
        share = len(good) / max(1, len(clear))
        if len(clear) < (1 - UNCLEAR) * len(told):
            out.ok = False
            out.lines.append(f"{k}：{len(told)} 张里有 {len(told) - len(clear)} 张别人看了也说不准，把 facts 里的问题写得更清楚，或者换一个看得出来的判断。")
        else:
            out.ok = out.ok and share >= AGREE
            out.lines.append(f"{k}：和另一双眼睛核对了 {len(clear)} 张，{len(good)} 张一致（要 {AGREE:.0%}）。")
        for where, mine, other in clear:
            if not same(mine, other):
                out.wrong.append((f"{k}：程序说 {mine}，别人看是 {other}", where))
    return out
