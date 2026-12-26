"""GPT and Gemini at the table: their makers' programs are played by fake_mind.py, everything on our side is real."""

import json
import sys
from pathlib import Path

import anyio
import pytest
from claude_agent_sdk import AssistantMessage, RateLimitEvent, ResultMessage, TextBlock, ThinkingBlock, UserMessage, tool

from pal_llm import agent, minds
from pal_llm.config import Settings

PICTURE = {"type": "image", "data": "aGFsbG8=", "mimeType": "image/png"}


@tool("look", "看", {"type": "object", "properties": {"why": {"type": "string"}}, "required": ["why"]})
async def look(args):
    return {"content": [{"type": "text", "text": f"看到了：{args['why']}"}, PICTURE]}


@pytest.fixture(params=["codex", "agy"])
def who(request):
    return request.param


@pytest.fixture
def mind(who, tmp_path, monkeypatch):
    monkeypatch.setattr(minds, "program", lambda maker: who)
    m = minds.client("gpt-9" if who == "codex" else "gemini-9", "low", "说明", [look], tmp_path / "mind")
    m.command = [sys.executable, str(Path(__file__).with_name("fake_mind.py")), who]
    return m


def talk(mind, *prompts, cut=False):
    """What comes back for each prompt."""

    async def go():
        answers = []
        with anyio.fail_after(40):
            async with mind:
                for p in prompts:
                    await mind.query(p)
                    answers.append([])
                    async for m in mind.receive_response():
                        answers[-1].append(m)
                        if cut and isinstance(m, UserMessage) and p == "play":
                            await mind.interrupt()
        return answers

    return anyio.run(go)


def said(messages):
    return [b.text for m in messages if isinstance(m, AssistantMessage) for b in m.content if isinstance(b, TextBlock)]


def test_the_model_sees_the_picture_and_the_text_of_an_action(mind, who):
    (answer,) = talk(mind, "play")
    end = answer[-1]
    assert isinstance(end, ResultMessage) and not end.is_error and end.usage["totalTokens"] >= 7
    assert sum(isinstance(m, UserMessage) for m in answer) == 2  # one for every action, as with Claude
    (last,) = said(answer)
    if who == "codex":
        first, second = json.loads(last)
        assert first == [True, "看到了：看", "data:image/png;base64,"]
        assert not second[0] and "why" in second[1]  # a call that does not fit is answered, not run
        assert any(isinstance(b, ThinkingBlock) for m in answer if isinstance(m, AssistantMessage) for b in m.content)
    else:  # no picture in the result of the tool, but in the message right after it
        step = [["run_command", "no"], ["mcp_pal_look", "yes"], ["看到了：看", minds.PICTURE_COMES], [minds.AFTER, "image/png"]]
        assert json.loads(last) == [[minds.WARM_UP], ["play"], *step, *step]


def test_after_an_interruption_the_conversation_goes_on(mind, who):
    first, second = talk(mind, "play", "tell me", cut=True)
    assert first[-1].is_error and first[-1].subtype == "interrupted" and sum(isinstance(m, UserMessage) for m in first) == 1
    if who == "codex":
        assert said(second) == ["heard tell me"]
    else:  # the picture that was still on its way comes with the next message, whatever that is
        assert second and not mind.pictures


def test_a_plan_that_is_used_up_is_reported(mind):
    (answer,) = talk(mind, "limit")
    assert [m.rate_limit_info.status for m in answer if isinstance(m, RateLimitEvent)] == ["rejected"] and answer[-1].is_error


def test_a_program_that_dies_does_not_leave_us_waiting(mind):
    async def go():
        with anyio.fail_after(20):
            async with mind:
                await mind.tell({"method": "die", "params": {}})
                await mind.query("play")
                async for _ in mind.receive_response():
                    pass

    with pytest.raises(ConnectionError, match="自己退出了"):
        anyio.run(go)


def test_names():
    assert [minds.maker(m) for m in ("claude-opus-5-6", "gpt-6-luna", "gemini-helium")] == ["claude", "gpt", "gemini"]
    with pytest.raises(SystemExit):
        minds.maker("llama")
    names = {("gemini-helium", "low"): "gemini-helium-low", ("gemini-4-neon-high", "low"): "gemini-4-neon-high"}
    for (model, effort), full in names.items():
        a = minds.Antigravity.__new__(minds.Antigravity)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(minds, "program", lambda who: "agy")
            a.__init__(model, effort, "", [], Path("."))
        assert a.model == full


def test_the_player_takes_the_one_that_fits_the_model(monkeypatch, tmp_path):
    p = agent.Player.__new__(agent.Player)
    p.s, p.system_prompt = Settings(state_dir=tmp_path, runs_dir=tmp_path), ""
    p.box = type("Box", (), {"session": 1, "offers": lambda self: [look]})()
    p.log = type("Log", (), {"dir": tmp_path})()
    monkeypatch.setattr(p, "_options", lambda: "options", raising=False)
    monkeypatch.setattr(agent, "ClaudeSDKClient", lambda o: o)
    monkeypatch.setattr(minds, "program", lambda who: who)
    kinds = []
    for p.s.model in ("claude-opus-5-6", "gpt-6-luna", "gemini-helium"):
        kinds.append(p._client())
    assert kinds[0] == "options" and isinstance(kinds[1], minds.Codex) and isinstance(kinds[2], minds.Antigravity)
