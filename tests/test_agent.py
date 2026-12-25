"""Conversations: how one takes over from another, and what they do to the journal. The model is played by a script."""

import anyio
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, UserMessage
from fake_window import FakeWindow

from pal_llm import agent
from pal_llm.config import Settings
from pal_llm.controls import Hands
from pal_llm.games import GameInfo
from pal_llm.journal import Journal, Notes
from pal_llm.kit import Kit
from pal_llm.prompts import CONTROLS_OFF, GAME_CLOSED, HAND_OVER
from pal_llm.recorder import RunLog
from pal_llm.tools import Toolbox


@pytest.fixture
def player(tmp_path, monkeypatch):
    """A player whose conversations are functions: script(client, prompt), called once for every message sent."""
    p = agent.Player.__new__(agent.Player)
    p.s = Settings(state_dir=tmp_path / "state", runs_dir=tmp_path / "runs", max_minutes=0, max_actions=0)
    p.window, p.game, p.system_prompt = FakeWindow(), GameInfo("fake", "假游戏", "Fake"), ""
    p.kit = Kit(p.window, p.game)
    p.kit.wrap_up = 0
    p.journal, p.log, p.recorder = Journal(tmp_path / "journal.json"), RunLog(tmp_path / "runs"), None
    p.box = Toolbox(p.kit, p.journal, p.log, 3)
    p.started, p.costs, p.stop_reason, p.stop_file = 0.0, {}, "", tmp_path / "stop"
    p.s.state_dir.mkdir()
    p.clients, p.saved = [], []
    p._save_at_end = lambda: p.saved.append(dict(p.journal.sections))

    class Client:
        def __init__(self, options):
            self.options, self.sent, self.cut, self.error = options, [], [], False
            self.tools = {}
            p.clients.append(self)

        async def __aenter__(self): return self  # fmt: skip
        async def __aexit__(self, *a): ...
        async def interrupt(self): self.cut.append(len(self.sent))  # fmt: skip
        async def query(self, prompt): self.sent.append(prompt)  # fmt: skip

        async def receive_response(self):
            said = await p.script(self, self.sent[-1])
            yield UserMessage(content="")
            yield AssistantMessage(content=[TextBlock(said or "……")], model="")
            yield ResultMessage(subtype="success", duration_ms=0, duration_api_ms=0, is_error=self.error, num_turns=1, session_id="", total_cost_usd=1.0, usage={}, result="")

    # What the server is made of, to be called without a server.
    monkeypatch.setattr("pal_llm.tools.create_sdk_mcp_server", lambda name, version, tools: {t.name: t.handler for t in tools})
    monkeypatch.setattr(p, "_options", lambda: p.box.server())
    monkeypatch.setattr(agent, "ClaudeSDKClient", Client)
    return p


def text(reply: dict) -> str:
    return reply["content"][0]["text"]


async def play(client, times=3):
    for _ in range(times):
        await client.options["look"]({"why": "看看"})


def test_the_question_reaches_the_player_as_a_message(player):
    """The turn is cut short, and the next message is the question, not "carry on"."""

    async def script(client, prompt):
        client.error = len(client.sent) == 1  # a turn that was cut short counts as failed
        if len(client.sent) < 4:
            await play(client, 1)
        if len(client.sent) == 1:
            player.box.think_first = "想一想"

    player.script = script
    anyio.run(player._conversation, "")
    sent = player.clients[0].sent
    assert sent[1:4] == ["想一想", "继续玩。", HAND_OVER] and sent[4].startswith("交接已经送到") and player.clients[0].cut == [1, 3]


def test_the_next_one_plays_while_the_last_one_tidies_the_journal(player):
    player.journal.write("quest", "找灵珠\n问掌柜")
    seen = []

    async def script(client, prompt):
        first, me = client is player.clients[0], client.options
        if prompt == HAND_OVER:
            return "交给你了"
        if prompt.startswith("交接已经送到"):
            if first:
                while not seen:  # the next one is at it already
                    await anyio.sleep(0.01)
                seen.append(text(await me["look"]({"why": "再看一眼"})))
                await me["edit_journal"]({"section": "quest", "changes": [{"old": "问掌柜", "new": "掌柜说在城北"}]})
            return ""
        if first:
            return await play(client)
        assert "交给你了" in prompt and "问掌柜" in prompt
        seen.append(text(await me["look"]({"why": "看看"})))
        while player.box.tidying:
            await anyio.sleep(0.01)
        seen.append(text(await me["look"]({"why": "看看"})))
        seen.append(text(await me["look"]({"why": "看看"})))
        player._stop("done")

    player.script = script
    with anyio.from_thread.start_blocking_portal() as portal:
        portal.start_task_soon(player.play).result(timeout=20)
    before, off, after, later = seen
    assert "掌柜说在城北" not in before and off == CONTROLS_OFF and player.box.actions == 6
    assert "去掉：问掌柜" in after and "新：掌柜说在城北" in after and "城北" not in later
    assert player.saved[0]["quest"] == "找灵珠\n掌柜说在城北" and player.costs == {1: 1.0, 2: 1.0}
    assert (player.s.state_dir / "handover.txt").read_text(encoding="utf-8") == "交给你了"


def test_trouble_with_the_journal_does_not_stop_the_game(player, capsys):
    async def script(client, prompt):
        if prompt.startswith("交接已经送到"):
            raise ConnectionError("gone")
        if prompt != HAND_OVER:
            await play(client)
            if len(player.clients) == 3:
                player._stop("done")

    player.script = script
    anyio.run(player.play)
    assert len(player.clients) == 3 and player.box.actions == 9 and player.box.tidying == 0
    assert "没有整理完笔记本" in capsys.readouterr().out


def test_a_conversation_that_breaks_off_is_followed_by_a_fresh_one(player, monkeypatch):
    monkeypatch.setattr(agent.anyio, "sleep", lambda s, wait=anyio.sleep: wait(0))

    async def script(client, prompt):
        if len(player.clients) == 1:
            await play(client, 1)
            raise ConnectionError("gone")
        if prompt not in (HAND_OVER,) and not prompt.startswith("交接已经送到"):
            assert "中断了" in prompt and "看看 [look]" in prompt
            player._stop("done")

    player.script = script
    anyio.run(player.play)
    assert len(player.clients) == 2 and player.saved


def test_a_game_that_cannot_save_by_itself_gets_a_few_more_actions(player):
    """The time is up: the player is told so, does what it has to do, and only then hands over."""
    player.kit.wrap_up = 2

    async def script(client, prompt):
        if prompt.startswith("这一次录制的时间到了"):
            await play(client, 1)
        elif prompt.startswith("交接已经送到"):
            assert text(await client.options["look"]({"why": ""})) == CONTROLS_OFF
        elif prompt != HAND_OVER:
            await play(client, 1)
            player._stop("enough")

    player.script = script
    anyio.run(player.play)
    sent = player.clients[0].sent
    assert "还有 2 个动作" in sent[1] and sent[2] == HAND_OVER and player.box.actions == 2


def test_waiting_for_the_user_takes_nothing_from_the_time_to_play(player, monkeypatch):
    monkeypatch.setattr(player.window, "hands", Hands(0), raising=False)
    player.s.max_minutes, player.started = 45, agent.time.time() - 60 * 60
    player.window.hands.waited = 20 * 60
    player._check_limits()
    assert not player.stop_reason
    player.window.hands.waited = 10 * 60
    player._check_limits()
    assert "45 minutes" in player.stop_reason


@pytest.mark.parametrize("how", ["said", "closed"])
def test_the_end_of_the_game_is_the_end_of_the_run(player, how):
    """The player says that it has seen the ending, or the game closes itself. Nobody is asked to save, and nothing is
    done to a window that is gone, but the last conversation still hands over and brings the journal up to date."""
    player.kit.wrap_up = 2
    del player._save_at_end
    finished = []
    player.kit.finish = lambda: finished.append(1)

    async def script(client, prompt):
        if prompt == HAND_OVER:
            return "通关了。"
        if prompt.startswith("交接已经送到"):
            return await client.options["edit_journal"]({"section": "story", "changes": [{"old": "", "new": "结局看完了"}]})
        if how == "said":
            assert "玩到这里" in text(await client.options["goal_reached"]({"why": "", "seen": "出了制作人员名单"}))
        else:
            await play(client, 1)

            def leave(*a):
                player.window.gone = True
                raise RuntimeError("The game window is gone.")

            player.window.capture = leave
            reply = await client.options["look"]({"why": ""})
            assert text(reply) == GAME_CLOSED and not reply.get("is_error")
        assert text(await client.options["look"]({"why": ""})) == CONTROLS_OFF

    player.script = script
    anyio.run(player.play)
    assert len(player.clients) == 1 and [x[:5] for x in player.clients[0].sent[1:]] == [HAND_OVER[:5], "交接已经送"]
    assert ("制作人员名单" if how == "said" else "closed its window") in player.stop_reason
    assert finished == ([1] if how == "said" else []) and "结局看完了" in player.journal.sections["story"]


# --- the journal ------------------------------------------------------------
@pytest.fixture
def journal(tmp_path):
    j = Journal(tmp_path / "journal.json")
    j.write("places", "【余杭】\n- 客栈在东边\n- 渡口在南边\n【仙灵岛】\n- 石像挡路")
    return j


def test_single_sentences_are_changed(journal):
    n = Notes(journal)
    r = n.edit("places", [{"old": "客栈在东边", "new": "客栈在东边，已住过"}, {"old": "- 渡口在南边", "new": ""}, {"old": "", "new": "【苏州】"}])
    assert journal.sections["places"] == "【余杭】\n- 客栈在东边，已住过\n【仙灵岛】\n- 石像挡路\n【苏州】" and "改好 3 处" in r
    assert Journal(journal.path).sections == journal.sections and not n.news()


def test_what_cannot_be_found_is_reported_and_the_rest_is_done(journal):
    r = Notes(journal).edit("places", [{"old": "客栈在西边", "new": "x"}, {"old": "在", "new": "x"}, {"old": "石像挡路", "new": "石像推开了"}])
    assert "改好 1 处" in r and "第 1 处没有改" in r and "第 2 处没有改" in r and "有 2 处" in r
    assert journal.sections["places"].endswith("石像推开了") and "客栈在东边" in journal.sections["places"]


def test_two_conversations_do_not_undo_each_other(journal):
    old, new = Notes(journal), Notes(journal)
    old.edit("places", [{"old": "石像挡路", "new": "石像要用钥匙"}])
    new.edit("places", [{"old": "客栈在东边", "new": "客栈关门了"}])
    assert "石像要用钥匙" in journal.sections["places"] and "客栈关门了" in journal.sections["places"]
    r = new.write("places", "全新的内容")  # it does not know about the statue yet
    assert "没有写入" in r and "新：- 石像要用钥匙" in r and "客栈关门了" not in r and "石像要用钥匙" in journal.sections["places"]
    assert "已写入" in new.write("places", "全新的内容，石像要用钥匙") and journal.sections["places"].startswith("全新的内容")
    assert "全新的内容" in old.news() and not old.news() and not new.news()


def test_a_change_made_twice_shows_what_is_there_now(journal):
    old, new = Notes(journal), Notes(journal)
    old.edit("places", [{"old": "石像挡路", "new": "石像推开了"}])
    r = new.edit("places", [{"old": "石像挡路", "new": "石像没了"}])
    assert "改好 0 处" in r and "新：- 石像推开了" in r and "石像推开了" in journal.sections["places"]
