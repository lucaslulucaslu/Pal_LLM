"""The engineer's hour, and the minutes it gets to finish a change that has passed the gate."""

import time

import anyio
import pytest
from claude_agent_sdk import AssistantMessage, TextBlock
from test_engineer import change, engineer, shop  # noqa: F401

from engineer.agent import GRACE
from engineer.job import Verdict


class Client:
    """Says something, does `then`, and says something again."""

    def __init__(self, then=lambda: None):
        self.then, self.said, self.interrupted = then, 0, False

    async def receive_response(self):
        for _ in range(2):
            self.said += 1
            yield AssistantMessage(content=[TextBlock("……")], model="x")
            if self.interrupted:
                return
            self.then()

    async def interrupt(self):
        self.interrupted = True


def gate(engineer, monkeypatch, clock, minutes, ok=True):  # noqa: F811
    def check(judge, outdated):
        clock[0] += 60 * minutes
        return Verdict(ok, [])

    monkeypatch.setattr(engineer.shop, "check", check)
    return lambda: engineer._check({})


@pytest.fixture
def clock(monkeypatch):
    now = [time.time()]
    monkeypatch.setattr("engineer.agent.time.time", lambda: now[0])
    return now


@pytest.mark.parametrize("ok", (True, False))
def test_a_gate_begun_in_time_may_take_longer_than_the_grace(engineer, monkeypatch, clock, ok):  # noqa: F811
    """仙剑三, 2026-12-31: begun a minute before the end, passed 6 min 52 s after it, and stopped in the same second."""
    change(engineer.shop, 95)
    end = clock[0] + 46
    client = Client(gate(engineer, monkeypatch, clock, 7.6, ok))
    stop = anyio.run(engineer._follow, client, end)
    assert client.said == 2 and bool(stop) == client.interrupted == (not ok)
    clock[0] += 60 * GRACE + 1
    assert engineer._late(end)  # but not for ever


def test_while_the_gate_is_at_work_nobody_is_stopped(engineer, monkeypatch, clock):  # noqa: F811
    change(engineer.shop, 95)
    end, seen = clock[0] + 60, []

    def check(judge, outdated):
        clock[0] += 600
        seen.append(engineer._late(end))  # the answer of another tool comes in
        raise OSError("the disk is full")

    monkeypatch.setattr(engineer.shop, "check", check)
    with pytest.raises(OSError):
        engineer._check({})
    assert seen == [False] and engineer._late(end)


def test_the_same_change_checked_again_buys_no_time(engineer, monkeypatch, clock):  # noqa: F811
    change(engineer.shop, 95)
    end, check = clock[0] + 60, gate(engineer, monkeypatch, clock, 3)
    check()
    assert not engineer._late(end)
    check()
    check()
    assert engineer._late(end)
