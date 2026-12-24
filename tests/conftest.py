"""No test may reach what a real game has left behind, or start a conversation that costs something."""

import pytest
from fake_fight import wheel_looks

from pal_llm import battle, config


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path / "nowhere")  # where Settings() puts state/ and runs/

    def refuse(*_, **__):
        raise AssertionError("a test tried to talk to the model")

    monkeypatch.setattr("claude_agent_sdk.ClaudeSDKClient.connect", refuse)
    monkeypatch.setattr("claude_agent_sdk.query", refuse)


@pytest.fixture(autouse=True)
def known_icons(nothing_real):
    """The battle icons have been learned already."""
    wheel = battle.Wheel()
    wheel.icons = wheel_looks()
    wheel._save()
