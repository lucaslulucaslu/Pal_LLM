"""Fixtures for all tests, also those of the games: `from common import *` in conftest.py."""

import uuid

import numpy as np
import pytest
from PIL import Image

from pal_llm import config, controls, language

__all__ = ["nothing_real", "own_turn", "sample"]


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch, tmp_path):
    """No test may reach what a real game has left behind, or start a conversation that costs something."""
    language.use("zh")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path / "nowhere")  # where Settings() puts state/ and runs/

    def refuse(*_, **__):
        raise AssertionError("a test tried to talk to the model")

    monkeypatch.setattr("claude_agent_sdk.ClaudeSDKClient.connect", refuse)
    monkeypatch.setattr("claude_agent_sdk.query", refuse)
    monkeypatch.setattr("pal_llm.controls.user_plays", lambda own: False)  # whatever is going on at this PC


@pytest.fixture
def sample(request):
    """sample("name"): a recorded picture kept in games/<game>/samples. Such pictures belong to the game, so they are not in
    the repository, and the test is skipped where there are none."""

    def get(name: str) -> np.ndarray:
        path = request.path.parent.parent / "samples" / f"{name}.png"
        if not path.exists():
            pytest.skip(f"no recorded picture {name}")
        return np.asarray(Image.open(path).convert("RGB"))

    return get


@pytest.fixture(autouse=True)
def own_turn(monkeypatch):
    """Every test has a cursor of its own to wait for: not that of a game that is being played, nor one an earlier test kept."""
    monkeypatch.setattr(controls._Turn, "NAME", f"pal_llm_test_{uuid.uuid4()}")
