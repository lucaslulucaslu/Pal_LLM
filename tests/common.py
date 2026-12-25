"""Fixtures for all tests, also those of the games: `from common import *` in conftest.py."""

import numpy as np
import pytest
from PIL import Image

from pal_llm import config

__all__ = ["nothing_real", "sample"]


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch, tmp_path):
    """No test may reach what a real game has left behind, or start a conversation that costs something."""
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
