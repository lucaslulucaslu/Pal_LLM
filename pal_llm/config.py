"""Settings. Values from .env win over OS environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# override=True: stale keys in the Windows user environment must not shadow .env
load_dotenv(PROJECT_ROOT / ".env", override=True)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


@dataclass
class Settings:
    game: str = _env("PAL_GAME", "xianjian")  # its folder in games/, see games.py
    player: str = ""  # one of several who play the same game side by side, each in a window of their own; "": there is only one
    # PAL_ and not CLAUDE_: Claude Code sets CLAUDE_EFFORT in the shells it starts.
    model: str = _env("PAL_MODEL", "claude-opus-5-6")
    effort: str = _env("PAL_EFFORT", "medium")
    engineer_effort: str = _env("PAL_ENGINEER_EFFORT", "high")
    # "subscription": the Claude login on this PC (plan limits). "api": ANTHROPIC_API_KEY from .env.
    auth: str = _env("PAL_AUTH", "subscription")
    window_title: str = _env("PAL_WINDOW_TITLE")  # "": as the game says

    max_actions: int = 0  # 0 = unlimited
    max_minutes: float = 0.0  # 0 = unlimited
    # Stop when any plan window (5-hour, weekly…) reaches this share, so normal use keeps the rest.
    usage_stop: float = 0.80
    record: bool = True  # record what happens (see recorder.py)
    # A fresh conversation starts after this many actions; the journal carries over.
    session_actions: int = 60

    recordings: str = _env("PAL_RECORDINGS")  # a folder on another drive that gets a copy of every recording, see archive.py

    state_dir: Path | None = None
    runs_dir: Path | None = None

    def __post_init__(self):
        self.state_dir = self.state_dir or PROJECT_ROOT / "state" / self.game / self.player
        self.runs_dir = self.runs_dir or PROJECT_ROOT / "runs" / self.game / self.player

    @property
    def seat(self) -> str:
        """Whoever sits here has this game to themselves."""
        return "_".join(filter(None, ("pal_llm", self.game, self.player)))

    def title(self, window: str) -> str:
        """How the title of the window to play in begins. `window`: what the game calls it."""
        return self.window_title or " · ".join(filter(None, (window, self.player)))


def prepare_auth(auth: str) -> None:
    """The SDK inherits our environment, and any API key in it wins over the subscription."""
    key, workspace = os.environ.get("ANTHROPIC_API_KEY", ""), os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip()
    for k in list(os.environ):
        if k.startswith(("ANTHROPIC_", "CLAUDE")) and k != "CLAUDE_CODE_OAUTH_TOKEN":
            del os.environ[k]
    if auth == "api":
        if not key:
            raise SystemExit("auth=api needs ANTHROPIC_API_KEY in .env")
        os.environ["ANTHROPIC_API_KEY"] = key
        if workspace:
            os.environ["ANTHROPIC_CUSTOM_HEADERS"] = f"anthropic-workspace-id: {workspace}"
