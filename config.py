"""Settings loaded from .env (the .env file always wins over OS environment variables)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# override=True: stale keys in the Windows user environment must not shadow .env
load_dotenv(PROJECT_ROOT / ".env", override=True)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


DEFAULT_MODELS = {
    "claude": _env("CLAUDE_MODEL", "claude-sonnet-5-5"),
    "openai": _env("OPENAI_MODEL", "gpt-6-astra"),
    "gemini": _env("GEMINI_MODEL", "gemini-3.8-flash"),
}

# Default reasoning effort per provider (overridden by --effort).
# Gemini at medium took ~40 s per step; low keeps it comparable to the others.
DEFAULT_EFFORT = {
    "claude": _env("CLAUDE_EFFORT", "medium"),
    "openai": _env("OPENAI_EFFORT", "medium"),
    "gemini": _env("GEMINI_EFFORT", "low"),
}

# USD per 1M tokens: (input, output, cache_read). Used for the running cost
# readout and --budget. Unknown models simply report cost as n/a.
# Claude prices are first-party API list prices as of 2026-11.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}

# Per-request limits so a slow/rate-limited API fails loudly instead of hanging.
REQUEST_TIMEOUT_S = float(_env("REQUEST_TIMEOUT_S", "60"))
MAX_RETRIES = int(_env("MAX_RETRIES", "2"))


@dataclass
class Settings:
    provider: str = "claude"
    model: str = ""
    effort: str = ""  # low | medium | high; "" = DEFAULT_EFFORT for the provider

    window_title: str = _env("PAL_WINDOW_TITLE", "Pal Win95")

    # Image sent to the model: the game's client area, rescaled so its width is
    # this many pixels (nearest-neighbour keeps the pixel art crisp).
    image_width: int = 960
    grid_cols: int = 8
    grid_rows: int = 6
    overlay: bool = True
    send_previous_frame: bool = True

    # Frame-diff threshold (percent of pixels changed) below which we tell the
    # model its last actions had no visible effect.
    no_change_threshold: float = 0.8

    settle_seconds: float = 0.6  # wait after executing actions before next capture
    max_actions_per_step: int = 8
    history_steps: int = 10
    dialogue_lines: int = 15
    notes_shown: int = 40

    max_steps: int = 0  # 0 = unlimited
    budget_usd: float = 0.0  # 0 = unlimited (only enforced when price known)
    dry_run: bool = False

    state_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "state")
    runs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "runs")

    def resolved_model(self) -> str:
        return self.model or DEFAULT_MODELS[self.provider]

    def resolved_effort(self) -> str:
        return self.effort or DEFAULT_EFFORT[self.provider]
