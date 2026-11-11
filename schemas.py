"""Structured output the model must return each step.

Kept deliberately simple (no defaults, no numeric constraints) so the same
Pydantic model works with Claude, OpenAI and Gemini structured outputs.
Values are clamped in code instead.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Key(str, Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    SPACE = "space"
    ENTER = "enter"
    ESC = "esc"
    WAIT = "wait"


class ScreenType(str, Enum):
    TITLE = "title"
    DIALOGUE = "dialogue"
    MAP = "map"
    BATTLE = "battle"
    MENU = "menu"
    CUTSCENE = "cutscene"
    OTHER = "other"


class Action(BaseModel):
    key: Key = Field(description="Key to press. 'wait' presses nothing.")
    duration_ms: int = Field(
        description=(
            "Arrow keys: how long to HOLD the key (about 150-250 ms per tile step; "
            "longer = walk further). space/enter/esc: ignored (single tap). "
            "wait: how long to wait."
        )
    )


class DialogueLine(BaseModel):
    speaker: str = Field(description="Who is speaking, or '' if unknown/narration")
    text: str = Field(description="The line exactly as shown on screen")


class Decision(BaseModel):
    screen_type: ScreenType
    observation: str = Field(
        description=(
            "What you see right now: where the hero is (grid cell), exits, NPCs, "
            "objects, menu cursor position, and whether your last actions worked."
        )
    )
    dialogue: list[DialogueLine] = Field(
        description="Dialogue/text visible on this screen. Empty list if none."
    )
    plan: str = Field(description="Your reasoning and the short-term plan for these actions.")
    actions: list[Action] = Field(description="1-8 actions executed in order.")
    current_goal: str = Field(
        description="The current mid-term objective (keep it unless it changed)."
    )
    note: str = Field(
        description=(
            "One new durable fact worth remembering (quest hint, how areas connect, "
            "a dead end, an item location). Describe places by landmarks, NEVER by "
            "grid cells (the camera scrolls, so grid cells go stale). Empty string "
            "if nothing new."
        )
    )
    drop_notes: list[int] = Field(
        description=(
            "Numbers of notebook entries that are now wrong, duplicated, superseded, "
            "or useless (e.g. stale grid positions). Empty list if none."
        )
    )
