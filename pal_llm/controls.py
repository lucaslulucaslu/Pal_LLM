"""Keyboard output via DirectInput scan codes (DOS/Win95-era games ignore virtual keys)."""

from __future__ import annotations

import time

import pydirectinput

from .schemas import Action, Key

pydirectinput.PAUSE = 0.02  # library default 0.1 s between calls is too slow

ARROWS = {Key.UP, Key.DOWN, Key.LEFT, Key.RIGHT}
MIN_MS, MAX_MS = 50, 2000
# Shorter arrow presses are often not registered by the game at all
# (observed: 60-80 ms taps failed to turn the hero toward an NPC).
MIN_ARROW_MS = 120


def clamp_ms(ms: int, key: Key | None = None) -> int:
    lo = MIN_ARROW_MS if key in ARROWS else MIN_MS
    return max(lo, min(MAX_MS, int(ms)))


def execute(action: Action) -> None:
    ms = clamp_ms(action.duration_ms, action.key)
    if action.key == Key.WAIT:
        time.sleep(ms / 1000)
    elif action.key in ARROWS:
        # Hold the key: a quick tap often does not move the hero at all.
        pydirectinput.keyDown(action.key.value)
        time.sleep(ms / 1000)
        pydirectinput.keyUp(action.key.value)
    else:
        pydirectinput.keyDown(action.key.value)
        time.sleep(0.06)
        pydirectinput.keyUp(action.key.value)
    time.sleep(0.08)


def describe(action: Action) -> str:
    if action.key in ARROWS or action.key == Key.WAIT:
        return f"{action.key.value}({clamp_ms(action.duration_ms, action.key)}ms)"
    return action.key.value
