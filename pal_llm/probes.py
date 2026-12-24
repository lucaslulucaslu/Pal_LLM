"""What the program makes of a single picture, for comparing two versions of it on recorded frames (engineer/replay.py)."""

from __future__ import annotations

import numpy as np

from .battle import is_defeat
from .vision import in_battle, read_text_state


def look(frame: np.ndarray) -> dict:
    text = read_text_state(frame)
    return {"battle": bool(in_battle(frame)), "defeat": bool(is_defeat(frame)), "text": text.kind, "complete": bool(text.complete)}


# Words in a result that mean: the tool did not do what it was asked to.
FAILED = ("动作失败", "没走到", "没能走到", "没下成", "没有轮到", "没有走通", "一路撞到", "来回修正", "没有路能走到", "没做成", "存档失败")
