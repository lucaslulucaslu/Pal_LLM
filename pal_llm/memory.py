"""Agent memory: persistent notebook/goal across runs + per-run logs."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class StepRecord:
    step: int
    screen_type: str
    actions: str
    plan: str
    result: str = "(pending)"


@dataclass
class Memory:
    """Persistent between runs (state/memory.json) so a session can resume."""

    current_goal: str = "Start the game and get through the opening scenes."
    notes: list[str] = field(default_factory=list)
    dialogue: list[str] = field(default_factory=list)
    total_steps: int = 0

    @classmethod
    def load(cls, path: Path) -> "Memory":
        if path.exists():
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")

    def add_note(self, note: str) -> None:
        note = note.strip()
        if note and note not in self.notes:
            self.notes.append(note)

    def drop_notes(self, numbers: list[int], shown: int) -> list[str]:
        """Remove entries by the 1-based numbers shown in the prompt (last `shown` notes)."""
        offset = max(0, len(self.notes) - shown)
        idx = {offset + n - 1 for n in numbers if 1 <= n <= min(shown, len(self.notes))}
        dropped = [self.notes[i] for i in sorted(idx)]
        self.notes = [n for i, n in enumerate(self.notes) if i not in idx]
        return dropped

    def add_dialogue(self, speaker: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        line = f"{speaker.strip()}：{text}" if speaker.strip() else text
        if line not in self.dialogue[-8:]:  # same line seen on consecutive frames
            self.dialogue.append(line)


class RunLog:
    """runs/<timestamp>/ with steps.jsonl and the exact images sent to the model."""

    def __init__(self, runs_dir: Path):
        self.dir = runs_dir / time.strftime("%Y%m%d-%H%M%S")
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._f = (self.dir / "steps.jsonl").open("a", encoding="utf-8")

    def frame_path(self, step: int) -> Path:
        return self.dir / "frames" / f"{step:05d}.png"

    def write(self, record: dict) -> None:
        self._f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._f.flush()
