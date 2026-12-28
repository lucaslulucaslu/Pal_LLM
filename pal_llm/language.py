"""The language a game is played in: game.toml says language = "en" for English, otherwise it is Chinese.

It covers what the player reads and what it says, writes and hands over, because all of that is in the recording. What is only
for whoever sits at this PC stays Chinese. One program plays one game, so the choice holds for the whole process."""

from __future__ import annotations

LANGUAGES = ("zh", "en")
_now = "zh"


class Both(str):
    """A text that is written down before the language is known: the Chinese one, which carries the English one along."""

    en: str

    def __new__(cls, zh: str, en: str):
        out = super().__new__(cls, zh)
        out.en = en
        return out


def use(language: str) -> None:
    global _now
    if language not in LANGUAGES:
        raise SystemExit(f"language 只能是 {' 或 '.join(LANGUAGES)}，现在是“{language}”。")
    _now = language


def say(zh: str, en: str | None = None) -> str:
    """The text in the language of the game. A single plain string is the same in both."""
    if _now == "zh":
        return str(zh)
    return en if en is not None else getattr(zh, "en", zh)


def listed(items) -> str:
    return say("、", ", ").join(items)
