"""What the program knows about this game: see pal_llm/kit.py for what can be made better here.

The camera obeys only while the game really is the window in front, hence input = "stay" in game.toml."""

from __future__ import annotations

from pal_llm import kit


class Kit(kit.Kit):
    SETTLE = 0.12  # s the mouse rests on a spot before the click. The game draws 30 pictures a second and goes by where it saw the mouse in the last one
    BRIEF = 0.08  # s a click takes

    def __init__(self, win, info=None, state_dir=None):
        super().__init__(win, info, state_dir)
        win.hands.settle, win.hands.brief = max(win.hands.settle, self.SETTLE), max(win.hands.brief, self.BRIEF)
