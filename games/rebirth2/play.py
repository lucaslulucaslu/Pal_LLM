"""Play 《重生2》 with its own recorder: python -m games.rebirth2.play [the options of pal-llm run]"""

from __future__ import annotations

import sys

from pal_llm import agent, cli

from . import kit, signs, stage


class Window(stage.Stage):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.striker = stage.Striker(self, signs.prompt, signs.bar)
        self.guard = stage.Guard(lambda f: kit.look(f, self.striker.on))


def main() -> None:
    agent.GameWindow, agent.Recorder = Window, stage.Recorder
    cli.main(["--game", "rebirth2", "run", *sys.argv[1:]])


if __name__ == "__main__":
    main()
