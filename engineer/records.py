"""Claude keeps a record of every conversation in the user's home folder, with every picture the player has seen: two games
played side by side wrote 28 GB in a day, and the system drive was nearly full. So the records of a stretch are moved here:

    workshop/records/<game>/<time>

Not into the folder of the run, where the engineer searches for words: a record is one picture after another, as text."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path


def folder(run: Path) -> Path:
    """Where Claude has put what was said in a program that worked in this folder."""
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    return home / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(run.resolve()))


def _sizes(root: Path) -> dict[str, int]:
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()}


def move(run: Path, to: Path) -> bool:
    """Returns whether there was anything to move. An OSError says that it did not work: nothing is lost then, for the
    original goes only when all of it has arrived."""
    src = folder(run)
    if not src.is_dir():
        return False  # another maker's model has played, or Claude keeps its records elsewhere
    to.parent.mkdir(parents=True, exist_ok=True)
    if not to.exists():
        try:
            src.rename(to)
            return True
        except OSError:
            pass  # on another drive
    shutil.copytree(src, to, dirs_exist_ok=True)
    there = _sizes(to)
    if any(there.get(f) != size for f, size in _sizes(src).items()):
        raise OSError("the copy is not complete")
    shutil.rmtree(src)
    return True
