"""python replay.py <out.json> <samples as JSON [[run, t], ...]> <game>: what does the program in this workshop see in these frames?

Run once with the old program and once with the changed one, the difference is what the change does to all that
was ever played, not only to the few seconds it was made for."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    from lab import frame

    from pal_llm import games

    kit = games.load(sys.argv[3]).kit()
    out, began, seeing = [], time.monotonic(), 0.0
    for run, t in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")):
        if time.monotonic() - began > 100:
            break
        try:
            f = frame(run, t)
        except (StopIteration, OSError, ValueError):
            continue
        t0 = time.perf_counter()
        try:
            seen = kit.see(f)
        except Exception as e:
            seen = {"error": f"{type(e).__name__}: {e}"}
        seeing += time.perf_counter() - t0
        out.append([run, t, seen])
    said = {"seen": out, "ms": 1000 * seeing / max(1, len(out)), "facts": kit.facts}
    Path(sys.argv[1]).write_text(json.dumps(said, ensure_ascii=False, default=str), encoding="utf-8")
