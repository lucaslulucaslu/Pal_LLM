"""The sound of a game with several entries in the volume mixer, some of which come and go with its films. Like pal_llm/sound.py,
but every one of them is kept at the same inaudible level and looked after many times a second, or some films would come out far
too loud or too quiet. sound.jsonl, beside the file, tells what went wrong and when.

    listen.py <process id> <file> <time 0 of the recording>; ends when its input closes."""

from __future__ import annotations

import ctypes as C
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pal_llm import sound as s  # noqa: E402

LEVEL = 0.01  # -40 dB: hardly to be heard, and far from the end of the scale of 32-bit floats
EVERY = 0.05  # s


def main(pid: int, path: Path, t0: float) -> None:
    s.com_here()
    C.windll.kernel32.SetPriorityClass(C.c_void_p(-1), 0x80)  # Windows keeps unread sound for only 30 ms
    ended, lock, held = threading.Event(), threading.Lock(), []
    threading.Thread(target=lambda: (sys.stdin.read(), ended.set()), daemon=True).start()
    log = path.with_suffix(".jsonl").open("a", encoding="utf-8")

    def note(type: str, **more) -> None:
        log.write(json.dumps({"t": round(time.perf_counter() - t0, 3), "type": type, **more}) + "\n")
        log.flush()

    def level() -> int:
        """Put every entry at our level; returns how many there are."""
        entries = s.sliders(pid)
        for x in entries:
            v, mute = s.read(x)
            if mute or abs(v - LEVEL) > LEVEL / 100:
                s.move(x, LEVEL, False)
                note("level", was=round(v, 5), muted=mute, entries=len(entries))
        return len(entries)

    note("start", entries=level())
    tap = s.Tap(pid)

    def listen() -> None:
        nonlocal tap
        s.com_here()
        C.windll.kernel32.SetThreadPriority(C.c_void_p(-2), 15)
        while not ended.is_set():
            try:
                tap = tap or s.Tap(pid)
                for packet in tap.packets():
                    with lock:
                        held.append(packet)
            except OSError as e:  # start again; the track fills the gap with silence
                note("broken", why=str(e))
                tap = None
                ended.wait(0.5)
            time.sleep(0.004)

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    track, n = s.Track(path, t0), 0
    try:
        while True:
            last = ended.wait(EVERY)
            with lock:
                new, held[:] = held[:], []
            for made, x in new:
                before = track.missing
                track.add(made, x / LEVEL)
                if track.missing > before:
                    note("gap", at=round(made - t0, 3), seconds=round((track.missing - before) / s.RATE, 4))
            if (k := level()) != n:
                note("entries", n=k)
                n = k
            if last:
                break
    finally:
        listener.join(2)
        track.close()
        note("end", missing=round(track.missing / s.RATE, 3))


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
