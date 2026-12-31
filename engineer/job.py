"""The workshop: a copy of the program to work on, and the gate a change has to pass before the player gets it.

    workshop/<game>/<time>/base      the program as it was, to compare with
    workshop/<game>/<time>/code      the engineer's copy
    workshop/<game>/<time>/scratch   scripts for looking into things
    workshop/<game>/<time>/before    the files that were replaced, for the way back

Large runs of tests take turns, whoever starts them. For one that is started by hand:

    python -m engineer.job <command>      runs the command when nobody else is running many tests

What it recognises in a picture is compared with what it recognised before. Anything new, and any large change, is put to
somebody who sees only the pictures (judge.py)."""

from __future__ import annotations

import difflib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from pal_llm import games

from . import judge as judges
from .lab import read

HERE = Path(__file__).resolve().parent
PARTS = ("pal_llm", "games", "tests", "main.py", "pyproject.toml")
LEARNED = "looks"  # what the program has learned about the look of the game: the copy may use it, but it is no part of a change
NOT_COPIED = ("__pycache__", "test_engineer.py")  # the workshop is no part of what is worked on in it
# Of the general part the engineer may change only these. The rest is what it is itself judged by, or not about tools at all:
# the player's instructions, sign-in, recording, the real window.
OPEN = {"pal_llm/kit.py", "pal_llm/pictures.py", "pal_llm/shortcuts.py", "pal_llm/journal.py"}
FORBIDDEN = re.compile(r"\b(socket|urllib|requests|http|ftplib|subprocess|ctypes|winreg|ReadProcessMemory|OpenProcess|__import__|eval|exec|os\.system|os\.environ)\b")
CHANGED_SHARE = 0.03  # a repair that makes the program see more than this share of old frames differently needs somebody else to agree
NEW_AT_ONCE = 4  # new questions about a picture in one change
SLOWER = 2.0
ROUND, ALONE = 400, 120  # s for many tests at once, and for one that may never end; at low priority they run on the slow cores of the PC, three times slower
MANY, WAIT = 100, 900  # so many tests wait until no other game's engineer is running as many, but no longer than this (s)
LOCK = "workshop/tests.lock"
QUIET = 0x4000 | 0x08000000 if os.name == "nt" else 0  # below normal priority, no console window: a game may be running


@dataclass
class Verdict:
    ok: bool
    lines: list[str] = field(default_factory=list)
    picture: Image.Image | None = None

    @property
    def text(self) -> str:
        return ("通过。" if self.ok else "没有通过。") + "\n" + "\n".join(self.lines)


def _lock(f, on: bool = True) -> bool:
    try:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB if on else fcntl.LOCK_UN)
        return True
    except OSError:
        return False


@contextmanager
def turn(file: Path, wait: float):
    """One at a time, whichever program asks: two games were played side by side, their engineers ran all tests at once, and both
    waited a quarter of an hour. The lock goes with the program that holds it, even if that is killed. Yields whether it was free in time."""
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a+b") as f:
        end = time.time() + wait
        while not (mine := _lock(f)) and time.time() < end:
            time.sleep(0.5)
        try:
            yield mine
        finally:
            if mine:
                _lock(f, False)


class Workshop:
    def __init__(self, project: Path, runs_dir: Path, game: str, folder: Path | None = None):
        self.project, self.runs, self.game = project, runs_dir, game
        self.attempts = 0  # at the gate
        self.dir = folder or project / "workshop" / game / time.strftime("%Y%m%d-%H%M%S")
        self.base, self.code, self.scratch, self.temp = (self.dir / n for n in ("base", "code", "scratch", "temp"))
        if not self.dir.exists():
            for to in (self.base, self.code):
                to.mkdir(parents=True)
                for part in (*PARTS, LEARNED):
                    src = project / part
                    if src.is_dir():
                        shutil.copytree(src, to / part, ignore=shutil.ignore_patterns(*NOT_COPIED))
                    elif src.exists():
                        shutil.copy2(src, to / part)
            self.scratch.mkdir()
            self.temp.mkdir()
            (self.dir / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")  # or it looks for one in every folder above

    def tidy(self) -> None:
        """Copies of the maps that scripts have made to try things on, 260 MB each: one job left 4 GB of them."""
        for d in self.temp.glob("tmp*"):
            shutil.rmtree(d, ignore_errors=True)

    # --- running things ------------------------------------------------------
    def caged(self, *what: str, code: Path | None = None, timeout: float = 120) -> tuple[int, str]:
        code = code or self.code
        path = [str(p) for p in (code / "tests", *sorted((code / "games").glob("*/tests")))]
        rules = {"code": str(code), "path": path, "read": [str(p) for p in (self.dir, self.runs, HERE)], "write": [str(self.dir)], "temp": str(self.temp)}
        env = {**os.environ, "LAB_RUNS": str(self.runs), "LAB_CODE": str(self.code), "LAB_GAME": self.game, "PYTHONUTF8": "1"}
        cmd = [sys.executable, str(HERE / "cage.py"), json.dumps(rules), *what]
        with tempfile.TemporaryFile() as out:  # not a pipe: that stays open, and we wait, as long as anything the script has started lives
            try:
                rc, note = subprocess.run(cmd, cwd=self.dir, env=env, timeout=timeout, stdout=out, stderr=subprocess.STDOUT, creationflags=QUIET).returncode, ""
            except subprocess.TimeoutExpired:
                rc, note = 124, f"\n（{timeout:.0f} 秒还没做完，已停止）"
            out.seek(0)
            return rc, out.read().decode("utf-8", "replace").replace("\r\n", "\n") + note

    def pytest(self, *what: str, code: Path | None = None, timeout: float = 120) -> tuple[int, str]:
        # From a file: Windows takes no command longer than 32,767 characters, and the names of a thousand tests are longer.
        with tempfile.NamedTemporaryFile("w", dir=self.temp, prefix="tests_", suffix=".txt", encoding="utf-8", newline="\n", delete=False) as f:
            f.write("\n".join(what))
        try:
            return self.caged("-m", "pytest", "-q", "-c", str(self.dir / "pytest.ini"), "-p", "no:cacheprovider", f"@{f.name}", code=code, timeout=timeout)
        finally:
            Path(f.name).unlink(missing_ok=True)

    def test_ids(self, root: Path, code: Path | None = None) -> list[str]:
        """Names like tests/test_kit.py::test_walks, seen from the folder of a copy of the program.
        `code`: the program they are for, if it is not in that folder itself."""
        _, out = self.pytest("--collect-only", *(str(p) for p in (root / "tests", root / "games") if p.exists()), code=code or root)
        found = [line.strip().partition("::") for line in out.splitlines() if "::" in line and not line.startswith(("ERROR", "FAILED"))]
        where = [(file.replace("\\", "/").partition(f"{root.name}/")[2], name) for file, _, name in found]  # a name may hold slashes of its own
        return [f"{file}::{name}" for file, name in where]

    def concerned(self, ids: list[str]) -> list[str]:
        """Those of these tests that the change can have an effect on. No game uses the program of another, so a change in the folder
        of this one leaves out the tests of the others; a change in anything they share does not."""
        mine = f"games/{self.game}/"
        if any(not f.startswith(mine) for f in self.changed()):
            return ids
        return [i for i in ids if i.startswith(mine) or not re.match(r"games/[^/]+/", i)]

    def test(self, ids: list[str], tests: Path, code: Path | None = None, parts: int = 4) -> tuple[list[str], str]:
        """Run tests from one copy of the program on another. Returns (names of those that failed, output).

        What the time was too short for is run afterwards: that says something about the PC, not about the change.
        Only a test that does not come to an end on its own has failed."""
        names = {f"{tests.name}/{i}": i for i in ids}

        def once(part: list[str], timeout: float) -> tuple[int, str, set[str], list[str]]:
            rc, out = self.pytest("-vv", "--tb=short", *(f"{tests}/{i}" for i in part), code=code, timeout=timeout)
            told = [(names.get(n), how) for n, how in re.findall(r"^(.+?) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b", out, re.M)]
            bad = {i for i, how in told if how in ("FAILED", "ERROR")}
            bad = [i for i in part if i in bad or re.search(r"^(FAILED|ERROR) .*" + re.escape(i) + r"( |$)", out, re.M)]
            return rc, re.sub(r"^.+ (PASSED|SKIPPED|XFAIL|XPASS)\b.*\n", "", out, flags=re.M), {i for i, _ in told if i}, bad

        def some(left: list[str]) -> tuple[list[str], str]:
            failed, text, alone, endless = [], "", False, 0
            while left:
                now = left[:1] if alone else left
                rc, out, ran, bad = once(now, ALONE if alone else ROUND)
                text += out + "\n" if rc else ""
                failed += bad
                if rc != 124:
                    failed += now if rc and not bad else []  # broken before the first test: none of them ran
                    left, alone = left[len(now) :], False
                elif alone:
                    failed, left, alone, endless = failed + now, left[1:], False, endless + 1
                    if endless == 2 and left:  # it will go on like this
                        text += f"（停不下来的测试太多，还有 {len(left)} 项没有跑）\n"
                        return failed + left, text
                else:
                    left, alone = [i for i in left if i not in ran], True
            return failed, text

        groups = [ids[i::parts] for i in range(min(parts, len(ids)))]
        with turn(self.project / LOCK, WAIT) if len(ids) > MANY else nullcontext():
            with ThreadPoolExecutor(max(1, len(groups))) as pool:
                done = list(pool.map(some, groups))
        failed = {i for bad, _ in done for i in bad}
        return [i for i in ids if i in failed], "\n".join(text for _, text in done if text)

    # --- the gate --------------------------------------------------------------
    def changed(self) -> list[str]:
        plain = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else None  # noqa: E731
        return sorted(f for f in {*self._files(self.base), *self._files(self.code)} if plain(self.base / f) != plain(self.code / f))

    @staticmethod
    def _files(root: Path) -> list[str]:
        found = [p.relative_to(root) for p in root.rglob("*") if p.is_file() and not {"__pycache__", ".pytest_cache"} & set(p.parts)]
        return sorted(p.as_posix() for p in found if p.parts[0] != LEARNED)

    def diff(self, endings: tuple[str, ...] = (".py", ".toml", ".md")) -> str:
        out = []
        for f in self.changed():
            if f.endswith(endings):
                old, new = ((r / f).read_text(encoding="utf-8").splitlines() if (r / f).exists() else [] for r in (self.base, self.code))
                out += difflib.unified_diff(old, new, f, f, lineterm="", n=2)
        return "\n".join(out)

    def samples(self, runs: int = 6, each: int = 60) -> list[list]:
        """Moments spread over what was played last: always the same ones for the same recordings."""
        out = []
        for folder in [p.parent for p in sorted(self.runs.glob("*/game.mkv"))][-runs:]:
            spans, since = [], None
            for line in (folder / "steps.jsonl").read_text(encoding="utf-8").splitlines():
                if '"type": "act"' in line or '"type": "freeze"' in line:
                    e = json.loads(line)
                    if e["type"] == "act":
                        since = e["t"]
                    elif since is not None:
                        spans.append((since, e["t"]))
                        since = None
            rng = random.Random(folder.name)
            step = max(1, len(spans) // each)
            out += [[folder.name, round(rng.uniform(*s), 2)] for s in spans[::step][:each]]
        return out

    def replay(self, judge: judges.Judge | None = None) -> tuple[bool, list[str], Image.Image | None]:
        samples = self.samples()
        if not samples:
            return True, ["没有录像可以对照。"], None
        (self.temp / "samples.json").write_text(json.dumps(samples), encoding="utf-8")
        seen = {}

        def one(name: str) -> tuple[int, str]:
            return self.caged(str(HERE / "replay.py"), str(self.temp / f"seen_{name}.json"), str(self.temp / "samples.json"), self.game, code=self.dir / name, timeout=200)

        with ThreadPoolExecutor(2) as pool:
            for name, (rc, out) in zip(("base", "code"), pool.map(one, ("base", "code"))):
                if rc:
                    return False, [f"录像对照没有跑完（{name}）：{out[-800:]}"], None
                seen[name] = json.loads((self.temp / f"seen_{name}.json").read_text(encoding="utf-8"))
        old = {(r, t): s for r, t, s in seen["base"]["seen"]}
        both = [(r, t, old[r, t], s) for r, t, s in seen["code"]["seen"] if (r, t) in old]
        known = sorted({k for x in both for k in x[2]} - {"error"})
        new = sorted({k for x in both for k in x[3] if k not in known})
        other = [x for x in both if any(x[2].get(k) != x[3].get(k) for k in known)]
        ms = [seen[n]["ms"] for n in ("base", "code")]
        lines = [f"录像对照：{len(both)} 张画面里，原有的判断有 {len(other)} 张变了；每张用时 {ms[0]:.1f} → {ms[1]:.1f} 毫秒。"]
        ok = ms[1] <= max(SLOWER * ms[0], ms[0] + 10)
        if not ok:
            lines.append("太慢了。")
        if broken := [x for x in both if "error" in x[3]]:
            return False, [*lines, f"看 {broken[0][0]} 第 {broken[0][1]} 秒的画面时出错：{broken[0][3]['error']}（共 {len(broken)} 张）"], None
        os.environ["LAB_RUNS"] = str(self.runs)
        from . import lab

        lab.RUNS = self.runs
        pictures = [((r, t), f"{r} 第 {t} 秒，" + "，".join(f"{n} {a.get(n)} → {b.get(n)}" for n in known if a.get(n) != b.get(n))) for r, t, a, b in other[:: max(1, len(other) // 12)][:12]]
        doubtful = [k for k in known if sum(x[2].get(k) != x[3].get(k) for x in both) > CHANGED_SHARE * len(both)]
        if doubtful or new:
            fair, more, wrong = self._judged(judge, seen["code"]["facts"], both, doubtful, new)
            ok, lines = ok and fair, [*lines, *more]
            pictures = [(where, what) for what, where in wrong[:12]] or pictures
        lines += [f"  图 {k}：{what}" for k, (_, what) in enumerate(pictures, 1)]
        return ok, lines, lab.sheet([(f"{k}: {r} {t}", lab.frame(r, t)) for k, ((r, t), _) in enumerate(pictures, 1)]) if pictures else None

    def _judged(self, judge, questions: dict[str, str], both: list, doubtful: list[str], new: list[str]) -> tuple[bool, list[str], list]:
        """What somebody else says about new facts, and about old ones that come out differently on many pictures."""
        if len(new) > NEW_AT_ONCE:
            return False, [f"一次最多加 {NEW_AT_ONCE} 个新的判断，这里有 {len(new)} 个。先把最有用的做好。"], []
        if missing := [k for k in (*doubtful, *new) if not questions.get(k)]:
            return False, [f"facts 里没有写 {'、'.join(missing)} 问的是什么。"], []
        if judge is None:
            return False, [f"{'、'.join(doubtful)} 变动太多（最多允许 {CHANGED_SHARE:.0%} 的画面）。" if doubtful else f"新的判断 {'、'.join(new)} 还没有人核对。"], []
        from . import lab

        # Of an old fact only the pictures count on which old and new disagree: who is right there?
        seen = {k: [((r, t), b.get(k)) for r, t, a, b in both if k in new or a.get(k) != b.get(k)] for k in (*doubtful, *new)}
        asked = {k: questions[k] for k in seen}
        opinion = judges.compare(judge, asked, seen, lambda where: lab.frame(*where), self.attempts, tuple(doubtful))
        return opinion.ok, opinion.lines, opinion.wrong

    def check(self, judge: judges.Judge | None = None, outdated: tuple[str, ...] = ()) -> Verdict:
        """Everything a change has to pass. Judged here, never by what the engineer says about it. `outdated`: tests of this
        game that hold it to something it is no longer meant to do. Only for games whose kit is still growing."""
        files, lines = self.changed(), []
        if not files:
            return Verdict(False, ["程序没有改动。"])
        self.attempts += 1
        mine = f"games/{self.game}/"
        strange = [f for f in files if not (f.startswith("tests/") or f in OPEN or f.startswith(mine) and f != mine + "game.toml")]
        if strange:
            return Verdict(False, [f"这些文件不能改：{'、'.join(strange)}。"])
        added = [x for x in self.diff((".py",)).splitlines() if x.startswith("+") and not x.startswith("+++")]
        if bad := sorted({m.group() for x in added for m in FORBIDDEN.finditer(x)}):
            return Verdict(False, [f"改动里用了不允许的东西：{'、'.join(bad)}。只能看画面，不能碰网络、内存和别的程序。"])
        program = [f for f in files if f.endswith(".py") and "tests" not in f.split("/")]
        lines.append(f"改动的文件：{'、'.join(files)}。")
        if not program:
            if mine + "manual.md" in files:
                return Verdict(True, [*lines, "只改了说明，没有要测的。"])
            return Verdict(False, ["只改了测试，程序本身没有改。"])
        every = self.test_ids(self.base)
        old, now = self.concerned(every), self.concerned(self.test_ids(self.code))
        if others := len(every) - len(old):
            lines.append(f"只改了这个游戏，别的游戏的 {others} 项测试没有跑。")
        if outdated:
            if not games.load(self.game).grow or len(outdated) > 3 or any(not i.startswith(mine) or i not in old for i in outdated):
                return Verdict(False, [*lines, f"outdated 里最多写三项，要是 {mine}tests 里原有的测试，而且这个游戏的工具还在扩建。"])
            old = [i for i in old if i not in outdated]
            lines.append(f"不再适用、没有跑的旧测试：{'、'.join(outdated)}。")
        failed, out = self.test(old, self.base)
        sick = self.test(failed, self.base, self.base)[0] if failed else []  # with the old program, too: not the fault of the change
        if failed := [i for i in failed if i not in sick]:
            return Verdict(False, [*lines, f"原有的测试有 {len(failed)} 项不再通过：{'、'.join(failed[:8])}", out[-3000:]])
        if 2 * len(sick) > len(old):  # five hundred tests once ran out of time, with the old program too, and the change passed
            return Verdict(False, [*lines, f"原有的 {len(old)} 项测试里有 {len(sick)} 项在工作间里用旧程序也过不了，这样什么也证明不了。不是你的改动的错，过一会儿再试。", out[-3000:]])
        lines.append(f"原有的 {len(old) - len(sick)} 项测试都通过。")
        if sick:
            lines.append(f"另有 {len(sick)} 项旧测试在工作间里用旧程序也过不了，不算在你头上：{'、'.join(sick[:8])}。")
        new = [i for i in now if i not in old]
        if not new:
            return Verdict(False, [*lines, "没有新的测试。每处改动都要有一项测试：旧程序过不了，新程序能过。"])
        failed, out = self.test(new, self.code)
        if failed:
            return Verdict(False, [*lines, f"新的测试没有通过：{'、'.join(failed[:8])}", out[-3000:]])
        before, _ = self.test(new, self.code, self.base)
        if not before:
            return Verdict(False, [*lines, f"新的 {len(new)} 项测试用旧程序也全能通过，说明它们没有测到这个毛病。"])
        lines.append(f"新的 {len(new)} 项测试都通过，其中 {len(before)} 项用旧程序过不了：{'、'.join(before[:8])}。")
        ok, more, picture = self.replay(judge)
        return Verdict(ok, [*lines, *more], picture)

    # --- handing over ------------------------------------------------------------
    def swap(self) -> list[str]:
        """Put the changed files into the program the player uses. What was there is kept."""
        plain = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else None  # noqa: E731
        files, mine = self.changed(), f"games/{self.game}/"
        # Another game may be played, and its tools changed, at the same time. That matters only to a change in what all games share; tests are
        # no part of that: one more of them held up a line in the manual of 仙剑三 while 新仙剑 was played beside it.
        shared = any(not f.startswith((mine, "tests/")) for f in files)
        concerns = lambda f: shared or f.startswith(mine) or not re.match(r"games/[^/]+/", f)  # noqa: E731
        moved = [f for f in self._files(self.base) if concerns(f) and plain(self.project / f) != plain(self.base / f)]
        if moved:  # the change was made for, and tested with, the program as it was
            raise RuntimeError(f"程序在这期间改过了（{'、'.join(moved)}）")
        for f in files:
            live, new, kept = self.project / f, self.code / f, self.dir / "before" / f
            if live.exists():
                kept.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(live, kept)
            if new.exists():
                live.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(new, live)
            else:
                live.unlink(missing_ok=True)
        (self.dir / "swapped.json").write_text(json.dumps(files), encoding="utf-8")
        return files

    def back(self) -> list[str]:
        """The way back: the program as it was before the swap."""
        files = json.loads((self.dir / "swapped.json").read_text(encoding="utf-8"))
        for f in files:
            kept, live = self.dir / "before" / f, self.project / f
            if kept.exists():
                shutil.copy2(kept, live)
            else:
                live.unlink(missing_ok=True)
        (self.dir / "swapped.json").rename(self.dir / "taken_back.json")
        return files


def health(run: Path, failed: tuple[str, ...], tools: set[str] | None = None) -> dict:
    """How well the tools (all, or only these) served the player in a run, per 100 actions."""
    events = read(run / "steps.jsonl")
    done = [e for e in events if e["type"] == "result" and (tools is None or e["tool"] in tools)]
    bad = sum(bool(e.get("error")) or e.get("ok") is False or any(w in (e.get("result") or "") for w in failed) for e in done)
    broken = sum(e["type"] == "call" and e["tool"] == "tell_engineer" and e["args"].get("kind") == "broken" for e in events)
    per = 100 / max(1, len(done))
    return {"actions": len(done), "failed": round(bad * per, 2), "broken": round(broken * per, 2)}


def main(command: list[str], project: Path = HERE.parent) -> int:
    with turn(project / LOCK, WAIT) as free:
        if not free:
            print(f"Somebody else has been running tests for {WAIT / 60:g} minutes: not waiting any longer.", file=sys.stderr, flush=True)
        return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
