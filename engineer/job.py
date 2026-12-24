"""The workshop: a copy of the program to work on, and the gate a change has to pass before the player gets it.

    workshop/<time>/base      the program as it was, to compare with
    workshop/<time>/code      the engineer's copy
    workshop/<time>/scratch   scripts for looking into things
    workshop/<time>/before    the files that were replaced, for the way back"""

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
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .lab import read

HERE = Path(__file__).resolve().parent
PARTS = ("pal_llm", "tests", "main.py", "pyproject.toml")
LEARNED = "looks"  # what the program has learned about the look of the game: the copy may use it, but it is no part of a change
NOT_COPIED = ("__pycache__", "test_engineer.py")  # the workshop is no part of what is worked on in it
# Not for the engineer: what it is itself judged by, the player's instructions, sign-in, recording, the real window.
PROTECTED = {"__init__.py", "agent.py", "check.py", "cli.py", "config.py", "monitors.py", "probes.py", "problems.py", "prompts.py", "recorder.py", "screen.py", "sound.py", "video.py"}
FORBIDDEN = re.compile(r"\b(socket|urllib|requests|http|ftplib|subprocess|ctypes|winreg|ReadProcessMemory|OpenProcess|__import__|eval|exec|os\.system|os\.environ)\b")
CHANGED_SHARE = 0.03  # a repair that makes the program see more than this share of old frames differently is no repair
SLOWER = 2.0
QUIET = 0x4000 | 0x08000000 if os.name == "nt" else 0  # below normal priority, no console window: a game may be running


@dataclass
class Verdict:
    ok: bool
    lines: list[str] = field(default_factory=list)
    picture: Image.Image | None = None

    @property
    def text(self) -> str:
        return ("通过。" if self.ok else "没有通过。") + "\n" + "\n".join(self.lines)


class Workshop:
    def __init__(self, project: Path, runs_dir: Path, folder: Path | None = None):
        self.project, self.runs = project, runs_dir
        self.dir = folder or project / "workshop" / time.strftime("%Y%m%d-%H%M%S")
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

    # --- running things ------------------------------------------------------
    def caged(self, *what: str, code: Path | None = None, timeout: float = 120) -> tuple[int, str]:
        code = code or self.code
        rules = {"code": str(code), "read": [str(p) for p in (self.dir, self.runs, HERE)], "write": [str(self.dir)], "temp": str(self.temp)}
        env = {**os.environ, "LAB_RUNS": str(self.runs), "PYTHONUTF8": "1"}
        cmd = [sys.executable, str(HERE / "cage.py"), json.dumps(rules), *what]
        with tempfile.TemporaryFile() as out:  # not a pipe: that stays open, and we wait, as long as anything the script has started lives
            try:
                rc, note = subprocess.run(cmd, cwd=self.dir, env=env, timeout=timeout, stdout=out, stderr=subprocess.STDOUT, creationflags=QUIET).returncode, ""
            except subprocess.TimeoutExpired:
                rc, note = 124, f"\n（{timeout:.0f} 秒还没做完，已停止）"
            out.seek(0)
            return rc, out.read().decode("utf-8", "replace").replace("\r\n", "\n") + note

    def pytest(self, *what: str, code: Path | None = None, timeout: float = 120) -> tuple[int, str]:
        return self.caged("-m", "pytest", "-q", "-c", str(self.dir / "pytest.ini"), "-p", "no:cacheprovider", *what, code=code, timeout=timeout)

    def test_ids(self, tests: Path, code: Path | None = None) -> list[str]:
        """Names like test_game.py::test_walks, whatever folder they are in."""
        _, out = self.pytest("--collect-only", str(tests), code=code or tests.parent)
        found = [line.strip().partition("::") for line in out.splitlines() if "::" in line and not line.startswith(("ERROR", "FAILED"))]
        return [re.split(r"[\\/]", file)[-1] + "::" + name for file, _, name in found]  # a name may hold slashes of its own

    def test(self, ids: list[str], tests: Path, code: Path | None = None, parts: int = 3) -> tuple[list[str], str]:
        """Run tests from one folder on the program in another. Returns (names of those that failed, output)."""

        def some(part: list[str]) -> tuple[int, str]:
            return self.pytest("--tb=short", *(f"{tests}/{i}" for i in part), code=code, timeout=400)

        groups = [ids[i::parts] for i in range(min(parts, len(ids)))]
        with ThreadPoolExecutor(max(1, len(groups))) as pool:
            done = list(pool.map(some, groups))
        failed = []
        for part, (rc, out) in zip(groups, done):
            bad = [i for i in part if re.search(r"^(FAILED|ERROR) .*" + re.escape(i) + r"( |$)", out, re.M)]
            failed += bad or (part if rc else [])  # broken before the first test: none of them ran
        return failed, "\n".join(out for rc, out in done if rc)

    # --- the gate --------------------------------------------------------------
    def changed(self) -> list[str]:
        plain = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else None  # noqa: E731
        return sorted(f for f in {*self._files(self.base), *self._files(self.code)} if plain(self.base / f) != plain(self.code / f))

    @staticmethod
    def _files(root: Path) -> list[str]:
        found = [p.relative_to(root) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        return sorted(p.as_posix() for p in found if p.parts[0] != LEARNED)

    def diff(self) -> str:
        out = []
        for f in self.changed():
            if f.endswith((".py", ".toml")):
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

    def replay(self) -> tuple[bool, list[str], Image.Image | None]:
        samples = self.samples()
        if not samples:
            return True, ["没有录像可以对照。"], None
        (self.temp / "samples.json").write_text(json.dumps(samples), encoding="utf-8")
        seen = {}

        def one(name: str) -> tuple[int, str]:
            return self.caged(str(HERE / "replay.py"), str(self.temp / f"seen_{name}.json"), str(self.temp / "samples.json"), code=self.dir / name, timeout=200)

        with ThreadPoolExecutor(2) as pool:
            for name, (rc, out) in zip(("base", "code"), pool.map(one, ("base", "code"))):
                if rc:
                    return False, [f"录像对照没有跑完（{name}）：{out[-800:]}"], None
                seen[name] = json.loads((self.temp / f"seen_{name}.json").read_text(encoding="utf-8"))
        old = {(r, t): s for r, t, s in seen["base"]["seen"]}
        both = [(r, t, old[r, t], s) for r, t, s in seen["code"]["seen"] if (r, t) in old]
        other = [x for x in both if x[2] != x[3]]
        ms = [seen[n]["ms"] for n in ("base", "code")]
        lines = [f"录像对照：{len(both)} 张画面里有 {len(other)} 张看法变了；每张用时 {ms[0]:.1f} → {ms[1]:.1f} 毫秒。"]
        ok = len(other) <= CHANGED_SHARE * len(both) and ms[1] <= max(SLOWER * ms[0], ms[0] + 5)
        picture = None
        if other:
            os.environ["LAB_RUNS"] = str(self.runs)
            from . import lab

            lab.RUNS = self.runs
            shown = other[:: max(1, len(other) // 12)][:12]
            for k, (r, t, a, b) in enumerate(shown, 1):
                lines.append(f"  图 {k}：{r} 第 {t} 秒，" + "，".join(f"{n} {a.get(n)} → {b.get(n)}" for n in {**a, **b} if a.get(n) != b.get(n)))
            picture = lab.sheet([(f"{k}: {r} {t}", lab.frame(r, t)) for k, (r, t, _, _) in enumerate(shown, 1)])
        if not ok:
            lines.append(f"变动太多（最多允许 {CHANGED_SHARE:.0%} 的画面）或太慢。")
        return ok, lines, picture

    def check(self) -> Verdict:
        """Everything a change has to pass. Judged here, never by what the engineer says about it."""
        files, lines = self.changed(), []
        if not files:
            return Verdict(False, ["程序没有改动。"])
        strange = [f for f in files if not f.startswith(("pal_llm/", "tests/"))] + [f for f in files if f.startswith("pal_llm/") and f.split("/")[-1] in PROTECTED]
        if strange:
            return Verdict(False, [f"这些文件不能改：{'、'.join(strange)}。"])
        added = [x for x in self.diff().splitlines() if x.startswith("+") and not x.startswith("+++")]
        if bad := sorted({m.group() for x in added for m in FORBIDDEN.finditer(x)}):
            return Verdict(False, [f"改动里用了不允许的东西：{'、'.join(bad)}。只能看画面，不能碰网络、内存和别的程序。"])
        if not any(f.startswith("pal_llm/") for f in files):
            return Verdict(False, ["只改了测试，程序本身没有改。"])
        lines.append(f"改动的文件：{'、'.join(files)}。")
        old = self.test_ids(self.base / "tests")
        failed, out = self.test(old, self.base / "tests")
        if failed:
            return Verdict(False, [*lines, f"原有的测试有 {len(failed)} 项不再通过：{'、'.join(failed[:8])}", out[-3000:]])
        lines.append(f"原有的 {len(old)} 项测试都通过。")
        new = [i for i in self.test_ids(self.code / "tests") if i not in old]
        if not new:
            return Verdict(False, [*lines, "没有新的测试。每处改动都要有一项测试：旧程序过不了，新程序能过。"])
        failed, out = self.test(new, self.code / "tests")
        if failed:
            return Verdict(False, [*lines, f"新的测试没有通过：{'、'.join(failed[:8])}", out[-3000:]])
        before, _ = self.test(new, self.code / "tests", self.base)
        if not before:
            return Verdict(False, [*lines, f"新的 {len(new)} 项测试用旧程序也全能通过，说明它们没有测到这个毛病。"])
        lines.append(f"新的 {len(new)} 项测试都通过，其中 {len(before)} 项用旧程序过不了：{'、'.join(before[:8])}。")
        ok, more, picture = self.replay()
        return Verdict(ok, [*lines, *more], picture)

    # --- handing over ------------------------------------------------------------
    def swap(self) -> list[str]:
        """Put the changed files into the program the player uses. What was there is kept."""
        plain = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else None  # noqa: E731
        moved = [f for f in self._files(self.base) if plain(self.project / f) != plain(self.base / f)]
        if moved:  # the change was made for, and tested with, the program as it was
            raise RuntimeError(f"程序在这期间改过了（{'、'.join(moved)}）")
        files = self.changed()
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


def health(run: Path, failed: tuple[str, ...]) -> dict:
    """How well the tools served the player in a run, per 100 actions."""
    events = read(run / "steps.jsonl")
    done = [e for e in events if e["type"] == "result"]
    bad = sum(bool(e.get("error")) or any(w in (e.get("result") or "") for w in failed) for e in done)
    broken = sum(e["type"] == "call" and e["tool"] == "tell_engineer" and e["args"].get("kind") == "broken" for e in events)
    per = 100 / max(1, len(done))
    return {"actions": len(done), "failed": round(bad * per, 2), "broken": round(broken * per, 2)}
