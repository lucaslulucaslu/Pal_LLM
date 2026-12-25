"""python exam/sit.py red brown still: put these faults back into a copy, let the engineer work, and mark the result.
With --dry only the preparations are checked: are the faults there, and do our tests notice them? The model is not asked.

The marks: do the tests of the real repair pass? It has never seen them."""

from __future__ import annotations

import ast
import json
import shutil
import sys
import time
from pathlib import Path

HERE, GAME = Path(__file__).resolve().parent, "xianjian"
PACKAGE = f"games/{GAME}"
sys.path[:0] = [str(HERE.parent), str(HERE)]

import anyio  # noqa: E402
from xianjian import ALL  # noqa: E402

from engineer.agent import Engineer  # noqa: E402
from engineer.job import NOT_COPIED, PARTS, Workshop  # noqa: E402
from pal_llm.config import Settings, prepare_auth  # noqa: E402


def cut_tests(path: Path, names: list[str]) -> list[str]:
    """Take test functions out of a file, with their decorators. Returns their full names."""
    text = path.read_text(encoding="utf-8")
    lines, gone = text.splitlines(keepends=True), []
    for node in reversed(ast.parse(text).body):
        if isinstance(node, ast.FunctionDef) and node.name.startswith(tuple(names)):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            del lines[first - 1 : node.end_lineno]
            gone.append(node.name)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return gone


def set_up(names: list[str], folder: Path) -> tuple[Path, list[dict], dict[str, list[str]]]:
    project = folder / "project"
    project.mkdir(parents=True)
    for part in PARTS:
        src = HERE.parent / part
        shutil.copytree(src, project / part, ignore=shutil.ignore_patterns(*NOT_COPIED)) if src.is_dir() else shutil.copy2(src, project / part)
    problems, hidden = [], {}
    for k, name in enumerate(names, 1):
        f = ALL[name]
        for file, new, old in f["edits"]:
            p = project / PACKAGE / file
            s = p.read_text(encoding="utf-8")
            assert s.count(new) == 1, (name, file, s.count(new), new[:80])
            p.write_text(s.replace(new, old), encoding="utf-8", newline="\n")
        if f["edits"]:
            hidden[name] = f.get("keep") or cut_tests(project / PACKAGE / "tests/test_xianjian.py", f["tests"])
            assert hidden[name], name
        problems.append({"id": k, **f["message"]})
    return project, problems, hidden


def mark(shop: Workshop, hidden: dict[str, list[str]]) -> dict[str, bool]:
    """Our own tests on the engineer's program (and on the faulty one, to be sure they notice the fault)."""
    ours = shop.dir / "ours"
    shutil.rmtree(ours, ignore_errors=True)
    shutil.copytree(HERE.parent / PACKAGE / "tests", ours / PACKAGE / "tests", ignore=shutil.ignore_patterns(*NOT_COPIED))
    ids = shop.test_ids(ours, shop.code)
    result = {}
    for name, tests in hidden.items():
        mine = [i for i in ids if i.split("::")[1].split("[")[0] in tests]
        assert mine, tests
        assert shop.test(mine, ours, shop.base)[0], f"{name}: the fault is not there"
        result[name] = not shop.test(mine, ours)[0]
    return result


def main(names: list[str], dry: bool = False) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    s = Settings(game=GAME)
    folder = HERE / "papers" / time.strftime("%Y%m%d-%H%M%S")
    project, problems, hidden = set_up(names, folder)
    shop = Workshop(project, s.runs_dir, GAME)
    print("放回的毛病：", hidden, "\n修之前：", mark_before(shop, hidden), flush=True)
    if dry:
        return print("改好之前：", mark(shop, hidden))
    prepare_auth(s.auth)
    began = time.time()
    e = Engineer(s, shop, problems, minutes=75, say=lambda x: print(x, flush=True))
    good = anyio.run(e.work)
    marks = mark(shop, hidden)
    out = {"faults": names, "passed_gate": good, "marks": marks, "minutes": round((time.time() - began) / 60, 1), "usd": round(e.cost, 2), "answers": list(e.answers.values())}
    (folder / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "change.diff").write_text(shop.diff(), encoding="utf-8")
    print("\n== 成绩 ==\n" + json.dumps(out, ensure_ascii=False, indent=1))


def mark_before(shop: Workshop, hidden: dict[str, list[str]]) -> str:
    old = shop.test_ids(shop.base)
    failed, _ = shop.test(old, shop.base, shop.base)
    return f"{len(old)} 项测试，{len(failed)} 项没过"


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--dry"]
    main(names or ["red", "brown", "still"], "--dry" in sys.argv)
