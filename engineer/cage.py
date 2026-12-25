"""python cage.py <roots as JSON> <script or -m module> [arguments]

Runs a script with a guard against breaking the rules by accident: files only inside the given folders, no network, no
other programs, and no hands on the real game window. It is no protection against somebody who wants to get out."""

import json
import os
import runpy
import sys
from pathlib import Path


def _inside(path, roots) -> bool:
    try:
        p = os.path.normcase(os.path.abspath(os.fsdecode(path)))
    except (TypeError, ValueError):
        return True  # a file descriptor or something without a name
    return any(p == r or p.startswith(r + os.sep) for r in roots)


def lock(read: list[str], write: list[str]) -> None:
    norm = lambda ps: [os.path.normcase(os.path.abspath(p)) for p in ps]  # noqa: E731
    write = norm(write)
    read = [*norm([*read, sys.prefix, sys.base_prefix, "C:/Windows/Fonts"]), *write]
    writing = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    changing = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.truncate", "os.link", "os.symlink", "shutil.rmtree", "shutil.move")
    talking = ("socket.connect", "socket.bind", "socket.sendto")
    # Helper processes, too: they would run without this guard, and live on when the script is stopped.
    never = ("socket.getaddrinfo", "subprocess.Popen", "_winapi.CreateProcess", "os.system", "os.exec", "os.spawn", "os.startfile", "winreg.OpenKey")

    def guard(event: str, args) -> None:
        if event == "open":
            path, mode, flags = args
            if not isinstance(path, (str, bytes, os.PathLike)) or os.fsdecode(path).lower() in ("nul", "\\\\.\\nul"):
                return
            w = any(c in mode for c in "wax+") if isinstance(mode, str) else bool((flags or 0) & writing)
            if not _inside(path, write if w else read):
                raise PermissionError(f"outside the workshop: {os.fsdecode(path)}")
        elif event in changing and not all(_inside(p, write) for p in args[: 2 if event in ("os.rename", "shutil.move") else 1]):
            raise PermissionError(f"outside the workshop: {args[0]}")
        elif event in talking and isinstance(args[1], tuple) and args[1][0] in ("127.0.0.1", "::1"):
            pass  # Python's event loop talks to itself this way
        elif event in talking or event in never:
            raise PermissionError(f"not allowed here: {event}")

    sys.addaudithook(guard)


def hide_window() -> None:
    """The game may be running right now, played by somebody else. Tests that bring a Windows of their own still work."""

    def refuse(*_, **__):
        raise PermissionError("the real game window is out of reach here; use recorded frames or the fake windows of the tests")

    class OutOfReach:
        __getattr__ = __call__ = refuse

    try:
        from pal_llm import controls, screen
    except ImportError:
        return
    controls._u, controls._post, screen.GameWindow.__init__ = OutOfReach(), refuse, refuse


if __name__ == "__main__":
    rules, what, *rest = json.loads(sys.argv[1]), *sys.argv[2:]
    sys.path[:0] = [rules["code"], *rules["path"], str(Path(__file__).resolve().parent)]
    sys.dont_write_bytecode = True
    os.environ["TEMP"] = os.environ["TMP"] = rules["temp"]
    hide_window()
    import av  # noqa: E401, F401  (load their libraries before the door closes)

    lock(rules["read"], [*rules["write"], rules["temp"]])
    sys.argv = [what, *rest]
    if what == "-m":
        sys.argv = rest
        runpy.run_module(rest[0], run_name="__main__", alter_sys=True)
    else:
        runpy.run_path(what, run_name="__main__")
