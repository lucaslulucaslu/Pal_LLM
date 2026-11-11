"""Command line entry point.

  uv run pal-llm snap                         # check window capture + overlay
  uv run pal-llm try --provider all           # one decision per provider on the live screen (no keys)
  uv run pal-llm try --image some.png         # same, on a saved screenshot
  uv run pal-llm run --provider claude        # play
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from . import agent, vision
from .config import DEFAULT_MODELS, REQUEST_TIMEOUT_S, Settings
from .memory import Memory
from .providers import make_provider
from .screen import GameWindow


def _settings(a: argparse.Namespace) -> Settings:
    s = Settings()
    for k in ("provider", "model", "effort", "image_width", "max_steps", "budget_usd", "dry_run", "settle_seconds"):
        v = getattr(a, k, None)
        if v not in (None, ""):
            setattr(s, k, v)
    if getattr(a, "window", None):
        s.window_title = a.window
    if getattr(a, "no_overlay", False):
        s.overlay = False
    return s


def cmd_snap(a) -> None:
    s = _settings(a)
    w = GameWindow(s.window_title)
    img = w.capture()
    out = s.runs_dir / "snaps"
    out.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    img.save(out / f"{ts}-raw.png")
    vision.annotate(vision.rescale(img, s.image_width), s.grid_cols, s.grid_rows).save(out / f"{ts}-sent.png")
    print(f"Window {w.title!r} client area {img.size} → saved {out / (ts + '-raw.png')} and -sent.png")


def cmd_try(a) -> None:
    providers = ["claude", "openai", "gemini"] if a.provider == "all" else [a.provider]
    if a.image:
        current = Image.open(a.image).convert("RGB")
    else:
        current = GameWindow(Settings().window_title if not a.window else a.window).capture()
    def one(name: str):
        s = _settings(a)
        s.provider = name
        if a.provider == "all":
            s.model = ""
        model = s.resolved_model()
        t0 = time.perf_counter()
        try:
            p = make_provider(name, model, s.resolved_effort())
            r, _ = agent.ask(p, s, Memory(), [], current, None, None, 0, 1)
            return name, model, r, None, time.perf_counter() - t0
        except Exception as e:
            return name, model, None, e, time.perf_counter() - t0

    # All providers in parallel; results print as each one finishes.
    print(f"Requesting {', '.join(providers)} in parallel (timeout {REQUEST_TIMEOUT_S:.0f}s each)…", flush=True)
    with ThreadPoolExecutor(len(providers)) as ex:
        for fut in as_completed([ex.submit(one, n) for n in providers]):
            name, model, r, err, secs = fut.result()
            if err is None:
                agent.print_decision(1, r, r.cost_usd)
            else:
                print(f"\n── {name}/{model} FAILED after {secs:.1f}s: {type(err).__name__}: {err}", flush=True)


def cmd_run(a) -> None:
    s = _settings(a)
    p = make_provider(s.provider, s.resolved_model(), s.resolved_effort())
    print("Starting in 3 s — switch to nothing, the agent focuses the game window itself. Ctrl+C to stop.")
    time.sleep(3)
    try:
        agent.run(p, s, fresh=a.fresh)
    except KeyboardInterrupt:
        print("\nStopped.")


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(prog="pal-llm", description="Vision-only LLM agent for 仙剑奇侠传")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, provider_choices):
        p.add_argument("--provider", default="claude", choices=provider_choices)
        p.add_argument("--model", default="", help=f"defaults: {DEFAULT_MODELS}")
        p.add_argument("--effort", default="", choices=["", "low", "medium", "high"], help="default: gemini=low, others=medium")
        p.add_argument("--window", default="", help="window title prefix (default from PAL_WINDOW_TITLE or 'Pal Win95')")
        p.add_argument("--image-width", dest="image_width", type=int)
        p.add_argument("--no-overlay", action="store_true")

    p = sub.add_parser("snap", help="capture the game window and save raw + annotated images")
    p.add_argument("--window", default="")
    p.add_argument("--image-width", dest="image_width", type=int)
    p.set_defaults(func=cmd_snap)

    p = sub.add_parser("try", help="one model decision, no key presses")
    common(p, ["claude", "openai", "gemini", "all"])
    p.add_argument("--image", type=Path, help="use a saved screenshot instead of the live window")
    p.set_defaults(func=cmd_try)

    p = sub.add_parser("run", help="play the game")
    common(p, ["claude", "openai", "gemini"])
    p.add_argument("--max-steps", dest="max_steps", type=int, default=0)
    p.add_argument("--budget", dest="budget_usd", type=float, default=0.0, help="stop after this many USD (known prices only)")
    p.add_argument("--settle", dest="settle_seconds", type=float)
    p.add_argument("--dry-run", dest="dry_run", action="store_true", help="think but don't press keys")
    p.add_argument("--fresh", action="store_true", help="ignore saved notebook/goal in state/memory.json")
    p.set_defaults(func=cmd_run)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
