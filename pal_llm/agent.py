"""Main loop: capture → ask the model → press keys → measure what changed."""

from __future__ import annotations

import time
import traceback
from collections import deque

from PIL import Image

from . import controls, vision
from .config import Settings
from .explore import Explorer
from .memory import Memory, RunLog, StepRecord
from .prompts import SYSTEM_PROMPT, build_user_text
from .providers import ImagePart, Provider, ProviderError, Result
from .schemas import Action, Decision, Key, ScreenType
from .screen import GameWindow


_ADVANCE_KEYS = {Key.SPACE, Key.ENTER}


def _norm(text: str) -> str:
    # The model transcribes "..", "...", "！"/"!" inconsistently; compare letters only.
    return "".join(ch for ch in text if ch.isalnum())


class DialogueLoopDetector:
    """Spots re-triggered conversations: after a talk ends, facing the NPC and pressing
    space starts it again, so the same lines keep coming back (seen: 20 wasted steps)."""

    def __init__(self, window: int = 8, min_repeats: int = 2):
        self.recent: deque[set[str]] = deque(maxlen=window)
        self.min_repeats = min_repeats

    def update(self, d: Decision) -> list[str]:
        """Record this step's lines; return lines already seen in >= min_repeats earlier steps."""
        lines = {_norm(l.text): l.text for l in d.dialogue if len(_norm(l.text)) >= 4}
        repeated = [
            raw for key, raw in lines.items() if sum(key in seen for seen in self.recent) >= self.min_repeats
        ]
        self.recent.append(set(lines))
        return repeated


def limit_actions(d: Decision, max_actions: int, allow_after_advance: bool = False) -> list[Action]:
    """In dialogue/cutscenes, stop after the first advance key so no line is skipped unread.

    allow_after_advance: during a dialogue loop the hero must close the box AND walk
    away in the same step, so keep the actions after the press."""
    actions = d.actions[:max_actions]
    if allow_after_advance or d.screen_type not in (ScreenType.DIALOGUE, ScreenType.CUTSCENE):
        return actions
    out: list[Action] = []
    for a in actions:
        if out and out[-1].key in _ADVANCE_KEYS and a.key != Key.WAIT:
            break
        out.append(a)
        if a.key == Key.WAIT and any(x.key in _ADVANCE_KEYS for x in out[:-1]):
            break  # keep one wait after the press, then stop
    return out


def prepare_images(s: Settings, current: Image.Image, previous: Image.Image | None, minimap: Image.Image | None = None) -> list[ImagePart]:
    cur = vision.rescale(current, s.image_width)
    cur = vision.annotate(cur, s.grid_cols, s.grid_rows, minimap) if s.overlay else cur
    imgs = []
    if previous is not None and s.send_previous_frame:
        # Previous frame at half size: enough to see what changed, cheaper in tokens.
        imgs.append(ImagePart(vision.png_bytes(vision.rescale(previous, s.image_width // 2))))
    imgs.append(ImagePart(vision.png_bytes(cur)))
    return imgs


def ask(provider: Provider, s: Settings, memory: Memory, history, current, previous, last_change, stuck, step, loop_lines: list[str] | None = None, explorer: Explorer | None = None) -> tuple[Result, list[ImagePart]]:
    images = prepare_images(s, current, previous, explorer.render() if explorer else None)
    text = build_user_text(
        step=step,
        memory=memory,
        history=list(history),
        last_change=last_change,
        no_change_threshold=s.no_change_threshold,
        stuck_steps=stuck,
        has_previous_frame=len(images) == 2,
        notes_shown=s.notes_shown,
        dialogue_lines=s.dialogue_lines,
        loop_lines=loop_lines or [],
        movement=explorer.last_report if explorer else None,
        map_text=explorer.text() if explorer else None,
    )
    parts = [text, *images]
    return provider.decide(SYSTEM_PROMPT, parts), images


def print_decision(step: int, r: Result, total_cost: float | None, actions: list[Action] | None = None) -> None:
    d: Decision = r.decision
    executed = d.actions if actions is None else actions
    acts = " ".join(controls.describe(a) for a in executed)
    if len(executed) < len(d.actions):
        acts += f"   (trimmed from {len(d.actions)})"
    cost = f"${r.cost_usd:.4f}" if r.cost_usd is not None else "n/a"
    total = f"${total_cost:.2f}" if total_cost is not None else "n/a"
    print(f"\n── step {step} · {r.model} · {r.seconds:.1f}s · in {r.usage.input_tokens}+{r.usage.cache_read_tokens}c out {r.usage.output_tokens} · {cost} (total {total})")
    print(f"[{d.screen_type.value}] {d.observation}")
    for line in d.dialogue:
        print(f"  💬 {line.speaker}：{line.text}" if line.speaker else f"  💬 {line.text}")
    print(f"plan: {d.plan}")
    print(f"goal: {d.current_goal}")
    if d.note:
        print(f"note+ {d.note}")
    print(f"keys: {acts}")


def run(provider: Provider, s: Settings, fresh: bool = False) -> None:
    window = GameWindow(s.window_title)
    mem_path = s.state_dir / "memory.json"
    memory = Memory() if fresh else Memory.load(mem_path)
    log = RunLog(s.runs_dir)
    print(f"Window: {window.title!r} · provider {provider.name}/{provider.model} · log {log.dir}")
    if s.dry_run:
        print("DRY RUN: no keys will be pressed.")

    history: deque[StepRecord] = deque(maxlen=s.history_steps)
    previous: Image.Image | None = None
    last_change: float | None = None
    stuck = 0
    loops = DialogueLoopDetector()
    explorer = Explorer(None if fresh else s.state_dir / "explorer.json")
    if fresh:
        explorer.state_path = s.state_dir / "explorer.json"
    last_arrows, last_screen = explorer.pending_arrows, explorer.pending_screen
    loop_lines: list[str] = []
    total_cost = 0.0
    cost_known = True
    step = 0

    while not s.max_steps or step < s.max_steps:
        step += 1
        memory.total_steps += 1
        current = window.capture()

        if previous is not None and history:
            last_change = vision.change_percent(previous, current)
            stuck = stuck + 1 if last_change < s.no_change_threshold else 0
            report = explorer.observe(current, last_arrows, last_screen)
            history[-1].result = f"change {last_change:.1f}%; {report}"
            print(f"   move: {report}", flush=True)
        elif previous is None:
            # First frame of this run: continue from the saved map (keys pressed at the end of
            # the previous run are accounted for here).
            print(f"   move: {explorer.observe(current, last_arrows, last_screen)}", flush=True)

        print(f"\n… step {memory.total_steps}: asking {provider.model}", flush=True)
        try:
            result, images = ask(
                provider, s, memory, history, current, previous, last_change, stuck, memory.total_steps, loop_lines, explorer
            )
        except (ProviderError, Exception) as e:  # keep playing through transient API errors
            print(f"step {step}: model call failed: {type(e).__name__}: {e}")
            log.write({"step": memory.total_steps, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
            step -= 1
            memory.total_steps -= 1
            last_arrows = []  # already accounted for; don't re-mark as blocked on retry
            time.sleep(5)
            continue

        if result.cost_usd is None:
            cost_known = False
        else:
            total_cost += result.cost_usd
        d = result.decision
        explorer.confirm_screen(d.screen_type.value, current, memory.total_steps)
        in_loop = bool(loop_lines)  # model was warned this step → let it close the box and leave
        loop_lines = loops.update(d)  # warning for the next step
        actions = limit_actions(d, s.max_actions_per_step, allow_after_advance=in_loop or bool(loop_lines))
        print_decision(memory.total_steps, result, total_cost if cost_known else None, actions)
        if loop_lines:
            print(f"⚠ dialogue loop: {loop_lines[0][:40]!r} keeps coming back")

        images_path = log.frame_path(memory.total_steps)
        images_path.write_bytes(images[-1].png)
        vision.rescale(current, 640).save(log.dir / "frames" / f"{memory.total_steps:05d}-raw.png")  # for offline analysis
        log.write(
            {
                "step": memory.total_steps,
                "time": time.time(),
                "model": result.model,
                "seconds": round(result.seconds, 2),
                "usage": vars(result.usage),
                "cost_usd": result.cost_usd,
                "last_change": last_change,
                "decision": d.model_dump(mode="json"),
                "executed": [a.model_dump(mode="json") for a in actions],
            }
        )

        memory.current_goal = d.current_goal.strip() or memory.current_goal
        # Drop first: the numbers refer to the notebook as shown in this step's prompt.
        dropped = memory.drop_notes(d.drop_notes, s.notes_shown)
        if dropped:
            print(f"notes− dropped {len(dropped)}: " + " | ".join(n[:40] for n in dropped))
        memory.add_note(d.note)
        for line in d.dialogue:
            memory.add_dialogue(line.speaker, line.text)
        memory.save(mem_path)

        history.append(
            StepRecord(
                step=memory.total_steps,
                screen_type=d.screen_type.value,
                actions=" ".join(controls.describe(a) for a in actions) or "(none)",
                plan=d.plan,
            )
        )

        previous = current
        last_arrows = [a.key.value for a in actions if a.key in controls.ARROWS]
        last_screen = d.screen_type.value
        explorer.note_actions(last_arrows, last_screen)
        if not s.dry_run:
            window.focus()
            for a in actions:
                controls.execute(a)
        time.sleep(s.settle_seconds)

        if s.budget_usd and cost_known and total_cost >= s.budget_usd:
            print(f"\nBudget ${s.budget_usd:.2f} reached (spent ${total_cost:.2f}). Stopping.")
            break
