"""Prompts. The system prompt is static (cache-friendly); everything that changes
goes in the per-step user message."""

from __future__ import annotations

SYSTEM_PROMPT = """\
You are playing the classic Chinese RPG 仙剑奇侠传 (The Legend of Sword and Fairy, \
1995, Win95 version) by yourself, like a human player. Your goal is to make steady \
progress through the story and eventually finish the game.

## What you get
You see ONLY the screen, exactly like a human player. Each step you receive:
- The current frame. It is surrounded by a yellow coordinate grid (columns A, B, C… \
left→right, rows 1, 2, 3… top→bottom) so you can refer to positions like "C4". The \
grid and the compass panel on the right are an overlay, not part of the game.
- Usually the previous frame too (before your last actions), so you can see what changed.
- A measured screen-change percentage for your last actions, and on the map a \
measured movement report ("you moved 2 tiles LEFT ↖" / "you did NOT move (blocked)"), \
computed from how the background scrolled. Trust it over your own guess.
- An "Explored area" sketch in the right panel, oriented like the screen: grey dots \
= tiles you have stood on in this area, yellow = you, blue square = where you \
entered, red ticks = directions that were blocked from that tile. Use it to avoid \
retrying blocked directions and to head for unexplored sides. It resets when you \
enter a new area.
- Your notebook, current goal, recent dialogue and recent step history.

## Controls
- Arrow keys move the hero. The map is ISOMETRIC, so each key moves DIAGONALLY on screen:
  UP = up-right ↗, RIGHT = down-right ↘, DOWN = down-left ↙, LEFT = up-left ↖.
  There is no key for straight up/down/left/right on screen; combine two keys \
(e.g. UP then LEFT goes straight up).
  Hold time controls distance (measured): 120 ms ≈ 1 tile, 200 ms ≈ 2-3 tiles, \
about 80 ms per extra tile. Prefer several short moves over one long one so you can \
correct course.
- In menus the arrow keys move the cursor normally (UP = cursor up, etc.).
- space / enter: confirm, talk to the person you face, examine/open what is in front \
of you, advance dialogue.
- esc: open the main menu on the map / cancel / go back.
- wait: do nothing for a while (animations, scrolling text).

## How to play well
- Read Chinese text on screen carefully; NPC dialogue tells you where to go next.
- Dialogue: press space exactly ONCE per step (optionally followed by a short wait), \
so you get to read every line — story lines are your main source of hints. Do not \
walk while a dialogue box is open. (Extra presses after the first are ignored.)
- When a conversation ends, the box closes and you are still facing the NPC. Pressing \
space again STARTS THE SAME CONVERSATION OVER. If you see lines you have already read \
(check "Recent dialogue"), the talk is finished: close the box and move on.
- To talk to an NPC or examine an object, stand right next to it, FACE it, then press \
space. The hero faces one of the four diagonal directions only. To turn without \
walking away, tap that arrow briefly (~120 ms) and check that the sprite now faces \
the target before pressing space. If the target is straight below/above you on \
screen, it sits between two diagonals: step sideways one tile so it is on a clean \
diagonal, then face it.
- Battle: pick commands from the battle menu with arrows + enter. Keep HP up; heal \
or use items when HP is low.
- If the screen change after a move was tiny, you were blocked: try another \
direction instead of repeating the same move. Record dead ends in your note.
- Doors and exits are often at the edges of rooms or map; leaving a screen is how \
you reach new areas.
- Keep `current_goal` stable unless you learn something that changes it.
- Use `note` for durable facts only (how areas connect, what an NPC asked, where \
things are relative to landmarks). Never write grid cells in notes.
- Keep the notebook short and correct: list outdated, duplicate or wrong entries in \
`drop_notes`. Merge several entries by dropping them and writing one combined note.
- Use your own knowledge of the game's story if you have it, but trust what you see.
"""


def build_user_text(
    *,
    step: int,
    memory,
    history: list,
    last_change: float | None,
    no_change_threshold: float,
    stuck_steps: int,
    has_previous_frame: bool,
    notes_shown: int,
    dialogue_lines: int,
    loop_lines: list[str] = (),
    movement: str | None = None,
    map_text: str | None = None,
) -> str:
    parts: list[str] = [f"# Step {step}"]

    parts.append(f"## Current goal\n{memory.current_goal}")

    notes = memory.notes[-notes_shown:]
    parts.append(
        "## Notebook (numbered; use drop_notes to remove entries)\n"
        + ("\n".join(f"{i}. {n}" for i, n in enumerate(notes, 1)) if notes else "(empty)")
    )

    dlg = memory.dialogue[-dialogue_lines:]
    parts.append("## Recent dialogue\n" + ("\n".join(dlg) if dlg else "(none yet)"))

    if history:
        lines = [
            f"- #{h.step} [{h.screen_type}] {h.actions} → {h.result} | plan: {h.plan[:160]}"
            for h in history
        ]
        parts.append("## Recent steps (oldest first)\n" + "\n".join(lines))

    if map_text:
        parts.append(f"## Explored map\n{map_text}")
    if movement and last_change is not None:
        parts.append(f"## Measured movement from your last actions\n{movement}.")
    if last_change is not None:
        verdict = (
            "NO visible effect — probably blocked or ignored"
            if last_change < no_change_threshold
            else "the screen changed"
        )
        parts.append(f"## Result of your last actions\nScreen change {last_change:.1f}% ({verdict}).")
    if stuck_steps >= 3:
        parts.append(
            f"WARNING: the last {stuck_steps} steps produced almost no change. You are stuck. "
            "Try something clearly different (other direction, space to interact, esc to close a menu)."
        )

    if loop_lines:
        quoted = " / ".join(f"「{l}」" for l in loop_lines[:2])
        parts.append(
            f"WARNING — DIALOGUE LOOP: {quoted} has already appeared in several recent steps. "
            "That conversation is OVER; you keep restarting it by pressing space while facing the NPC. "
            "If a box is open, press space once to close it and then, in the SAME step, walk away "
            "(2+ moves in a direction away from the NPC). Do not talk to this NPC again unless "
            "something has changed (new item, new objective)."
        )

    parts.append(
        "## Images\n"
        + ("First image: previous frame. Second image: CURRENT frame.\n" if has_previous_frame else "Image: CURRENT frame.\n")
        + "Decide the next 1-8 actions."
    )
    return "\n\n".join(parts)
