"""What the player remembers between conversations: a few short sections, kept up to date by the model."""

from __future__ import annotations

import difflib
import json
from pathlib import Path

from .language import Both, say

SECTIONS = {
    "controls": Both("操作：哪个键、点哪里会发生什么，菜单怎么走，还没弄清的有哪些", "Controls: what each key and click does, how to get through the menus, what is still unclear"),
    "quest": Both("任务：当前任务、未完成的任务、谁托付的、下一步做什么", "Quests: the current one, unfinished ones, who gave them, what to do next"),
    "places": Both("地点：各地怎么相通，哪里有什么人和东西", "Places: how they connect, which people and things are where"),
    "story": Both("剧情：到目前为止发生的事，简短概括", "Story: what has happened so far, in short"),
    "lessons": Both("经验：这个游戏里什么管用、什么不管用（打法、死路、规则）", "Lessons: what works in this game and what does not (tactics, dead ends, rules)"),
}


class Journal:
    def __init__(self, path: Path | None = None, about: dict[str, str] | None = None):
        """`about`: the sections and what belongs in each."""
        self.path, self.about = path, {k: say(v) for k, v in (about or SECTIONS).items()}
        self.sections = {k: "" for k in self.about}
        if path and path.exists():
            self.sections.update(json.loads(path.read_text(encoding="utf-8")))

    def write(self, section: str, text: str) -> None:
        self.sections[section] = text.strip()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.sections, ensure_ascii=False, indent=1), encoding="utf-8")

    def render(self) -> str:
        return "\n\n".join(f"## {k}\n{v or say('（空）', '(empty)')}" for k, v in self.sections.items())

    def titles(self) -> dict[str, str]:
        """What the recording calls the sections."""
        return {k: v.partition(say("：", ":"))[0] for k, v in self.about.items()}

    def sizes(self) -> str:
        return say("，", ", ").join(say(f"{k} {len(v)} 字", f"{k} {len(v)} characters") for k, v in self.sections.items())


class Notes:
    """The journal as one conversation knows it.

    Two conversations have it open at once: the one that plays, and the one before it, which is still bringing it up
    to date. Neither may undo what the other has written, and each can be told what the other has changed."""

    def __init__(self, journal: Journal):
        self.journal = journal
        self.known = dict(journal.sections)

    def edit(self, section: str, changes: list[dict]) -> str:
        """Change single sentences. What can be changed is changed, and the rest is reported."""
        text, known, wrong = self.journal.sections[section], self.known[section], []
        for i, c in enumerate(changes, 1):
            old, new = c["old"].strip("\n"), c["new"].strip("\n")
            if not old:
                text, known = f"{text}\n{new}", f"{known}\n{new}"
            elif (n := text.count(old)) == 1:
                text = _put(text, old, new)
                known = _put(known, old, new) if known.count(old) == 1 else known
            else:
                why = say(f"在这一部分里有 {n} 处，多抄几个字才分得清。", f" is there {n} times in this section; copy a few more words to tell them apart.") if n else say("在这一部分里找不到，要和原文一字不差。", " is not in this section; it has to match the text exactly.")
                wrong.append(say(f"第 {i} 处没有改：“{old[:30]}”", f'Change {i} not made: "{old[:30]}"') + why)
        self.journal.write(section, text)
        self.known[section] = known.strip()
        good, size = len(changes) - len(wrong), len(self.journal.sections[section])
        return "\n".join([say(f"改好 {good} 处，{section} 现在 {size} 字。", f"{good} changes made; {section} now has {size} characters."), *wrong]) + (self.news(section) if wrong else "")

    def write(self, section: str, text: str) -> str:
        if self.known[section] != self.journal.sections[section]:
            no = say(
                "没有写入：这一部分刚被另一段对话改过，整块重写会把它的改动盖掉。看过下面的改动再写一次，或者用 edit_journal 只改几句。",
                "Not written: another conversation has just changed this section, and rewriting all of it would undo that. Look at its changes below and write again, or use edit_journal for single sentences.",
            )
            return no + self.news(section)
        self.journal.write(section, text)
        self.known[section] = self.journal.sections[section]
        return say(f"已写入，{section} 现在 {len(self.known[section])} 字。", f"Written; {section} now has {len(self.known[section])} characters.")

    def news(self, *sections: str) -> str:
        """What another conversation has changed since this one last knew it. Told once."""
        out = []
        for k in sections or self.journal.about:
            gone, new = differences(self.known[k], self.journal.sections[k])
            self.known[k] = self.journal.sections[k]
            if gone or new:
                out.append("\n".join([f"## {k}", *(say(f"去掉：{x[:20]}…", f"Removed: {x[:40]}…") for x in gone), *(say(f"新：{x}", f"New: {x}") for x in new)]))
        return "\n\n" + "\n".join([say("# 笔记本里被另一段对话改过的几行", "# Lines of the journal changed by another conversation"), *out]) if out else ""


def differences(old: str, new: str) -> tuple[list[str], list[str]]:
    """The lines only the old text has, and those only the new one has."""
    a, b = old.split("\n"), new.split("\n")
    parts = [x for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if x[0] != "equal"]
    return [x for _, i, j, _, _ in parts for x in a[i:j] if x.strip()], [x for _, _, _, i, j in parts for x in b[i:j] if x.strip()]


def _put(text: str, old: str, new: str) -> str:
    """A line that loses all its words goes too."""
    a = text.index(old)
    b = a + len(old)
    if not new and text[:a].endswith("\n") and (text[b : b + 1] in ("\n", "")):
        a -= 1
    return text[:a] + new + text[b:]
