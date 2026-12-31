"""《重生2我独自逆袭》: a game made of films with real actors, with choices and little games that have to be answered in seconds, and a
city to plan the days in. The film runs by itself while the player watches; the guard of stage.py stops it the moment something
wants an answer."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from PIL import Image

from pal_llm import kit
from pal_llm.kit import INT, MAX_WAIT, NUM, STR, Report, Tool
from pal_llm.pictures import GROUND, changed

from . import frog, signs
from .people import People
from .stage import Sign

LONGEST = 60.0  # s of film at a time
QUIET = 6.0  # s more, to stop between two sentences and not within one
LINES = 24  # subtitles at a time
VIEW = 5.0  # s without a subtitle until another picture is kept
STILL = 1.2  # s without anything moving: no film
BLACK = 8.0  # s of that on a black screen, which is mostly the way from one film to the next
THERE = 30, 3.0  # px and s: an option that the player goes on without stays one it knows, as long as it is there
QUIET_BEFORE = 0.8  # s without a subtitle, when options float on the picture: nobody is cut short
WORDLESS = 20.0  # s without a subtitle: perhaps there are options that were not recognised
CELL = (640, 360)
PER_CELL = 4  # subtitles under one picture
FAST = 14  # clicks a second, at most
OUT = 100  # px: a tongue that reaches further is on its way
OVER = 2.5  # s without a tongue: the round is over
SPOTS = {"type": "array", "items": {"type": "object", "properties": {"x": NUM, "y": NUM}, "required": ["x", "y"]}}
FALL, DRIFT = "往下掉", "左右漂"
HIT = 0.6  # s: a dot that stays longer was not hit; its time is 0.8 s
ENOUGH, LONG = 2.3, 3.0  # s: the same for what has to be clicked many times; its time is 2.6 s, or a longer one that nobody knows (50 clicks: over 5 s)
BEYOND = 80  # px: a marker that comes further than this behind the middle of its aim was not stopped
HIT_DOTS = {
    "type": "boolean",
    "description": "看片子的时候冒出限时的白圆点就立刻替你点，冒出限时的箭头就立刻替你按对应的字母键，冒出要连点的青色圆点就替你连点，冒出横条就在白条滑进青色区时替你点，用在打斗和练拳里；不写就在第一个出现时停下来问你",
}
CHOICE, DOT, ARROW, MANY, SLIDE = "倒计时", "圆点", "箭头", "连点", "横条"
KEYS = {"w": "上", "s": "下", "a": "左", "d": "右"}


def look(f: np.ndarray, dots_are_seen_to: bool = False) -> Sign | None:
    """What the game has to be stopped for."""
    if signs.time_left(f):
        return Sign(CHOICE)
    if not dots_are_seen_to and (d := signs.prompt(f)):
        return Sign({"": DOT, signs.MANY: MANY}.get(d[2], ARROW), d[0], d[1], wait=0)
    if not dots_are_seen_to and (b := signs.bar(f)):
        return Sign(SLIDE, b.left, b.y, wait=0)
    return None


class Kit(kit.Kit):
    wrap_up = 10
    waits = ("wait", "watch")
    no_news = "没有看到新的画面"
    words = {
        "then_watch": "接着看",
        "hit_dots": "点圆点",
        "targets": "抓哪些",
        "per_second": "每秒",
        "who": "谁",
        "what": "发生了什么",
        "feeling": "心里话",
        "affection": "好感",
        "promise": "答应了",
        "settled": "了结",
        "before": "以前叫",
        "day": "第几天",
        "levels": "各人好感",
        "view": "现在怎么看",
        "changes": "改旧的",
        "drop": "删掉",
    }
    sections = {
        "controls": "操作：按键、菜单、小游戏怎么过，还没弄清的有哪些",
        "rules": "规则：行动力、属性、钱、好感、日程、存档等等，亲眼确认过的",
        "plan": "打算：现在是第几天，目标是什么，接下来几天怎么安排",
        "people": "人物：是谁，和我什么关系，只写现在的情况；往事都在人物档案里，这里不重复",
        "story": "经过：按天记下发生的大事、选了什么、后果是什么",
        "saves": "存档：哪一格是什么时候存的",
    }

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.people = People(self.state_dir / "people.jsonl" if self.state_dir else None)
        self._offered: list[tuple[int, int, int, int]] = []  # where the options were when the film was last stopped

    def opening(self) -> str:
        known = self.people.summary()
        return (super().opening() or "看画面就知道。") + (f"\n\n# 人物档案（每人最近的几笔，全部的用 recall_person 翻）\n{known}" if known else "")

    # --- people ------------------------------------------------------------------------
    def _where(self) -> dict:
        log = getattr(self.win, "log", None)
        return {"run": log.dir.name, "t": round(log.now(), 1)} if log else {}

    def note_person(self, a: dict) -> str:
        who = a["who"].strip()
        if a.get("settled") and a["settled"] not in self.people.promises(who):
            return f"没有记：{who} 没有这样一件没了结的事。现有的是：" + ("；".join(self.people.promises(who)) or "没有") + "。settled 要照抄。"
        said = {k: a.get(k) for k in ("day", "what", "feeling", "affection", "promise", "settled", "before")}
        return f"记下了，是第 {self.people.write('note', who=who, **said, **self._where())['id']} 笔。"

    def edit_person(self, a: dict) -> str:
        """What is wrong is told, the rest is done."""
        who, out = a["who"].strip(), []
        theirs = {x["id"] for x in self.people.of(who)}
        for x in a.get("changes") or []:
            if x["id"] in theirs:
                self.people.write("change", who=who, **x, **self._where())
            out.append(f"第 {x['id']} 笔" + ("改好了" if x["id"] in theirs else f"没有改：{who} 没有这一笔"))
        for i in a.get("drop") or []:
            if i in theirs:
                self.people.write("drop", who=who, id=i, **self._where())
            out.append(f"第 {i} 笔" + ("删掉了" if i in theirs else f"没有删：{who} 没有这一笔"))
        if a.get("view"):
            self.people.write("view", who=who, day=a["day"], view=a["view"], **self._where())
            out.append("现在怎么看，已换成新的")
        return "；".join(out or ["什么也没有改：view、changes、drop 至少写一样"]) + "。"

    def note_love(self, a: dict) -> str:
        out = []
        for x in a["levels"]:
            was = self.people.affection(x["who"])
            self.people.write("level", who=x["who"].strip(), day=a["day"], affection=x["affection"], **self._where())
            out.append(f"{x['who']} {x['affection']:g}%" + (f"（上次第{was[-1][0]}天 {was[-1][1]:g}%）" if was else "（第一次记）"))
        return "记下了：" + "，".join(out) + "。"

    def recall_person(self, a: dict) -> str:
        known = self.people.names()
        return self.people.tell(a["who"]) if self.people.name(a["who"]) in known else f"档案里没有 {a['who']}。有的是：" + ("、".join(known) or "还没有人") + "。"

    # --- the game goes on and is held -------------------------------------------------
    def resume(self, tool: str = "") -> None:
        if (guard := getattr(self.win, "guard", None)) is not None:
            guard.on = True
        super().resume(tool)

    @property
    def caught(self) -> str:
        return getattr(self.win, "caught", "")

    def settle(self, timeout: float = 1.2, still: float = 0.25) -> np.ndarray:
        """Not longer than until something wants an answer."""
        f, since, end = self.win.capture(), self.win.now(), self.win.now() + timeout
        while self.win.now() < end and self.win.now() - since < still and not self.caught:
            self.win.sleep(0.05)
            g = self.win.capture()
            if changed(f, g) > 0.01:
                since = self.win.now()
            f = g
        return f

    def halt(self, *a) -> str:
        """A shortcut does not go on over something that has to be answered in time."""
        return "出现了要在限定时间里回答的东西，游戏已经替你停住，看看要怎么答" if self.caught else super().halt(*a)

    def describe(self) -> str:
        full = np.asarray(self.win.capture_full())
        if d := signs.dot(full):
            x, y = d[0] * 1280 / full.shape[1], d[1] * 720 / full.shape[0]
            return (
                f"画面上有一个限时的白圆点，在 ({x:.0f}, {y:.0f})，还剩 {d[2]:.0%}：要在外圈的白弧走完之前点它，不点就算没做到。你想的时候它不会走。"
                "这样的点往往一个接一个，每个不到一秒。想点，就用 watch 并写上 hit_dots，程序会替你马上点掉这一个和后面的每一个；不想点，就接着看。"
            )
        if d := signs.many(full):
            x, y = d[0] * 1280 / full.shape[1], d[1] * 720 / full.shape[0]
            return (
                f"画面上有一个要连点的青色圆点，在 ({x:.0f}, {y:.0f})，还剩 {d[2]:.0%}：要在外圈走完之前（一共不到三秒）点够次数，次数写在它上面，比如 0/12。你想的时候它不会走。"
                "你自己点来不及。想点，就用 watch 并写上 hit_dots，程序会替你连点，直到它消失；不想点，就接着看。"
            )
        if d := signs.arrow(full):
            x, y = d[0] * 1280 / full.shape[1], d[1] * 720 / full.shape[0]
            return (
                f"画面上有一个限时的箭头，在 ({x:.0f}, {y:.0f})，指向{KEYS[d[2]]}：要在一秒之内按字母键 {d[2].upper()}（不是方向键），不按就算没做到。你想的时候它不会走。"
                "这样的箭头往往一个接一个，方向不定。想按，就用 watch 并写上 hit_dots，程序会替你马上按掉这一个和后面的每一个；不想按，就接着看。"
            )
        if b := signs.bar(full):
            k = 1280 / full.shape[1]
            return (
                f"画面上有一根横条，白条正往右滑，现在在 {b.marker * k:.0f}，滑进青色区（x 从 {b.left * k:.0f} 到 {b.right * k:.0f}）的时候点一下鼠标才算数，滑过头就算没做到，整条变红。你想的时候它不会走。"
                "整个过程不到两秒，每条快慢不同，你自己点很难点准。想点，就用 watch 并写上 hit_dots，程序会量好速度替你点，后面的每一条也是；不想点，就接着看。"
            )
        left = signs.time_left(full)
        return f"画面下方有倒计时的横线，还剩 {left / signs.FULL:.0%}。你想的时候它不会走，一动手就接着走。" if left else ""

    # --- films ------------------------------------------------------------------------
    def _strike(self, on: bool) -> None:
        if (striker := getattr(self.win, "striker", None)) is not None:
            striker.on, striker.hits = on, []

    def _striking(self) -> bool:
        return getattr(getattr(self.win, "striker", None), "on", False)

    def _busy(self) -> bool:
        return self._striking() and self.win.striker.busy()

    @staticmethod
    def _same(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        """Is it the same option, a little further up or down?"""
        return max(abs(p - q) for p, q in zip(a, b, strict=True)) <= THERE[0]

    def _struck(self) -> str:
        """What has become of the dots. One that is gone soon after the click was hit; the others stay until their time is up."""
        hits = getattr(getattr(self.win, "striker", None), "hits", [])
        many = [h for h in hits if h.get("key") == signs.MANY]
        slides = [h for h in hits if h.get("key") == signs.SLIDE]
        hits = [h for h in hits if h.get("key") not in (signs.MANY, signs.SLIDE)]
        good = sum(h["seen"] - h["at"] < HIT for h in hits)
        said = f"途中冒出 {len(hits)} 个要马上点的白圆点或要马上按的箭头，程序替你做了，看样子做到 {good} 个。" if hits else ""
        for h in many:
            stay = h["seen"] - h["at"]
            fate = "看样子点够了" if stay < ENOUGH else "看样子没点够" if stay < LONG else "点够没有要看后面的画面"
            said += f"途中冒出一个要连点的青色圆点，程序替你点了 {h['clicks']} 下，{fate}。"
        if slides:  # one that was hit goes no further
            good = sum(h["end"] <= h["x"] + BEYOND for h in slides)
            said += f"途中冒出 {len(slides)} 根滑白条的横条，程序替你点了 {sum(h['clicks'] for h in slides)} 根，看样子点中 {good} 根。"
        return said

    def watch(self, seconds: float = 40, hit_dots: bool = False) -> Report:
        """Let the film run, and collect what is said."""
        if not (hit_dots and self._striking()):  # on already since the click that began the film
            self._strike(hit_dots)
        try:
            r = self._watch(seconds)
            return Report(self._struck() + r.text, r.pages, r.ok, r.stop, r.acted)
        finally:
            self._strike(False)

    def _watch(self, seconds: float) -> Report:
        seconds = max(1.0, min(LONGEST, seconds))
        began = moved = self.win.now()
        kept: list[tuple[np.ndarray, bool]] = []  # picture, are there new words in it?
        before = self.win.capture()
        waiting: np.ndarray | None = None  # words seen once: they may still be fading in
        shown, why, spoke, last = None, "", began, began
        floating, options, menu, looked = signs.Floating(), [], False, began
        # An exercise can have its 放弃 on the picture all the time. The player has been told of it and goes on, with the program at the
        # dots and bars: no reason to stop again. Where each such option is, and when it was last seen.
        known, self._offered = [(b, began) for b in self._offered] if self._striking() else [], []
        while True:
            self.win.sleep(0.07)
            full = np.asarray(self.win.capture_full())
            now, shape = self.win.now(), signs.subtitle(full)
            if shape is not None and (shown is None or not signs.same_words(shape, shown)):
                if waiting is not None and signs.same_words(shape, waiting):
                    kept.append((full, True))
                    shown, waiting, last = shape, None, now
                else:
                    waiting = shape
            elif shape is None:
                shown = waiting = None
            if shape is not None:
                spoke = now
            elif now - last >= VIEW:
                kept.append((full, False))
                last = now
            if now - looked >= 0.25:
                looked = now
                if signs.time_left(full):  # the player knows of these, and lets the time run out
                    floating, options, menu = signs.Floating(), [], False
                else:
                    options, menu = floating.sees(now, full), signs.moves(full)
                    there = [g[1][-1] for g in floating.seen if g[2] == now]
                    known = [(b, now if any(self._same(b, q) for q in there) else t) for b, t in known if now - t < THERE[1]]
            f = self.native(Image.fromarray(full))
            if changed(before, f, 10) > 0.0008:
                before, moved = f, now
            if self.caught:
                why = {
                    DOT: "冒出了一个要马上点的白圆点，已经替你停住了",
                    ARROW: "冒出了一个要马上按的箭头，已经替你停住了",
                    MANY: "冒出了一个要连点的青色圆点，已经替你停住了",
                    SLIDE: "冒出了一根滑白条的横条，已经替你停住了",
                }.get(self.caught, "出现了要在限定时间里回答的东西，已经替你停住了")
            elif now - spoke >= QUIET_BEFORE and not self._busy() and (menu or any(not any(self._same(b, q) for b, _ in known) for q in options)):
                why = "画面上有选项，没有倒计时，在等你选"
            elif now - moved >= (STILL if f.max() > 40 else BLACK):
                why = "画面停住不动了，也许在等你操作"
            elif now - spoke >= WORDLESS and now - began < seconds and not self._striking():  # in a fight nobody says much
                why = f"{WORDLESS:.0f} 秒没有人说话了，看看是不是在等你选"
            elif sum(new for _, new in kept) >= LINES or now - began >= seconds:
                if shape is None or now - began >= seconds + QUIET:
                    why = "时间到了，片子还没放完" if now - began >= seconds else "话攒得够多了，片子还没放完"
            if why:
                break
        self._offered = [*options, *(b for b, _ in known if not any(self._same(b, q) for q in options))]
        took, n = self.win.now() - began, sum(new for _, new in kept)
        said = f"看到 {n} 句字幕，按先后附在图里，每张画面下面是从那时起说的几句。" if n else "这一段没有字幕。"
        said += "一直挂在画面上的那个选项没有再为它停。" if known and took > THERE[1] else ""
        return Report(f"放了 {took:.0f} 秒。{said}停下的原因：{why}。", self._cells(kept), acted=bool(n))

    def _cells(self, kept: list[tuple[np.ndarray, bool]]) -> list[np.ndarray]:
        """Pictures with the words that were said from then on, large enough to read."""
        rows, cols = signs.WORDS
        height = (rows.stop - rows.start) // 2 + 4
        out, room = [], 0
        for f, words in kept:
            if not (words and room):
                out.append(Image.new("RGB", (CELL[0], CELL[1] + height * PER_CELL), (12, 12, 16)))
                out[-1].paste(Image.fromarray(f).resize(CELL, Image.Resampling.BOX), (0, 0))
                room = PER_CELL if words else 0
            if words:
                strip = Image.fromarray(f[rows, cols]).resize((CELL[0], height - 4), Image.Resampling.BOX)
                out[-1].paste(strip, (0, CELL[1] + (PER_CELL - room) * height + 2))
                room -= 1
        return [np.asarray(x) for x in out]

    def sheet(self, pages: list[np.ndarray]) -> Image.Image:
        if any(p.shape[1] != CELL[0] for p in pages):
            return super().sheet(pages)
        out, y = Image.new("RGB", (2 * CELL[0] + 24, len(pages) * (pages[0].shape[0] + 8)), GROUND), 4
        for i in range(0, len(pages), 2):  # as high as the words in this row need it
            row = [Image.fromarray(p) for p in pages[i : i + 2]]
            high = max(int(np.nonzero((p != (12, 12, 16)).any((1, 2)))[0].max(initial=0)) + 6 for p in pages[i : i + 2])
            for k, im in enumerate(row):
                out.paste(im.crop((0, 0, CELL[0], high)), (4 + k * (CELL[0] + 12), y))
            y += high + 8
        return out.crop((0, 0, out.width if len(pages) > 1 else CELL[0] + 8, y))

    # --- quick hands --------------------------------------------------------------------
    def fast(self, x: float | None, y: float | None, key: str, seconds: float, per_second: float) -> Report:
        """The same click or key again and again, for games that ask for it."""
        before = self.win.capture()
        if key and (bad := self._unknown([key])):
            return Report(f"没有按：没有叫 {bad} 的键。", ok=False)
        if not key and (x is None or y is None or not self._inside(before, x, y)):
            return Report("没有点：要写明画面里的 x 和 y，或者写明按哪个键。", ok=False)
        seconds, gap = max(0.2, min(MAX_WAIT, seconds)), 1 / max(1, min(FAST, per_second))
        n, began, pages, kept = 0, time.monotonic(), [], 0.0
        while (gone := time.monotonic() - began) < seconds and not (self.caught and n):
            at = time.monotonic()
            self.win.quick(key, x, y)
            n += 1
            if gone - kept >= seconds / 4:
                pages.append(self.win.capture())
                kept = gone
            time.sleep(max(0.0, gap - (time.monotonic() - at)))
        what = f"按了 {n} 下 {key}" if key else f"在 ({x:g}, {y:g}) 点了 {n} 下"
        return Report(f"{time.monotonic() - began:.1f} 秒里{what}。" + self._difference(before), pages[:4], acted=True)

    # --- the frog -----------------------------------------------------------------------
    def grab(self, targets: list[dict], moving: str = "", avoid: list[dict] = (), seconds: float = LONGEST, bombs: int = 0) -> Report:
        """The frog's tongue: click when it points at the target, then wait until it is back, one target after another."""
        if moving:
            return self._hunt(targets, moving, avoid, seconds, bombs)
        end, out, pages = self.win.now() + LONGEST, [], []
        self.win.hands.wake()
        for i, p in enumerate(targets, 1):
            goal = signs.towards(p["x"] * 1.5 + 0.5, p["y"] * 1.5 + 0.5)
            what = f"第 {i} 个 ({p['x']:g}, {p['y']:g})"
            if abs(goal) > signs.SWINGS - 2:
                out.append(f"{what}：舌头摆不到那个方向")
                continue
            if (shot := self._shoot(goal, min(end, self.win.now() + 12))) is None:
                out.append(f"{what}：没有等到会摆的舌头，这一局大概结束了")
                break
            went, speed = shot
            self.win.lag += float(np.clip((went - goal) / speed / 2, -0.02, 0.02))  # too far: click sooner the next time
            furthest, page, back = 0.0, None, self.win.now() + 15
            while self.win.now() < back and (t := self._tongue()) and t[1] > OUT:
                if t[1] > furthest:
                    furthest, page = t[1], self.win.capture()
                self.win.sleep(0.02)
            pages += [page] if page is not None else []
            out.append(f"{what}：吐出去的方向偏了 {abs(went - goal):.1f} 度")
            if self.win.now() >= end or self.caught:
                break
        self.win.sleep(0.3)  # what it has brought is counted now
        return Report("；".join(out) + "。抓到了什么、加了几分，看画面。", pages[:8], acted=True)

    def _hunt(self, targets: list[dict], moving: str, avoid: list[dict], seconds: float, bombs: int = 0) -> Report:
        """The same for what does not stand still: the program follows everything and clicks whenever it is worth it (frog.best)."""
        t, f = self.win.newest
        named = [(q["x"] * 1.5, q["y"] * 1.5) for q in targets], [(q["x"] * 1.5, q["y"] * 1.5) for q in avoid]
        thieves, had = frog.Thieves(bombs), bombs
        if moving == DRIFT:
            thieves.follow(t, f)  # these are not followed by their looks, though the player may have pointed at them
            named = tuple([p for p in some if all(np.hypot(p[0] - q.x, p[1] - q.y) > 80 for q in thieves.all)] for some in named)
            things = [frog.Drifting(str(i), x, y, True, t, f) for i, (x, y) in enumerate(named[0], 1)]
            things += [frog.Drifting(f"要躲的 {i}", x, y, False, t, f) for i, (x, y) in enumerate(named[1], 1)]
            if not named[0]:
                return Report("左右漂的要在 targets 里写明抓哪些。", ok=False)
        else:
            rain = frog.Rain([frog.Drifting("", x, y, False, t, f).look for x, y in named[1]])
        now = self.win.now
        end, there, why = now() + min(seconds, LONGEST), now(), "时间到了"
        shots, pages, seen, clicked, furthest, page = 0, [], [], None, 0.0, None
        bombed, flies, flight = -9.0, frog.FLIES, []  # s; px/s, faster when that was bought; how far out the tongue was and when
        target, away, left = None, 0.0, 0.0  # what the tongue is out for, how long that takes, and since when
        self.win.hands.wake()
        while now() < end and not self.caught:
            if self.win.newest[0] <= t:
                time.sleep(0.001)
                continue
            t, f = self.win.newest
            tongue = signs.tongue(f, rgb=False)
            out = tongue[0] if tongue and tongue[1] > OUT else None
            if moving == DRIFT:
                for q in things:
                    q.follow(t, f, out)
                if all(q.gone for q in things if q.good):
                    why = "要抓的都不见了" if any(q.taken for q in things if q.good) else "要抓的都跟丢了"
                    break
                thieves.follow(t, f, out)
                if thieves.bombs and any(q.taken for q in thieves.all) and t - bombed > 1:
                    self.win.quick("space", None, None)
                    thieves.bombs, bombed = thieves.bombs - 1, t
            else:
                rain.follow(t, f)
                things = rain.known()
            if not tongue:
                if now() - there > OVER:
                    why = "舌头不见了，这一局大概结束了"
                    break
                continue
            there, (angle, reach) = now(), tongue
            if reach > OUT:
                if clicked:  # it went out at another angle than it was meant to: click sooner or later the next time
                    self.win.lag += float(np.clip((angle - clicked[1]) / clicked[2] / 3, -0.01, 0.01))
                    shots, clicked, left = shots + 1, None, t
                if reach > furthest:
                    furthest, page = reach, f
                flight = [*(flight if flight and t - flight[-1][0] < 0.1 else []), (t, reach)]
                near = [p for p in flight if p[1] < frog.IN_SIGHT]
                if len(flight) == len(near) >= 4 and min(b[1] - a[1] for a, b in zip(flight, flight[1:], strict=False)) > 0:
                    flies = float(np.polyfit(*np.transpose(flight), 1)[0])
                seen = []
                continue
            if page is not None:
                pages, furthest, page = [*pages, self._small(page)], 0.0, None
                if target and t - left < away + 0.4:  # back so soon: it has brought something
                    target.gone = True
                target = None
            if clicked and time.perf_counter() - clicked[0] < 0.4:
                continue
            clicked = None
            seen = [*(seen[-4:] if seen and t - seen[-1][0] < 0.1 else []), (t, angle)]
            steps = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(seen, seen[1:], strict=False)]
            if len(steps) < 3 or min(steps) * max(steps) <= 0:
                continue
            speed, ahead = (seen[-1][1] - seen[0][1]) / (seen[-1][0] - seen[0][0]), time.perf_counter() - t + self.win.lag
            if moving == DRIFT:
                wait, good = frog.best([*things, *thieves.known()], t + ahead, angle + speed * ahead, speed, flies)[:2]
            else:
                wait, good, target, away = frog.plan(things, t + ahead, angle + speed * ahead, speed, flies)
            if wait < 0.03 and good > 0.3:
                self.win.quick("", 640, 400)
                clicked = time.perf_counter(), angle + speed * ahead, speed
        self.win.sleep(0.3)
        got, lost = ("、".join(q.name for q in things if moving == DRIFT and q.good and q.gone and q.taken == by) for by in (True, False))
        if moving == DRIFT and named[1] and all(q.gone for q in things):
            why, got, lost = "画面整个变了，多半是达标了或者到时间了", "", ""
        text = f"程序跟着{moving}的东西打了 {shots} 下，{why if not self.caught else '出现了要马上回答的东西'}。" + (f"多半抓到了的：{got}。" if got else "")
        text += f"没有抓到、是跟丢了或者被别的拿走了的：{lost}；还在画面上的话，按现在的位置重新指。" if lost else ""
        text += f"炸了 {had - thieves.bombs} 个小偷，还剩 {thieves.bombs} 颗炸弹。" if had else ""
        few = [pages[i] for i in sorted({round(i) for i in np.linspace(0, len(pages) - 1, 8)})] if pages else []
        return Report(text + "一共几分，看画面。", few, acted=True)

    @staticmethod
    def _small(f: np.ndarray) -> np.ndarray:
        """A picture of the window in the size the player sees."""
        return np.asarray(Image.fromarray(f[..., 2::-1]).resize((1280, 720)))

    def _tongue(self) -> tuple[float, float] | None:
        return signs.tongue(self.win.newest[1], rgb=False)

    def _shoot(self, goal: float, end: float) -> tuple[float, float] | None:
        """Clicks as the tongue comes to this angle; returns the one it went out at, and how fast it was swinging."""
        seen: list[tuple[float, float]] = []  # time, angle
        while self.win.now() < end and not self.caught:
            t, f = self.win.newest
            if (seen and t <= seen[-1][0]) or not (now := signs.tongue(f, rgb=False)) or now[1] > OUT:
                time.sleep(0.002)
                continue
            seen = [*(seen[-4:] if seen and t - seen[-1][0] < 0.1 else []), (t, now[0])]
            steps = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(seen, seen[1:], strict=False)]
            if len(steps) < 3 or min(steps) * max(steps) <= 0:  # not long enough, or at the end of its swing
                continue
            speed = (seen[-1][1] - seen[0][1]) / (seen[-1][0] - seen[0][0])
            wait = (goal - seen[-1][1]) / speed + seen[-1][0] - self.win.lag - time.perf_counter()
            if not -0.004 <= wait <= 0.04:
                continue
            time.sleep(max(0.0, wait))
            self.win.quick("", 640, 400)
            for _ in range(40):
                time.sleep(0.01)
                if (now := self._tongue()) and now[1] > OUT:
                    return now[0], speed
            seen = []
        return None

    def _then(self, do: Callable[[dict], Report], a: dict) -> Report:
        """A click or a key, and the film after it. The first arrow can come within a second: the program is ready from the start."""
        hit_dots = a.get("hit_dots", False)
        if hit_dots and a.get("then_watch"):
            self._strike(True)
        report = do(a)
        if not a.get("then_watch") or not report.ok or self.caught:
            self._strike(False)
            return report
        self._offered = []  # it has just chosen: whatever comes now is new, also in the same place
        more = self.watch(hit_dots=hit_dots)
        return Report(report.text + more.text, [*report.pages, *more.pages] if all(p.shape[1] == CELL[0] for p in report.pages) else more.pages, more.ok, more.stop, True)

    def tools(self) -> list[Tool]:
        usual = {t.name: t for t in super().tools()}
        for name in ("click", "press_keys"):
            t = usual[name]
            t.required = t.required or list(t.props)
            t.props = {**t.props, "then_watch": {"type": "boolean", "description": "做完就接着看片子（和 watch 一样），省一步；选完选项多半要这样"}, "hit_dots": HIT_DOTS}
            t.do = lambda a, do=t.do: self._then(do, a)
        return [
            Tool("watch", "看片子",
                 f"让片子接着放，最多 {LONGEST:g} 秒，把字幕一句句收好拼成图给你看。冒出选项或限时的小游戏、画面停住不动、或者一直没有人说话、时间到了就停，并说明是哪一样。时间到的时候尽量停在两句话之间。",
                 {"seconds": NUM, "hit_dots": HIT_DOTS}, lambda a: self.watch(a.get("seconds", 40), a.get("hit_dots", False)), [], move=True),
            usual.pop("click"),
            Tool("fast", "连点",
                 f"在一个地方飞快地连续点击，或者连续按一个键，用在要连点、连按的小游戏里。填 x 和 y 就是点击，填 key 就是按键；seconds 最多 {MAX_WAIT:g} 秒，per_second 是每秒几下，最多 {FAST}。途中留几张画面。",
                 {"x": NUM, "y": NUM, "key": STR, "seconds": NUM, "per_second": INT},
                 lambda a: self.fast(a.get("x"), a.get("y"), a.get("key", ""), a["seconds"], a.get("per_second", 10)), ["seconds"], move=True),
            Tool("grab", "抓东西",
                 "上班小游戏里青蛙的舌头。东西不动时：按先后在 targets 里写明要抓的在画面里的位置，程序看着舌头摆动，正好指向它时点下去，等舌头收回来再抓下一个；方向是直的，路上先碰到别的东西就会抓到别的。"
                 f"东西会动时一定要填 moving，程序自己盯着、算好提前量，一下接一下地打，直到抓完、这一局结束或到了 seconds 秒。“{DRIFT}”：targets 写所有要抓的、avoid 写所有要躲的现在在哪里，点准它们的中间，程序会跟着它们走。"
                 "紫衣小偷不用指，程序自己认：bombs 写这一局带了几颗炸弹，有炸弹就先钩小偷，钩住了自动按空格炸掉；没有炸弹就绕开它们。"
                 f"“{FALL}”：不用写 targets，掉下来的程序自己认，新掉的也算；画面上有要躲的种类，就在 avoid 里指一个给它看。最多一分钟，所以一开局就用，别先花时间看。",
                 {"targets": SPOTS, "moving": {"type": "string", "enum": [DRIFT, FALL]}, "avoid": SPOTS, "seconds": NUM, "bombs": INT},
                 lambda a: self.grab(a.get("targets", []), a.get("moving", ""), a.get("avoid", []), a.get("seconds", LONGEST), a.get("bombs", 0)), [], move=True),
            *usual.values(),
            Tool("note_person", "记人物",
                 "在人物档案里给某个人记一笔，换了对话也在。what 写你们之间发生了什么，对方说了什么要紧的话；feeling 写你当时的心里话；affection 是画面上看到的好感百分数；promise 是你新答应的事；settled 是办到了或者食言了的那件，照抄原话；before 是以前不知道名字时你记的叫法。后面五样没有就不写。",
                 {"who": STR, "day": INT, "what": STR, "feeling": STR, "affection": NUM, "promise": STR, "settled": STR, "before": STR},
                 self.note_person, ["who", "day", "what"], picture=False),
            Tool("edit_person", "改人物",
                 "更新人物档案。view 是“现在怎么看这个人”，整段换成新的：是什么人，你们现在什么关系，你对对方什么感觉、为什么；changes 按编号改旧的几笔，只写要改的部分；drop 按编号删掉过时的、记错的，或者已经并进别处的。三样写要用的就行。",
                 {"who": STR, "day": INT, "view": STR,
                  "changes": {"type": "array", "items": {"type": "object", "properties": {"id": INT, "day": INT, "what": STR, "feeling": STR, "promise": STR, "settled": STR}, "required": ["id"]}},
                  "drop": {"type": "array", "items": INT}},
                 self.edit_person, ["who", "day"], picture=False),
            Tool("note_love", "记好感", "把“恋爱”页上看到的好感一次记下，并告诉你和上次比变了多少。",
                 {"day": INT, "levels": {"type": "array", "items": {"type": "object", "properties": {"who": STR, "affection": NUM}, "required": ["who", "affection"]}}},
                 self.note_love, picture=False),
            Tool("recall_person", "翻人物", "翻出人物档案里某个人的全部往事、好感和还没了结的约定。", {"who": STR}, self.recall_person, picture=False),
        ]  # fmt: skip
