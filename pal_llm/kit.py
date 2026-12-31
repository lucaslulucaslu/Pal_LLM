"""What the program can do in one particular game.

`Kit` as it stands here fits every game: it sees the picture, presses keys, moves the mouse and waits. games/<name>/kit.py
makes a better one for its game by overriding whatever it knows better, usually

    facts, see()        what is recognised in a single picture, each with a question in words that it answers
    tools()             more tools for the player: return [*super().tools(), Tool(...)]
    describe()          what is added to every result ("in a fight, 120 of 300 left")
    situation(), halt() when a shortcut of the player's has to stop
    here(), chart()     where the hero is, and a map, if one can be drawn from the pictures

Frames are numpy arrays, height x width x 3, RGB, as `native` makes them of the window. Positions (x, y) are the same in the
frames, in the picture the player sees and in everything done with the mouse. Everything comes from the picture alone."""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .controls import BUTTONS, KEYS
from .language import Both, say
from .pictures import changed, differing, fit, rulers, strips, widened

NUM, INT, STR = {"type": "number"}, {"type": "integer"}, {"type": "string"}
MAX_HOLD = 15.0  # s one action may keep keys pressed
MAX_WAIT = 30.0
MAX_PRESS = 3.0  # for one click; the cursor may be the one of the user
MAX_SCROLL = 100  # notches at a time, 0.05 s each; players have asked for 47, in a list of saved games
SAME = 0.002  # less of the picture than this changes by itself on a screen that stands still
# But a number that goes from 1 to 2 is as little, and was told as no change at all: so it was with some 118 of 150 such reports in
# the recordings of one game. They had 62 px and more of 1280 x 720 that differed, the others 3 at most. This is 14 px.
NOTHING = 1.5e-5
# Grass, mist and torches never stand still. Measured on 236 steps in the recordings of a game with much of that: clicks that hit
# nothing changed up to 0.077 of the picture, up to 0.14 of that away from where it went on moving, and in the second after them
# up to 2.7 times as much moved (four with less than 0.008 went beyond that, and pass unnoticed). Of the clicks that did
# something, none was below all three: they left 0.16 and more, or 4 times as much moved after them.
ALIVE = 0.08  # of the picture: whatever changes more is not taken for something that moves by itself
WATCH = 1.0  # s to see what goes on moving
BESIDE = 8  # px around it that belong to it
ELSEWHERE = 0.15  # of the change: less than this away from there does not count
LIVELIER = 3  # times the change: if more moves afterwards, the step has set something going


@dataclass
class Report:
    """What happened, for the model."""

    text: str
    pages: list[np.ndarray] = field(default_factory=list)  # pictures from on the way, such as pages of a dialogue
    ok: bool = True  # False: it was not done
    stop: str = ""  # why a shortcut must not simply go on, where nothing else shows it
    acted: bool = False  # True: something clearly came up on the way, even if the screen is now as it was before


@dataclass
class Tool:
    name: str
    label: str  # two to four characters for the recording
    description: str  # for the player: what it does and what it reports; no advice on how to play
    props: dict  # argument → JSON schema
    do: Callable[[dict], Report | str]
    required: list[str] | None = None  # None: all of them
    picture: bool | Callable[[], Image.Image] = True  # True: acts in the game, then shows the screen. Otherwise the game stays held; a function supplies another picture
    move: bool = False  # may be a step of a shortcut


class Kit:
    size = (1280, 720)  # frames are the window's picture shrunk to fit into this
    crisp = False  # True: pixel graphics, recorded and shown without any loss
    film = False  # True: the window's own picture, larger than the frames, is recorded beside them, for videos
    direct = False  # True: the picture is copied straight from the window, four times as fast. Many games show nothing there
    facts: dict[str, str] = {}  # name → question about a single picture; see() has the answers
    states: dict[str, str] = {}  # word → what it means, for situation() and the player's shortcuts
    failed: tuple[str, ...] = ()  # words in a report that mean: the tool did not do what it was asked to (besides ok=False)
    waits: tuple[str, ...] = ("wait",)  # tools that only let time go by: a shortcut goes on after them even if nothing has changed
    words: dict[str, str] = {}  # argument → how the recording calls it
    no_news = Both("没有看到新的画面", "nothing new has come on screen")  # the last n actions …
    wrap_up = 12  # actions the player gets at the end of a run to leave the game in a safe state; 0 if finish() does that
    sections: dict[str, str] | None = None  # of the journal, if not the usual ones

    def __init__(self, win, info=None, state_dir: Path | None = None):
        self.win, self.info, self.state_dir = win, info, state_dir  # state_dir: for what is to be remembered from run to run
        self.journal = None  # the player's notes, set by the toolbox
        self._seen: list[np.ndarray] = []

    # --- seeing ----------------------------------------------------------------
    @classmethod
    def native(cls, img: Image.Image) -> np.ndarray:
        """The window's picture as a frame."""
        return np.asarray(fit(img.convert("RGB"), cls.size))

    @classmethod
    def see(cls, frame: np.ndarray) -> dict:
        """The answers to `facts` for this picture: True/False, a short text or a number, None where there is no telling."""
        return {}

    def picture(self) -> Image.Image:
        """The screen as the player gets to see it."""
        return rulers(Image.fromarray(self.win.capture()))

    def sheet(self, pages: list[np.ndarray]) -> Image.Image:
        """The pages of a report on one picture."""
        return strips(pages)

    def describe(self) -> str:
        """Added to every result."""
        words = {True: say("是", "yes"), False: say("否", "no"), None: say("看不出", "cannot tell")}
        return say("，", ", ").join(f"{k}{say('：', ': ')}{words.get(v, v)}" for k, v in self.see(self.win.capture()).items())

    def opening(self) -> str:
        """For the first message of a conversation: where are we, which saved games are there?"""
        return self.describe()

    def fresh(self) -> bool:
        """Nothing of this game has been played yet, as far as the program can tell."""
        return True

    def calm(self) -> bool:
        """A good moment to end a conversation?"""
        return True

    def news(self, report: Report) -> bool:
        """Has this action brought anything new? If not for a long time, the player is asked to stop and think."""
        small = np.asarray(Image.fromarray(self.win.capture()).resize((96, 54), Image.Resampling.BOX).convert("L"), np.int16)
        if any((np.abs(small - s) > 12).mean() < 0.04 for s in reversed(self._seen)):
            return False
        self._seen = [*self._seen[-3000:], small]
        return True

    def question(self) -> str:
        """Something to think over before the next action, such as why a fight was lost. "" if there is nothing."""
        return ""

    def situation(self) -> str:
        """One word for what is on screen, one of `states`."""
        return ""

    # --- shortcuts ---------------------------------------------------------------
    def mark(self):
        """Something to compare: has a step of a shortcut changed anything?"""
        return self.win.capture()

    def notice(self, a, b) -> bool:
        """Has a notice come up from mark a to mark b? It is small and may go by itself, so `same` would take it for something
        that moves by itself. Only the kit of a game can know what its notices look like."""
        return False

    def same(self, a, b) -> bool:
        """Has nothing changed from mark a to mark b, which is the screen as it is now, but what moves by itself? Where little has
        changed, this watches the game a moment longer to find out."""
        if self.notice(a, b):
            return False
        change = differing(a, b)
        share = change.mean()
        if share < SAME or share >= ALIVE:
            return bool(share < SAME)
        alive, end = np.zeros_like(change), self.win.now() + WATCH
        while self.win.now() < end:
            self.win.sleep(0.1)
            alive |= differing(b, self.win.capture())
            if alive.mean() > LIVELIER * share:
                return False
        return bool((change & ~widened(alive, BESIDE)).mean() < ELSEWHERE * share)

    def halt(self, start: str, now: str, step: dict, same: bool, ok: bool) -> str:
        """Why a shortcut may not go on after this step, "" if it may. `start`: the situation when it began."""
        if not ok:
            return say("这一步没做成", "this step was not done")
        if start != now and not step.get("then"):
            was, is_ = self.states.get(start, start), self.states.get(now, now)
            return say(f"情况变了：原来是“{was}”，现在是“{is_}”", f'the situation has changed: it was "{was}", now it is "{is_}"')
        nothing = say("画面没有变化，或者只有自己在动的地方变了，这一步看来没起作用", "nothing has changed on screen except what moves by itself, so this step seems to have had no effect")
        return nothing if same and step["tool"] not in self.waits else ""

    def since(self, start: str, now: str, step: dict) -> str:
        """The shortcut goes on after this step: which situation do halt and over get as `start` from here on?"""
        return start

    def over(self, start: str, now: str, step: dict, left: list[dict]) -> str:
        """Has what the shortcut was used for come to its end with this step, such as a fight that is won? Then it stops as it
        should: that is no failure. In what words? "" if not. `left`: the steps after this one."""
        return ""

    # --- the game goes on and is held still -------------------------------------------
    def pause(self) -> None:
        """Nothing moves while the model thinks."""
        self.win.hold()

    def resume(self, tool: str = "") -> None:
        """Let the game go on before this tool acts."""
        self.win.release()

    def idle(self) -> None:
        """Work that can be done while the model thinks. The game is held meanwhile."""

    def remember(self) -> None:
        """Write to state_dir what is not there yet."""

    def finish(self) -> None:
        """The run is over: save, and leave the game so that nothing happens to the hero. See wrap_up."""
        self.remember()

    def settle(self, timeout: float = 1.2, still: float = 0.25) -> np.ndarray:
        """Wait until the picture stops changing. Many screens never do, hence the timeout."""
        f, since, end = self.win.capture(), self.win.now(), self.win.now() + timeout
        while self.win.now() < end and self.win.now() - since < still:
            self.win.sleep(0.05)
            g = self.win.capture()
            if changed(f, g) > 0.01:
                since = self.win.now()
            f = g
        return f

    # --- for the recording -------------------------------------------------------------
    def here(self) -> tuple[int | str, tuple] | None:
        """(area, position) of the hero, if known."""
        return None

    def chart(self) -> tuple[Hashable, Callable[[], tuple[np.ndarray, dict]]] | None:
        """(key, draw): the map around the hero for the recording, drawn again when the key has changed. `draw` returns the
        picture and more about it, at least {"label": name of the place}."""
        return None

    @classmethod
    def check(cls, shots: list[np.ndarray], size: tuple[int, int]) -> list[tuple[bool, str]]:
        """Is the picture fit for this game? (well, what about it) for each thing looked at, see check.py. `size` of the window."""
        h, w = shots[0].shape[:2]
        dark = max(float(f.mean()) for f in shots) < 3
        return [(not dark, "截到的画面全黑：这个游戏可能要用无边框窗口，或者正在黑屏，换个画面再查。" if dark else f"能截到画面：窗口 {size[0]}x{size[1]}，给模型看的是 {w}x{h}")]

    # --- tools -------------------------------------------------------------------------
    def tools(self) -> list[Tool]:
        key = {**STR, "description": say("键名，同时按几个用 + 连起来，例如 shift+w。可用的键：", "Name of the key; join several pressed together with +, such as shift+w. Keys there are: ") + " ".join(KEYS)}
        button = {**STR, "enum": list(BUTTONS), "description": say("不填就是左键", "The left one if you leave this out")}
        spot = {"x": NUM, "y": NUM}
        return [
            Tool("press_keys", say("按键", "Press"), say("依次按几个键，每个按一下就松开。each_picture 为 true 时，每按一下都留一张画面，拼在一起给你看，翻对话、翻页时用。会报告画面变了多少；途中变过、最后又和按键前一样，也会说明。",
                 "Tap one or more keys, one after the other. With each_picture true a picture is kept after every tap and you get them all on one sheet, for paging through dialogue or lists. Reports how much of the picture changed, and also if it changed on the way but ended up as it was before."),
                 {"keys": {"type": "array", "items": key}, "each_picture": {"type": "boolean"}}, lambda a: self.press(a["keys"], a.get("each_picture", False)), ["keys"], move=True),
            Tool("hold_keys", say("按住", "Hold"), say(f"同时按住一个或几个键若干秒再松开（最多 {MAX_HOLD:g} 秒），比如走路。pictures 是途中留几张画面给你看。",
                 f"Hold down one or more keys together for some seconds, then let go (at most {MAX_HOLD:g} seconds), for walking for instance. pictures: how many pictures from on the way you want to see."),
                 {"keys": {"type": "array", "items": key}, "seconds": NUM, "pictures": INT}, lambda a: self.hold(a["keys"], a["seconds"], a.get("pictures", 0)), ["keys", "seconds"], move=True),
            Tool("click", say("点击", "Click"), say(f"在画面的 (x, y) 处点一下鼠标。要按住一会儿才算数的地方，用 seconds 说明按多久（最多 {MAX_PRESS:g} 秒），一般不填。",
                 f"Click the mouse at (x, y) in the picture. Where a click only counts if it is held for a moment, give the time in seconds (at most {MAX_PRESS:g}); usually leave it out."),
                 {**spot, "button": button, "double": {"type": "boolean", "description": say("连点两下。会报告两次按下隔了多久；seconds 是每一下按多久，填得长，隔得也长", "Click twice. Reports how long after the first press the second one came; seconds is for each of the two, and a longer one sets them farther apart")}, "seconds": NUM},
                 lambda a: self.click(a["x"], a["y"], a.get("button", "left"), a.get("double", False), a.get("seconds", 0)), ["x", "y"], move=True),
            Tool("point", say("指向", "Point"), say("把鼠标移到 (x, y) 停一会儿，不点，看看有没有说明出来。", "Rest the mouse at (x, y) for a moment without clicking, to see whether a tooltip comes up."), spot, lambda a: self.point(a["x"], a["y"]), move=True),
            Tool("drag", say("拖动", "Drag"), say("在 (x, y) 按住鼠标，拖到 (to_x, to_y) 再松开。", "Press the mouse button at (x, y), drag to (to_x, to_y) and let go."), {**spot, "to_x": NUM, "to_y": NUM, "button": button},
                 lambda a: self.drag((a["x"], a["y"]), (a["to_x"], a["to_y"]), a.get("button", "left")), ["x", "y", "to_x", "to_y"], move=True),
            Tool("scroll", say("滚轮", "Scroll"), say(f"在 (x, y) 处滚动滚轮，notches 是格数，正数向上，负数向下，一次最多 {MAX_SCROLL} 格。会报告实际滚了几格；要的更多就只滚这么多，算没做成。",
                 f"Turn the mouse wheel at (x, y). notches: positive is up, negative is down, at most {MAX_SCROLL} at a time. Reports how many were turned; if you ask for more it stops at the limit and counts as not done."), {**spot, "notches": INT}, lambda a: self.scroll(a["x"], a["y"], a["notches"]), move=True),
            Tool("type_text", say("打字", "Type"), say("在已经选中的输入框里打字，比如起名字。", "Type into the text field that is already selected, for a name for instance."), {"text": STR}, lambda a: self.type(a["text"]), move=True),
            Tool("wait", say("等待", "Wait"), say(f"让游戏自己走一会儿（最多 {MAX_WAIT:g} 秒）：等动画、过场，或等人走开。pictures 是途中留几张画面给你看。",
                 f"Let the game run by itself for a while (at most {MAX_WAIT:g} seconds): for an animation, a cutscene, or somebody to move away. pictures: how many pictures from on the way you want to see."),
                 {"seconds": NUM, "pictures": INT}, lambda a: self.wait(a["seconds"], a.get("pictures", 0)), ["seconds"], move=True),
            Tool("zoom", say("放大看", "Zoom"), say("把当前画面里 (x, y) 到 (to_x, to_y) 的一块放大，看清小字和小图标。游戏不会动。", "Enlarge the part of the current picture from (x, y) to (to_x, to_y), to read small text and icons. The game stays paused."), {**spot, "to_x": NUM, "to_y": NUM},
                 self._zoom, picture=lambda: self._zoomed),
        ]  # fmt: skip

    # --- what the tools do, for tools of a game to build on -------------------------------
    def press(self, keys: list[str], each: bool = False) -> Report:
        """Tap one after the other. A key like "shift+w": all of them together."""
        if bad := self._unknown(keys):
            return Report(say(f"没有按：没有叫 {bad} 的键。", f"Not pressed: there is no key called {bad}."), ok=False)
        before, pages, most, acted = self.win.capture(), [], 0.0, False
        for k in keys:
            self.win.tap(k)
            if each:
                pages.append(f := self.settle())
            else:
                self.win.sleep(0.15)
                f = self.win.capture()
            most = max(most, changed(before, f))
            acted = acted or most >= ALIVE or self.notice(before, f)
        return Report(say(f"按了 {' '.join(keys)}。", f"Pressed {' '.join(keys)}. ") + self._difference(before, most), pages, acted=acted)

    def hold(self, keys: list[str], seconds: float, pictures: int = 0) -> Report:
        if bad := self._unknown(keys):
            return Report(say(f"没有按：没有叫 {bad} 的键。", f"Not pressed: there is no key called {bad}."), ok=False)
        seconds = max(0.05, min(MAX_HOLD, seconds))
        before, single = self.win.capture(), [k for combination in keys for k in combination.split("+")]
        try:
            for k in single:
                self.win.key_down(k)
            pages = self._pass(seconds, pictures)
        finally:
            for k in single:
                self.win.key_up(k)
        return Report(say(f"按住 {'+'.join(single)} {seconds:g} 秒。", f"Held {'+'.join(single)} for {seconds:g} s. ") + self._difference(before), pages)

    def click(self, x: float, y: float, button: str = "left", double: bool = False, seconds: float = 0) -> Report:
        before = self.win.capture()
        if not self._inside(before, x, y):
            return Report(say(f"没有点：({x:g}, {y:g}) 在画面外。", f"Not clicked: ({x:g}, {y:g}) is outside the picture."), ok=False)
        began = []
        for _ in range(1 + double):
            began.append(self.win.now())
            self.win.click(x, y, button, max(0.0, min(MAX_PRESS, seconds)))
        # Where a double click did nothing, a player could not tell whether the game had got both, and tried it in ever more ways
        twice = say(f"连点了两下，两次按下隔了 {began[-1] - began[0]:.2f} 秒。", f"Clicked twice, the second press {began[-1] - began[0]:.2f} s after the first. ") if double else ""
        return Report(say(f"点了 ({x:g}, {y:g})。", f"Clicked ({x:g}, {y:g}). ") + twice + self._difference(before))

    def point(self, x: float, y: float) -> Report:
        before = self.win.capture()
        if not self._inside(before, x, y):
            return Report(say(f"没有移动鼠标：({x:g}, {y:g}) 在画面外。", f"Mouse not moved: ({x:g}, {y:g}) is outside the picture."), ok=False)
        seen = self._rest_on(x, y, before)
        return Report(say(f"鼠标在 ({x:g}, {y:g}) 停了一会儿，那时的画面留了一张。", f"The mouse rested at ({x:g}, {y:g}) for a moment; a picture from then is kept. ") + self._told(before, seen), [seen])

    def _rest_on(self, x: float, y: float, before: np.ndarray) -> np.ndarray:
        """The picture while the cursor rests there. A game may need another way to get there; `before` shows where it is needed."""
        return self.win.point(x, y)

    def drag(self, a: tuple[float, float], b: tuple[float, float], button: str = "left") -> Report:
        before = self.win.capture()
        if not (self._inside(before, *a) and self._inside(before, *b)):
            return Report(say("没有拖动：起点或终点在画面外。", "Not dragged: the start or the end is outside the picture."), ok=False)
        self.win.drag(a, b, button)
        return Report(say(f"从 ({a[0]:g}, {a[1]:g}) 拖到 ({b[0]:g}, {b[1]:g})。", f"Dragged from ({a[0]:g}, {a[1]:g}) to ({b[0]:g}, {b[1]:g}). ") + self._difference(before))

    def scroll(self, x: float, y: float, notches: int) -> Report:
        before = self.win.capture()
        if not self._inside(before, x, y):
            return Report(say(f"没有滚动：({x:g}, {y:g}) 在画面外。", f"Not scrolled: ({x:g}, {y:g}) is outside the picture."), ok=False)
        n = max(-MAX_SCROLL, min(MAX_SCROLL, notches))
        self.win.scroll(x, y, n)
        short = "" if n == notches else say(f"要的是 {notches} 格，一次最多 {MAX_SCROLL} 格，没有滚完。", f"You asked for {notches}, but {MAX_SCROLL} is the most at a time, so it is not finished. ")
        return Report(say(f"滚了 {n} 格。", f"Scrolled {n} notches. ") + short + self._difference(before), ok=not short)  # a shortcut would click on the wrong row

    def type(self, text: str) -> Report:
        before = self.win.capture()
        self.win.type(text[:200])
        return Report(say(f"打了“{text[:200]}”。", f'Typed "{text[:200]}". ') + self._difference(before))

    def wait(self, seconds: float, pictures: int = 0) -> Report:
        before, seconds = self.win.capture(), max(0.1, min(MAX_WAIT, seconds))
        pages = self._pass(seconds, pictures)
        share = changed(before, self.win.capture())
        return Report(say(f"等了 {seconds:g} 秒。画面变了 {share:.0%}。", f"Waited {seconds:g} s. {share:.0%} of the picture changed."), pages)

    def _pass(self, seconds: float, pictures: int) -> list[np.ndarray]:
        """Let this much time go by; pictures from evenly spread moments."""
        n, pages, end = max(0, min(12, pictures)), [], self.win.now() + seconds
        for i in range(n):
            self.win.sleep(max(0, end - seconds + (i + 1) * seconds / (n + 1) - self.win.now()))
            pages.append(self.win.capture())
        while (left := end - self.win.now()) > 0:
            self.win.sleep(min(0.1, left))
        return pages

    def _zoom(self, a: dict) -> Report:
        full, f = self.win.capture_full(), self.win.capture()
        k = full.width / f.shape[1], full.height / f.shape[0]
        x, y, x2, y2 = min(a["x"], a["to_x"]), min(a["y"], a["to_y"]), max(a["x"], a["to_x"]), max(a["y"], a["to_y"])
        x, y, x2, y2 = max(0, x), max(0, y), min(f.shape[1], x2), min(f.shape[0], y2)
        if x2 - x < 4 or y2 - y < 4:
            self._zoomed = None
            return Report(say("没有放大：这一块太小，或者在画面外。", "Not enlarged: this part is too small, or outside the picture."), ok=False)
        im = full.crop((round(x * k[0]), round(y * k[1]), round(x2 * k[0]), round(y2 * k[1])))
        by = min(self.size[0] / im.width, self.size[1] / im.height, 6)
        self._zoomed = im.resize((max(1, round(im.width * by)), max(1, round(im.height * by))), Image.Resampling.LANCZOS)
        by = self._zoomed.width / (x2 - x)
        return Report(say(f"({x:g}, {y:g}) 到 ({x2:g}, {y2:g}) 放大了 {by:.1f} 倍。", f"({x:g}, {y:g}) to ({x2:g}, {y2:g}), enlarged {by:.1f} times."))

    _zoomed: Image.Image | None = None

    def _difference(self, before: np.ndarray, most: float = 0.0) -> str:
        """`most`: how much had changed on the way. Menus that open and close again leave the screen as it was."""
        after = self.settle()
        if most >= 0.01 and changed(before, after) < SAME:
            return say(f"画面途中变过（最多 {most:.0%}），现在又和按键前一样。", f"The picture changed on the way (by up to {most:.0%}) and is now as it was before.")
        return self._told(before, after)

    @staticmethod
    def _told(before: np.ndarray, after: np.ndarray) -> str:
        """How much has changed, in words. Of very little it says where: it may be what was clicked, or something that moves by itself."""
        change = differing(before, after)
        share = change.mean()
        if share < NOTHING:
            return say("画面没有变化。", "The picture has not changed.")
        if share < SAME:
            ys, xs = np.nonzero(change)
            a, b = f"({xs.min()}, {ys.min()})", f"({xs.max()}, {ys.max()})"
            return say(f"画面只变了很小一点，都在 {a} 到 {b} 之间。", f"Only a tiny part of the picture changed, all of it between {a} and {b}.")
        if share >= 0.01:
            return say(f"画面变了 {share:.0%}。", f"{share:.0%} of the picture changed.")
        return say("画面只变了一点点。", "The picture changed only slightly.")

    @staticmethod
    def _unknown(keys: list[str]) -> str:
        return next((k for k in keys for part in k.split("+") if part not in KEYS), "")

    @staticmethod
    def _inside(frame: np.ndarray, x: float, y: float) -> bool:
        return 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]


