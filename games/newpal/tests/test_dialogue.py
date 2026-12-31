"""Reading a talk to its end, sentence by sentence."""

from __future__ import annotations

import numpy as np
import pytest
from fake_newpal import H, Painted, W

from games.newpal import talk
from games.newpal.kit import Kit
from pal_llm.shortcuts import Shortcuts

ORANGE, WHITE, YELLOW = (255, 130, 0), (255, 255, 255), (255, 226, 139)


def said(ground: np.ndarray, words: int, flower: int | None = None) -> np.ndarray:
    """The box over this picture, with so many words in it; `flower`: how many points it has bobbed down."""
    f = ground.copy()
    f[talk.BOX] = (f[talk.BOX] * talk.HALF + talk.BLUE + 0.5).astype(np.uint8)
    f[331:463, :, 2] = np.minimum(255, f[331:463, :, 2].astype(int) + 24)
    f[348:362, 210:260:3] = ORANGE
    for i in range(words):
        f[372 + 22 * (i // 10) : 386 + 22 * (i // 10), 212 + 20 * (i % 10) : 224 + 20 * (i % 10) : 3] = WHITE
    if flower is not None:
        f[441 + flower : 455 + flower, 560:581][talk.FLOWER] = YELLOW
    return f


def got(ground: np.ndarray) -> np.ndarray:
    f = ground.copy()
    f[200:214, 250:350:3] = ORANGE
    return f


class Window:
    """Plays a list of: a number of words, said one by one until a key is pressed; ("gap", s); ("got", s); ("stuck", words), which
    never gets its flower; ("deaf", words, n), which takes no notice of the first n keys. Time goes by only when somebody waits."""

    def __init__(self, story: list, ground: np.ndarray):
        self.story, self.ground, self.t, self.since, self.keys, self.useless = list(story), ground, 0.0, 0.0, 0, 0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds

    def _next(self) -> None:
        self.story.pop(0)
        self.since = self.t

    @property
    def _done(self) -> bool:
        one = self.story[0] if self.story else None
        words = one if isinstance(one, int) else one[1] if one and one[0] == "deaf" else None
        return words is not None and self.t - self.since > words * 0.05 + 0.1

    def tap(self, k: str, ms: int = 60) -> None:
        self.keys += 1
        if not self._done:
            self.useless += 1
        elif not isinstance(self.story[0], int) and self.story[0][2] > 0:
            self.story[0] = (*self.story[0][:2], self.story[0][2] - 1)
        else:
            self._next()
        self.sleep(ms / 1000)

    def capture(self) -> np.ndarray:
        self.t += 0.01
        while self.story and not isinstance(self.story[0], int) and self.story[0][0] in ("gap", "got") and self.t - self.since > self.story[0][1]:
            self._next()
        if not self.story or not isinstance(self.story[0], int) and self.story[0][0] == "gap":
            return self.ground
        one = self.story[0]
        if not isinstance(one, int) and one[0] == "got":
            return got(self.ground)
        words = one if isinstance(one, int) else one[1]
        return said(self.ground, min(words, int((self.t - self.since) / 0.05)), int(self.t * 20) % 5 if self._done else None)


def read(story: list, **more):
    win = Window(story, Painted().picture())
    kit = Kit(win)
    return win, kit, next(t for t in kit.tools() if t.name == "read_dialogue").do(more)


def written(page: np.ndarray, black=0) -> int:
    """How many words are on it? `black`: how that looks at the time."""
    whole = np.full((H, W, 3), black, np.uint8)
    whole[talk.BOX] = page
    return round(talk.words(whole).sum() / (14 * 4))


def test_every_sentence_is_read_in_full_and_no_key_is_wasted():
    win, kit, rep = read([12, 30, 5])
    assert rep.ok and rep.acted and win.keys == 3 and not win.useless and "翻了 3 句" in rep.text, rep.text
    assert [written(p) for p in rep.pages] == [12, 30, 5]
    assert kit.sheet(rep.pages).height >= 3 * 141 and "没有看到对话框" in rep.text


def at_night(f: np.ndarray) -> np.ndarray:
    v = f >> 3
    return np.minimum((v // 2 + v // 8 + (2, 2, 3)) * 255 // 31, talk.BRIGHTEST).astype(np.uint8)


def test_indoors_at_night_it_is_read_like_by_day(monkeypatch):
    """Real: "no box to be seen" was all it said, while the box was open and dimmed like everything else."""
    capture = Window.capture
    monkeypatch.setattr(Window, "capture", lambda self: at_night(capture(self)))
    monkeypatch.setattr("games.newpal.kit.TYPED", 1.0)  # the words are seen to come one by one, too
    win, _, rep = read([12, 30, ("gap", 0.3), ("got", 0.8), 5])
    assert rep.ok and win.keys == 3 and not win.useless and "翻了 3 句" in rep.text, rep.text
    assert [written(p, talk.DARKEST) for p in rep.pages if len(p) < H] == [12, 30, 5] and len(rep.pages) == 4


def test_the_box_may_be_gone_for_a_while_and_notices_are_kept():
    win, _, rep = read([8, ("gap", 2.8), 9, ("gap", 0.3), ("got", 1.1), ("gap", 0.3), 7])
    assert rep.ok and win.keys == 3 and not win.useless
    assert [p.shape[0] == H for p in rep.pages] == [False, False, True, False] and talk.noticed(rep.pages[2])


def test_a_notice_at_the_end():
    _, _, rep = read([8, ("got", 1.0)])
    assert rep.ok and len(rep.pages) == 2 and talk.noticed(rep.pages[1])


def test_a_notice_that_stays_is_told():
    win, _, rep = read([8, ("got", 60)])
    assert win.keys == 1 and "提示停在画面上" in rep.text and win.t < 8 and len(rep.pages) == 2


def test_without_the_flower_no_key_is_pressed():
    win, _, rep = read([8, ("stuck", 6)])
    assert win.keys == 1 and "没有出现黄色小花" in rep.text and win.t < 8, rep.text
    assert [written(p) for p in rep.pages] == [8, 6], "what the box says then is shown too"
    assert rep.stop and not read([8])[2].stop, "a shortcut does not go on over an open box"


def test_a_long_sentence_may_take_its_time(monkeypatch):
    monkeypatch.setattr("games.newpal.kit.TYPED", 0.5)
    win, _, rep = read([30, 3])
    assert rep.ok and win.keys == 2 and [written(p) for p in rep.pages] == [30, 3], rep.text


def test_without_a_box_no_key_is_pressed():
    win, _, rep = read([], wait=1)
    assert not rep.ok and not win.keys and "没有按键" in rep.text and win.t < 1.5


def test_a_key_that_got_lost_is_pressed_again_once():
    win, _, rep = read([("deaf", 6, 1), 4])
    assert rep.ok and win.keys == 3
    win, _, rep = read([("deaf", 6, 9)])
    assert not rep.ok and win.keys == 2 and "没有翻过去" in rep.text


def test_only_so_many():
    win, _, rep = read([5, 6, 7, 8], most=2)
    assert rep.ok and win.keys == 2 and len(rep.pages) == 3 and "没有翻" in rep.text and len(win.story) == 2


@pytest.mark.parametrize(
    ("name", "box", "flower", "notice"),
    [
        ("talk_waits", True, True, None),
        ("talk_by_day", True, True, None),
        ("talk_black", True, True, None),
        ("talk_typing", True, False, None),
        ("talk_day_typing", True, False, None),
        ("talk_none_blue", False, False, False),  # blue mist
        ("talk_none_day", False, False, False),
        ("talk_none_room", False, False, False),
        ("talk_none_fight", False, False, False),
        ("talk_got", False, False, True),
        ("talk_got_day", False, False, True),
        ("talk_got_plain", False, False, True),
        ("talk_night_waits", True, True, None),  # indoors at night all of the picture is dimmed, the box too
        ("talk_night_hall", True, True, None),
        ("talk_night_typing", True, False, None),
        ("talk_got_night", False, False, True),
        ("talk_none_night", False, False, False),
        ("talk_none_night_wood", False, False, False),
        ("talk_fight_waits", True, True, None),  # in a fight the box is a little smaller
        ("talk_fight_inn", True, True, None),
        ("talk_fight_typing", True, False, None),
        ("talk_yellow_waits", True, True, None),  # most of the words in pale yellow
        ("talk_yellow_typing", True, False, None),
        ("talk_none_scrolls", False, False, None),  # the scrolls after a fight end where the box of a fight begins
        ("talk_none_scrolls_inn", False, False, None),
    ],
)
def test_recorded_pictures(sample, name, box, flower, notice):
    f = sample(name)
    assert talk.boxed(f) == box and talk.complete(f) == flower and (notice is None or talk.noticed(f) == notice)


def test_what_is_said_in_a_fight_is_read_too(sample):
    """Real: "no box to be seen" for 4 s, with a sentence of 赵灵儿 complete on the screen."""
    box, ground = sample("talk_fight_waits"), sample("talk_none_fight")
    win = Window([], ground)
    win.capture = lambda: box if not win.keys else ground
    win.tap = lambda k, ms=60: setattr(win, "keys", win.keys + 1)
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert rep.ok and win.keys == 1 and "翻了 1 句" in rep.text and len(rep.pages) == 1, rep.text


def test_words_in_yellow_are_read_too(sample):
    """Real: "no box to be seen" for 4 s, with what was in the bundle complete on the screen, most of it in pale yellow."""
    box, typing = sample("talk_yellow_waits"), sample("talk_yellow_typing")
    ground = Painted().picture()
    win = Window([], ground)
    win.capture = lambda: ground if win.keys else typing if win.t < 0.5 else box
    win.tap = lambda k, ms=60: setattr(win, "keys", win.keys + 1)
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert rep.ok and win.keys == 1 and "翻了 1 句" in rep.text and len(rep.pages) == 1, rep.text
    assert talk.boxed(at_night(box)) and talk.complete(at_night(box))


def test_yellow_words_are_seen_to_come(sample):
    for light in (lambda f: f, at_night):
        early, late = (talk.words(light(sample(name))) for name in ("talk_yellow_typing", "talk_yellow_waits"))
        assert late.sum() > early.sum() + 100 and not (early & ~late).any(), "else a long sentence is given up while it is said"


def shortcut(story: list, *keys: str) -> tuple[str, Window]:
    """What a shortcut that presses these keys, one in each step, reports while this is said."""
    win, short = Window(story, Painted().picture()), Shortcuts()
    kit, win.t = Kit(win), 1.0
    moves = {t.name: t.do for t in kit.tools() if t.move}
    short.make("s", "", [{"tool": "press_keys", "args": {"keys": [k]}} for k in keys], moves, kit.states)
    return short.run("s", {}, 1, moves, kit)[0], win


def test_a_shortcut_does_not_take_what_is_said_for_its_own_doing():
    """Real: a story had begun, esc opened no menu, and "save the game" went on over the talk to its end and said it was done."""
    told, win = shortcut([80], "esc", "esc", "esc")
    assert "停在第 1 步" in told and "对话框开着" in told and win.keys == 1, told
    told, win = shortcut([9, 2], "space", "space")  # but to turn the page is to do something
    assert win.keys == 2 and "做完了" in told, told


def test_same_words_and_more_are_no_change(sample):
    typing, waits, night = sample("talk_yellow_typing"), sample("talk_yellow_waits"), sample("talk_none_day")
    assert Kit(Window([], waits)).same(typing, waits)
    assert not Kit(Window([], waits)).same(night, waits), "a box that opens"
    assert not Kit(Window([], typing)).same(waits, typing), "another sentence"


def test_box_and_portraits_do_not_get_onto_the_map(tmp_path):
    game = Painted()
    win = Window([], game.picture())
    kit = Kit(win, None, tmp_path)
    for way in ["right"] * 12:
        game.walk(way)
        win.ground = game.picture()
        kit.win.capture()
    area = kit.atlas.area
    before = area.canvas.copy()
    for i in range(12):
        f = said(win.ground, 9, i % 5)
        f[240:470, 440:620] = (200, 180, 140)
        kit._look(f)
    assert kit.atlas.area is area and (area.canvas[before > 0] == before[before > 0]).mean() > 0.999
