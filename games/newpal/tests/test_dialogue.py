"""Reading a talk to its end, sentence by sentence."""

from __future__ import annotations

import numpy as np
import pytest
from fake_newpal import H, Painted, W

from games.newpal import talk
from games.newpal.kit import MOST, Kit
from pal_llm.kit import Report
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


def test_orange_tiles_are_no_notice(sample):
    """Real: "a notice stays on the screen" 14 times in one run, with nothing there but a tiled roof, flowers or a carpet."""
    win = Window([8], sample("talk_none_tiles"))
    rep = Kit(win)._read_dialogue({})
    assert rep.ok and "没有看到对话框" in rep.text and not rep.stop and len(rep.pages) == 1, rep.text
    rep = Kit(Window([], sample("talk_none_carpet")))._read_dialogue({})
    assert not rep.ok and "没有看到对话框" in rep.text and not rep.pages, rep.text


def test_without_the_flower_no_key_is_pressed():
    win, _, rep = read([8, ("stuck", 6)])
    assert win.keys == 1 and "没有出现黄色小花" in rep.text and win.t < 8, rep.text
    assert [written(p) for p in rep.pages] == [8, 6], "what the box says then is shown too"
    assert rep.stop and not read([8])[2].stop, "a shortcut does not go on over an open box"


def test_the_flower_may_stand_beside_the_last_line(sample):
    """Real: 44 px higher than ever before. It was not seen, but its bobbing taken for more words, and he stood there for 28 minutes."""
    high, low = sample("talk_beside_waits"), sample("talk_beside_lower")
    assert talk.complete(high) and talk.complete(low)
    assert np.array_equal(talk.words(high), talk.words(low)) and talk.words(high).sum() > 100


def test_a_box_that_never_comes_to_rest_is_not_waited_for_without_end(monkeypatch):
    capture = Window.capture

    def flickers(self) -> np.ndarray:
        f = capture(self)
        if self.keys:
            f[400 + int(self.t) % 5, 300:310] = WHITE  # longer than a streak of rain
        return f

    monkeypatch.setattr(Window, "capture", flickers)
    win, _, rep = read([8, ("stuck", 6)])
    assert win.keys == 1 and "没有等到一句完整的话" in rep.text and 60 < win.t < 65, rep.text
    assert rep.stop and len(rep.pages) == 2, "what is there then is shown, and a shortcut does not go on"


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


@pytest.mark.parametrize(
    ("name", "chosen"),
    [
        ("talk_asks", "是"),  # on the third line
        ("talk_asks_no", "否"),  # on the second
        ("talk_asks_portrait", "是"),  # further to the left
        ("talk_asks_tiles", "是"),  # of all of them the least like the others
        ("talk_asks_fourth", "是"),  # below three lines
        ("talk_asks_hall", "是"),
        ("talk_whether", None),  # "是否" in the sentence
        ("talk_waits", None),
        ("talk_by_day", None),
        ("talk_yellow_waits", None),
        ("talk_steps_three", None),
        ("talk_none_day", None),
    ],
)
def test_a_question_is_known(sample, name, chosen):
    f = sample(name)
    assert talk.asks(f) == chosen and talk.asks(at_night(f)) == chosen


@pytest.mark.parametrize("most", [1, 24])
def test_a_question_is_left_to_the_player(sample, most):
    """Real: "公子，您要来壶神仙茶吗？" was answered with yes, for 5500, before the player had seen it."""
    first, question = sample("talk_by_day"), sample("talk_asks")
    win = played((0.5, sample("talk_day_typing")), (99, first), turned=question)
    rep = Kit(win)._read_dialogue({"most": most})
    assert rep.ok and win.keys == 1 and "翻了 1 句" in rep.text and "光标在“是”" in rep.text, rep.text
    assert (rep.pages[-1] == question[talk.BOX]).all() and rep.stop, "a shortcut must not go on and answer it"
    rep = Kit(win)._read_dialogue({"most": most})
    assert win.keys == 1 and "翻了 0 句" in rep.text and rep.stop and len(rep.pages) == 1, rep.text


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
        ("talk_red_waits", True, True, None),  # a fight on red ground, which leaves too little blue in the box
        ("talk_red_typing", True, False, None),
        ("talk_none_red", False, False, None),
        ("talk_steps_waits", True, True, None),  # a fight on blue ground, nearly black where the box ends
        ("talk_steps_typing", True, False, None),
        ("talk_steps_three", True, True, None),  # three lines of words
        ("talk_none_steps", False, False, None),
        ("talk_none_scrolls", False, False, None),  # the scrolls after a fight end where the box of a fight begins
        ("talk_none_scrolls_inn", False, False, None),
        ("talk_none_tiles", False, False, False),  # tiles and flowers in orange
        ("talk_none_carpet", False, False, False),
        ("talk_got_money", False, False, True),  # three words in orange
        ("talk_memory_typing", True, False, None),  # what 彩依 remembers, all in yellow and red
        ("talk_memory_wood", True, False, None),
        ("talk_memory_room", True, False, None),
        ("talk_none_memory", False, False, False),
        ("talk_none_memory_room", False, False, False),
        ("talk_none_memory_garden", False, False, False),
        ("talk_none_joint_above", False, False, False),  # tiles with a dark joint where one edge of the box would be
        ("talk_none_joint_below", False, False, False),
        ("talk_none_joint_faint", False, False, False),
        ("talk_none_rocks", False, False, False),  # rocks along a path, dark where both edges would be
        ("talk_weak", True, False, None),  # a real box on a dark lawn, whose edges show hardly more than those of the rocks
        ("talk_snow", True, False, None),  # real boxes, of which one edge hardly shows
        ("talk_pond", True, False, None),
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


def test_what_is_said_on_red_ground_is_read_too(sample):
    """Real: "no box to be seen" for 3 s, while the box was open, its flower too, in the fight with 赤鬼王."""
    box, typing, ground = sample("talk_red_waits"), sample("talk_red_typing"), sample("talk_none_red")
    win = Window([], ground)
    win.capture = lambda: ground if win.keys else typing if win.t < 0.5 else box
    win.tap = lambda k, ms=60: setattr(win, "keys", win.keys + 1)
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert rep.ok and win.keys == 1 and "翻了 1 句" in rep.text and len(rep.pages) == 1, rep.text


def test_what_is_said_as_a_fight_begins_is_read_too(sample):
    """Real: a sentence, 2.2 s, 1.5 s of black, and the next one faded in with the fight: "no box for 4 s" 0.1 s before it was there in
    full. Then "no box to be seen" while it was."""
    first, ground, fading, box, menu = (sample(n) for n in ("talk_waits", "talk_none_day", "talk_steps_fading", "talk_steps_waits", "talk_none_steps"))
    win, turned = Window([], ground), []

    def capture() -> np.ndarray:
        win.sleep(0.01)
        if len(turned) != 1:
            return menu if turned else first
        t = win.t - turned[0]
        return ground if t < 2.2 else np.zeros_like(ground) if t < 3.7 else fading if t < 4.2 else box

    win.capture, win.tap = capture, lambda k, ms=60: turned.append(win.t)
    rep = Kit(win)._read_dialogue({})
    assert rep.ok and len(turned) == 2 and "翻了 2 句" in rep.text and len(rep.pages) == 2, rep.text


def test_a_picture_that_stays_black_is_not_waited_for_without_end():
    win = Window([], np.zeros((H, W, 3), np.uint8))
    rep = Kit(win)._read_dialogue({"wait": 2})
    assert not rep.ok and not win.keys and 15 < win.t < 18, rep.text


def test_a_small_scroll_is_known_and_does_not_get_onto_the_map(sample, tmp_path):
    """Real: "箱中空无一物" lay over the rocks on the map of the lake of blood until he walked on."""
    f = sample("scroll_blood")
    rows, columns = talk.scroll(f)
    assert rows.start <= 124 and rows.stop >= 178 and columns.start <= 238 and columns.stop >= 420
    assert all(talk.scroll(sample(n)) is None for n in ("scroll_none_large", "talk_waits", "talk_none_day", "blood_flows", "town_three"))
    game = Painted()
    win = Window([], game.picture())
    kit = Kit(win, None, tmp_path)
    for _ in range(12):
        game.walk("right")
        win.ground = game.picture()
        kit.win.capture()
    area = kit.atlas.area
    before = area.canvas.copy()
    for i in range(8):  # something moves elsewhere, so that each picture is a new one
        g = win.ground.copy()
        g[rows, columns] = f[rows, columns]
        g[10:20, 10 * i : 10 * i + 10] = 90
        win.t += 0.05
        win.ground, old = g, win.ground
        kit.win.capture()
        win.ground = old
    part = area._part((kit.atlas.view[0] + columns.start, kit.atlas.view[1] + rows.start), columns.stop - columns.start, rows.stop - rows.start)
    assert (area.canvas[part] == before[part]).all()


def tool(kit: Kit, name: str):
    return next(t for t in kit.tools() if t.name == name).do


@pytest.mark.parametrize("name, args", [("press_keys", {"keys": ["space"]}), ("wait", {"seconds": 1.6}), ("hold_keys", {"keys": ["up"], "seconds": 1.6})])
def test_a_scroll_that_is_gone_before_the_end_is_shown(sample, name, args):
    """Real: "得到还神丹" stood for 1 s; the player was told "8% of the picture changed", and tried the chest again."""
    empty, full, after = sample("scroll_got_empty"), sample("scroll_got"), sample("scroll_got_after")
    win = Window([], after)
    win.key_down = win.key_up = lambda k: None
    win.capture = lambda: (win.sleep(0.02), after if not 0.2 < win.t < 1.1 else empty if win.t < 0.3 or win.t > 1.0 else full)[1]
    kit = Kit(win)
    rep = tool(kit, name)(args)
    if name == "press_keys" and win.t < 1.1:
        rep = Report(rep.text, [*rep.pages, *tool(kit, "wait")({"seconds": 1}).pages])  # told once, by this one or by the next
    assert len(rep.pages) == 1 and talk.noticed(rep.pages[0]) and "小提示框" in rep.text, rep.text
    rows, columns = talk.scroll(full)
    assert (rep.pages[0] == full[rows, columns]).all() and kit.sheet(rep.pages)
    assert not tool(kit, "wait")({"seconds": 1}).pages


def test_what_is_still_being_written_is_told_again_in_full(sample):
    typing, typed = sample("scroll_typing"), sample("scroll_typed")
    parts = [f[talk.scroll(f)] for f in (typing, typed)]
    assert 0 < talk.written(parts[0]) < talk.written(parts[1]) and not talk.written(sample("scroll_got_empty")[talk.scroll(sample("scroll_got_empty"))])
    win = Window([], typing)
    kit = Kit(win)
    wait = tool(kit, "wait")
    assert len(wait({"seconds": 0.5}).pages) == 1 and not wait({"seconds": 0.5}).pages
    win.ground = typed
    assert (wait({"seconds": 0.5}).pages[0] == parts[1]).all()


def test_a_scroll_in_a_talk_is_shown_once(sample):
    for name, pages in (("scroll_got", 1), ("scroll_blood", 1)):
        full, after = sample(name), sample("scroll_got_after")
        win = Window([], after)
        win.capture = lambda: (win.sleep(0.02), full if 0.2 < win.t < 1.2 else after)[1]  # noqa: B023
        assert len(tool(Kit(win), "read_dialogue")({"wait": 2}).pages) == pages, name


@pytest.mark.parametrize(
    ("name", "there", "flower"),
    [
        ("spoken_typing", True, False),  # 赵灵儿 recites a poem, in white
        ("spoken_waits", True, True),
        ("spoken_yellow_typing", True, False),
        ("spoken_yellow_waits", True, True),
        ("spoken_beside_waits", True, True),  # a single line, the flower beside it
        ("spoken_slow", True, False),  # 鬼将军, whose words go by themselves
        ("spoken_name", False, None),  # only his name so far
        ("spoken_none_scrolls", False, None),
        ("scroll_got", False, None),
        ("talk_got", False, None),
        ("talk_got_money", False, None),
        ("talk_none_tiles", False, None),
        ("talk_none_day", False, None),
    ],
)
def test_words_without_a_box_are_known(sample, name, there, flower):
    spoken = talk.spoken(sample(name))
    assert (spoken is not None) == there and (not there or spoken[1] == flower)
    if there and "waits" in name:
        assert talk.spoken(at_night(sample(name)))[1]


def played(*pictures: tuple[float, np.ndarray], turned: np.ndarray) -> Window:
    """These pictures, each until that second; `turned`: what is there once a key was pressed."""
    win = Window([], turned)
    win.capture = lambda: (win.sleep(0.02), turned if win.keys else next((f for end, f in pictures if win.t < end), turned))[1]
    win.tap = lambda k, ms=60: setattr(win, "keys", win.keys + 1)
    return win


@pytest.mark.parametrize("typing, waits", [("spoken_typing", "spoken_waits"), ("spoken_yellow_typing", "spoken_yellow_waits")])
def test_words_without_a_box_are_read_to_their_end(sample, typing, waits):
    """Real: "a notice stays on the screen" after 4 s, in the middle of a poem."""
    win = played((3.5, sample(typing)), (99, sample(waits)), turned=Painted().picture())
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert rep.ok and win.keys == 1 and "翻了 1 句" in rep.text and not rep.stop, rep.text
    rows = talk.spoken(sample(waits))[0]
    assert len(rep.pages) == 1 and (rep.pages[0] == sample(waits)[rows]).all()


def test_words_without_a_box_that_go_by_themselves_are_kept(sample):
    """Real: 鬼将军 speaks for 12 s, no flower comes, and the fight begins. A key would have chosen something in it."""
    win = played((3.2, sample("spoken_name")), (6, sample("spoken_slow")), turned=sample("talk_none_day"))
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert not win.keys and "自己消失" in rep.text and "提示停在画面上" not in rep.text, rep.text
    assert len(rep.pages) == 1 and len(rep.pages[0]) < H, "the name alone is no page of its own"


def test_the_flower_beside_a_single_line_without_a_box_is_seen(sample):
    """Real: it stood 44 px higher than before, and its bobbing was taken for more words: 60 s, and no key pressed."""
    waits = sample("spoken_beside_waits")
    win = played((99, waits), turned=sample("talk_none_day"))
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert rep.ok and win.keys == 1 and "翻了 1 句" in rep.text and len(rep.pages) == 1, rep.text


def test_what_somebody_remembers_is_kept_though_it_goes_by_itself(sample):
    """Real: "a notice stays on the screen" while the box was open; its pages turn without a key and without a flower."""
    typing, first, second, ground = (sample(n) for n in ("talk_memory_typing", "talk_memory_wood", "talk_memory_after", "talk_none_memory"))
    win = played((0.5, ground), (1, typing), (2.5, first), (4.5, second), turned=ground)
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert not win.keys and "有 2 句话" in rep.text and "没有看到对话框" in rep.text, rep.text
    assert len(rep.pages) == 2 and all((p == f[talk.BOX]).all() for p, f in zip(rep.pages, (first, second)))
    win = played((99, sample("talk_none_memory_room")), turned=ground)
    rep = Kit(win)._read_dialogue({"wait": 5})
    assert not win.keys and not rep.pages and "没有看到对话框" in rep.text, rep.text


def test_words_that_go_by_themselves_are_not_read_without_end(sample):
    first, second = sample("talk_memory_wood"), sample("talk_memory_room")
    win = Window([], first)
    win.capture = lambda: (win.sleep(0.02), first if int(win.t) % 2 else second)[1]
    rep = Kit(win)._read_dialogue({})
    assert not win.keys and len(rep.pages) == MOST and "自己过去了" in rep.text, rep.text


def in_the_rain(sample, *story: tuple[float, str], flower: bool = False) -> Window:
    """These pictures, each until that second, with the rain falling in them: one every 0.05 s, as in the recording."""
    win = Window([], sample("talk_rain_none"))
    rain = {name: [sample(f"talk_rain_{name}{i}").copy() for i in range(3)] for _, name in story}
    for f in rain.get("words", ()) if flower else ():
        f[441:455, 360:381][talk.FLOWER] = YELLOW

    def capture() -> np.ndarray:
        win.sleep(0.02)
        name = next((name for end, name in story if win.t < end), None)
        return rain[name][int(win.t * 20) % 3] if name else win.ground

    win.capture, win.tap = capture, lambda k, ms=60: setattr(win, "keys", win.keys + 1)
    return win


def test_rain_over_the_box_is_no_word(sample):
    """Real, 20270101-040342 t = 2448 to 2470: "24 sentences have gone by themselves", with four said. The box was open before the first word, and each streak of
    rain was taken for a sentence. That of 赵灵儿, two letters and some points beside her portrait, was not noticed at all."""
    win = in_the_rain(sample, (1, "empty"), (2.5, "words"), (2.8, "empty"), (4, "short"))
    rep = Kit(win)._read_dialogue({"wait": 1})
    assert not win.keys and "有 2 句话" in rep.text and "没有看到对话框" in rep.text, rep.text
    assert len(rep.pages) == 2 and all(any((p == sample(f"talk_rain_{n}{i}")[talk.BOX]).all() for i in range(3)) for p, n in zip(rep.pages, ("words", "short")))


def test_in_the_rain_it_is_seen_that_no_word_is_added_and_no_page_turned(sample):
    win = in_the_rain(sample, (99, "words"))
    rep = Kit(win)._read_dialogue({})
    assert not win.keys and win.t < 6 and "没有出现黄色小花" in rep.text and len(rep.pages) == 1, rep.text
    win = in_the_rain(sample, (99, "words"), flower=True)
    rep = Kit(win)._read_dialogue({})
    assert win.keys == 2 and "没有翻过去" in rep.text and len(rep.pages) == 1, rep.text
    a, b = sample("talk_rain_words0"), sample("talk_rain_words1")
    assert (talk.words(a) & ~talk.words(b)).any() and Kit(win).same(a, b) and not Kit(win).same(a, sample("talk_rain_empty0"))


def test_words_without_a_box_and_no_flower_are_not_waited_for_without_end(sample):
    win = played((99, sample("spoken_slow")), turned=sample("talk_none_day"))
    rep = Kit(win)._read_dialogue({})
    assert not rep.ok and not win.keys and win.t < 6 and "没有出现黄色小花" in rep.text and len(rep.pages) == 1, rep.text


def test_words_without_a_box_do_not_get_onto_the_map(sample, monkeypatch):
    kit, given = Kit(Window([], sample("spoken_waits"))), []
    monkeypatch.setattr(kit.atlas, "look", lambda f, clean, *more: given.append(clean))
    for name in ("spoken_waits", "talk_none_day"):
        kit._look(sample(name))
    assert not given[0][12:117].any() and given[0][200:].all() and given[1] is None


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
