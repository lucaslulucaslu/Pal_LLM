"""《重生2》: what is recognised, the guard that stops the game, and the film that is collected while it runs."""

import functools
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from games.rebirth2 import frog as catching
from games.rebirth2 import kit, signs, stage
from games.rebirth2.adapter import start
from pal_llm import games
from pal_llm import kit as general
from pal_llm.kit import Report
from pal_llm.pictures import font


def scene(words="", line=0, ground=40, options=()):
    """A picture of the game, 1920 x 1080."""
    noise = np.random.default_rng(1).integers(0, 12, (1080, 1920, 1), np.uint8)
    im = Image.fromarray(np.broadcast_to(noise + np.uint8(ground), (1080, 1920, 3)).copy())
    d = ImageDraw.Draw(im)
    for x, y, text in options:
        d.text((x, y), text, font=font(58), fill=(255, 255, 255), anchor="mm")
    if words:
        d.text((960, 967), words, font=font(48), fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0), anchor="mm")
    if line:
        d.rectangle((960 - line // 2, 1012, 960 + line // 2 - 1, 1014), fill=(255, 255, 255))
    return np.array(im)


def test_the_line_is_measured_and_nothing_else_taken_for_it():
    for px in (892, 500, 40):
        assert abs(signs.time_left(scene(line=px, words="你害怕新世界吗")) - px) <= 2
    assert signs.time_left(scene(words="你害怕新世界吗", options=[(300, 500, "向左")])) == 0
    assert signs.time_left(scene(ground=240)) == 0  # a white wall


def test_subtitles_are_found_and_told_apart():
    a, b = signs.subtitle(scene("要不要我带你去医院")), signs.subtitle(scene("让我自己休息一会就好了"))
    assert a is not None and b is not None
    assert not signs.same_words(a, b)
    assert signs.same_words(a, signs.subtitle(scene("要不要我带你去医院", ground=150)))  # the same words over another picture
    assert signs.subtitle(scene()) is None
    assert signs.subtitle(scene(ground=240)) is None


def test_subtitles_are_found_on_a_black_jacket_beside_a_bright_window():
    def window(f, *edges):  # white, with the black jacket beginning at slanting edges
        f = f.copy()
        for x in edges:
            for y in range(930, 1004):
                f[y, x + (y - 930) // 3 : x + 60 + (y - 930) // 4] = 250
        return f

    words, edges = "下个月薪资减一半", (330, 420, 520)
    seen = signs.subtitle(window(scene(words, ground=10), *edges))
    assert seen is not None and signs.same_words(seen, signs.subtitle(scene(words)))
    assert signs.subtitle(window(scene(ground=10), *edges)) is None  # nobody speaks


def test_the_guard_calls_once_for_each_choice_when_it_can_be_read():
    there = {"on": False}
    g = stage.Guard(lambda f: stage.Sign("倒计时") if there["on"] else None)
    g.on = True

    def film(a, b):  # the seconds at which it calls, at 50 pictures a second
        return [round(t, 2) for t in np.arange(a, b, 0.02) if g.sees(t, None)]

    assert film(0, 1) == []
    there["on"] = True
    assert film(1, 1.6) == [1.5]
    g.goes_on(1.6, 30.0)  # the player has thought it over: it is still the same choice
    assert film(30, 32) == []
    there["on"] = False
    assert film(32, 33) == []
    there["on"] = True
    assert film(33, 34) == [33.5]  # the next one


def test_a_choice_that_was_coming_up_when_the_game_was_held_is_still_told():
    g = stage.Guard(lambda f: stage.Sign("倒计时"))
    g.on = True
    assert not any(g.sees(t, None) for t in np.arange(1, 1.3, 0.02))
    g.goes_on(1.3, 20.0)
    assert any(g.sees(t, None) for t in np.arange(20.0, 20.4, 0.02))


def test_the_game_is_told_that_it_is_in_front_after_every_hold():
    s = stage.Stage.__new__(stage.Stage)
    s._eye, s._still, s._since, s.guard, s.note = threading.RLock(), scene(), 0.0, None, lambda *a, **k: None
    s._hold, s.hands = SimpleNamespace(set=lambda on: None), SimpleNamespace(_awake=True)
    s.hwnd = 0
    s.release()
    assert s.hands._awake is False


class Window:
    """A film: (from second, picture). Stops like the real one when the guard sees something."""

    def __init__(self, film):
        self.film, self.t, self.caught, self.guard = film, 0.0, "", None

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += 3 * s  # fewer pictures to look at
        if sign := kit.look(self.full()):
            self.caught = sign.word

    def full(self):
        i = max(i for i, (at, _) in enumerate(self.film) if self.t >= at)
        return self._picture(i, int(self.t * 20) % 8)

    @functools.cache  # noqa: B019
    def _picture(self, i, shift):
        """Moves a little, except where something can be read."""
        f = self.film[i][1]
        return np.roll(f, shift, 1) if f.any() and not kit.look(f) and not signs.moves(f) and signs.subtitle(f) is None else f

    def capture_full(self):
        return Image.fromarray(self.full())

    def capture(self):
        return kit.Kit.native(self.capture_full())


def test_watch_collects_the_words_and_stops_at_the_choice(monkeypatch):
    monkeypatch.setattr(kit, "STILL", 99)  # these pictures do not move while somebody talks
    film = [(0, scene()), (1, scene("头好疼")), (2, scene("要不要我带你去医院")), (3, scene()), (4, scene(line=880, options=[(300, 500, "向左")]))]
    k = kit.Kit(Window(film))
    said = k.watch(40)
    assert "2 句字幕" in said.text and "限定时间" in said.text
    assert 3.9 < k.win.t < 4.3
    assert len(said.pages) == 1
    assert k.sheet(said.pages).width == kit.CELL[0] + 8
    assert "还剩 99%" in k.describe()


def test_options_float_and_other_words_stand_still():
    def seen(place, words="分她一半", since=0.0):
        s = signs.Floating()
        return next((round(t, 1) for t in np.arange(since, since + 4, 0.25) if s.sees(t, scene(ground=90, options=[(*place(t), words)]))), None)

    assert len(signs.options(scene(ground=90, options=[(468, 410, "分她一半"), (1600, 390, "独吞")]))) == 2
    assert signs.options(scene("奖金分你一半", ground=90)) == []  # a subtitle
    assert 1 <= seen(lambda t: (468, 410 + 9 * np.sin(t))) <= 2
    assert seen(lambda t: (468, 410)) is None  # a line of the story
    assert seen(lambda t: (150, 230 + 9 * np.sin(t)), "金钱+1000") is None  # what a choice has changed
    assert signs.options(scene(ground=250)) == []


def test_lamp_tubes_are_no_option(monkeypatch):
    f = scene(ground=90)  # two of them, slanted, as large as an option; the camera sways, and they float
    for y in (240, 262):
        for x in range(140):
            f[y - x // 6 : y - x // 6 + 8, 1740 + x] = 235
    assert signs.options(f) == []
    monkeypatch.setattr(signs, "UPRIGHT", 0)
    assert len(signs.options(f)) == 1


def test_watch_stops_at_options_without_a_countdown_once_nobody_speaks():
    def film(t):
        f = scene("我的手气真不错" if t < 4 else "", ground=60, options=[(468, 410 + 9 * np.sin(t), "分她一半")] if t > 2 else [])
        f[600:800, 600 + int(t * 200) % 800 :][:, :200] = 120  # somebody moves
        return f

    w = Window([])
    w.full = lambda: film(w.t)
    k = kit.Kit(w)
    assert "没有倒计时，在等你选" in k.watch(40).text and 4.5 < w.t < 7


def test_an_option_the_player_goes_on_without_does_not_stop_an_exercise_again():
    def film(t):
        options = [(306, 846 + 9 * np.sin(t), "放弃")] + ([(1500, 410 + 9 * np.sin(t), "再来一次")] if t > 20 else [])
        f = scene(ground=60, options=options)
        f[600:800, 600 + int(t * 200) % 800 :][:, :200] = 120  # somebody moves
        return f

    w = Window([])
    w.full, w.sleep = lambda: film(w.t), lambda s: setattr(w, "t", w.t + s)
    slides = {"now": False}
    w.striker = SimpleNamespace(on=False, hits=[], busy=lambda: slides["now"])
    k = kit.Kit(w)
    assert "在等你选" in k.watch(40, hit_dots=True).text and w.t < 3  # told once
    said = k.watch(40, hit_dots=True).text
    assert "在等你选" in said and "没有再为它停" in said and 21 < w.t < 23  # another one has come up
    slides["now"] = True
    w.t = 0
    k = kit.Kit(w)
    assert "时间到了" in k.watch(5, hit_dots=True).text  # not while a bar slides
    slides["now"] = False
    k.win.t = 30
    assert "在等你选" in k.watch(40).text and w.t < 33  # who does not leave the dots to the program is asked every time


def test_a_countdown_that_the_player_lets_run_out_is_not_told_again():
    def film(t):
        f = scene(ground=60, line=round(900 * (1 - t / 6)) if t < 6 else 0, options=[(468, 410 + 9 * np.sin(t), "温柔安慰")] if t < 6.4 else [])
        f[600:800, 600 + int(t * 200) % 800 :][:, :200] = 120
        return f

    w = Window([])
    w.full, w.sleep = lambda: film(w.t), lambda s: setattr(w, "t", w.t + 3 * s)  # the guard has told of it before
    said = kit.Kit(w).watch(12).text
    assert "时间到了" in said and w.t > 11


def test_a_black_screen_between_two_films_is_waited_for():
    black = np.zeros((1080, 1920, 3), np.uint8)
    k = kit.Kit(Window([(0, black), (4, scene()), (6, scene(line=880))]))
    assert "限定时间" in k.watch(40).text
    k = kit.Kit(Window([(0, black)]))
    assert "画面停住" in k.watch(40).text and k.win.t < 10


def test_people_are_remembered_and_the_picture_of_them_can_change(tmp_path):
    k = kit.Kit(Window([(0, scene())]), state_dir=tmp_path)
    assert "人物档案" not in k.opening()
    k.note_person({"who": "红衣女孩", "day": 1, "what": "在楼下撞翻了我的面", "feeling": "先生气，后来想笑", "promise": "请她吃面"})
    k.edit_person({"who": "红衣女孩", "day": 1, "view": "冒失鬼"})
    k.note_person({"who": "小林", "day": 2, "what": "她告诉我名字", "before": "红衣女孩"})
    k.note_person({"who": "小林", "day": 2, "what": "她借了我一把伞，蓝色的"})
    assert "第一次记" in k.note_love({"day": 2, "levels": [{"who": "小林", "affection": 6}]})
    assert "上次第2天 6%" in k.note_love({"day": 3, "levels": [{"who": "小林", "affection": 15}]})
    said = k.edit_person({"who": "小林", "day": 3, "view": "嘴硬心软，我挺喜欢她", "changes": [{"id": 2, "what": "她告诉我名字，还借了我伞"}], "drop": [3, 9]})
    assert "第 2 笔改好了" in said and "第 3 笔删掉了" in said and "第 9 笔没有删" in said

    k = kit.Kit(Window([(0, scene())]), state_dir=tmp_path)  # the next stretch
    for text in (k.recall_person({"who": "红衣女孩"}), k.opening()):
        assert "## 小林（好感 15%，第3天看的）" in text and "嘴硬心软" in text and "想笑" in text and "还借了我伞" in text and "还没了结：请她吃面" in text
        assert "冒失鬼" not in text and "蓝色" not in text
    assert "冒失鬼" in (tmp_path / "people.jsonl").read_text(encoding="utf-8")  # for the video
    assert "没有记" in k.note_person({"who": "小林", "day": 3, "what": "吃了面", "settled": "请吃面"})
    assert "第 4 笔" in k.note_person({"who": "小林", "day": 3, "what": "吃了面", "settled": "请她吃面"})
    assert "还没了结" not in k.recall_person({"who": "小林"})
    assert "小林" in k.recall_person({"who": "谁也不是"})


def dot(x, y, left, ground=120):
    """A dot to be clicked, with the arc that shows its time."""
    im = Image.fromarray(scene(ground=ground))
    d = ImageDraw.Draw(im)
    d.ellipse((x - 50, y - 50, x + 50, y + 50), fill=(20, 20, 20))
    d.arc((x - 54, y - 54, x + 54, y + 54), 90, 90 + 360 * left, fill=(255, 255, 255), width=5)
    d.ellipse((x - 40, y - 40, x + 40, y + 40), fill=(253, 253, 253))
    return np.asarray(im)


def test_a_dot_is_found_with_the_time_it_has_left():
    for x, y, left in ((488, 376, 1.0), (1503, 371, 0.5), (889, 178, 0.15), (961, 1002, 0.8)):
        a, b, rest = signs.dot(dot(x, y, left))
        assert abs(a - x) <= 1 and abs(b - y) <= 1 and abs(rest - left) < 0.1
    im = Image.fromarray(scene(ground=120))
    ImageDraw.Draw(im).ellipse((600, 400, 680, 480), fill=(255, 255, 255))  # what can be looked at in a room
    assert signs.dot(np.asarray(im)) is None and signs.dot(scene(ground=120)) is None and signs.dot(scene(ground=240)) is None


def test_the_game_stops_at_a_dot_at_once_and_at_the_next_one_again():
    at = {"dot": None}
    g = stage.Guard(lambda f: stage.Sign("圆点", *at["dot"], wait=0) if at["dot"] else None)
    g.on = True
    assert not g.sees(1.0, None)
    at["dot"] = (488, 376)
    assert g.sees(1.03, None) == "圆点" and not g.sees(1.06, None)
    at["dot"] = (1503, 370)
    assert g.sees(1.10, None) == "圆点"


def test_dots_are_clicked_once_each_and_again_if_they_stay():
    done, where = [], {"dot": None}
    w = SimpleNamespace(held=False, newest=(0, scene()), log=None, quick=lambda key, x, y: done.append(key or (round(x), round(y))))
    s = stage.Striker(w, lambda f: where["dot"])
    where["dot"] = (300, 300, "")
    s.sees(1.0, None)
    assert s.hits == []  # not asked for
    s.on = True
    for t in (1.03, 1.06, 1.09):
        s.sees(t, None)
    where["dot"] = (1500, 300, "")
    for t in np.arange(1.2, 2.0, 0.03):
        s.sees(t, None)
    where["dot"] = (1500, 300, "a")
    s.sees(2.1, None)
    time.sleep(0.2)
    assert done == [(200, 200)] + [(1000, 200)] * 3 + ["a"]
    assert [h["seen"] - h["at"] < kit.HIT for h in s.hits] == [True, False, True]


def test_the_player_is_told_of_a_dot_and_can_have_the_dots_clicked():
    k = kit.Kit(Window([(0, scene(ground=90)), (2, dot(488, 376, 0.9))]))
    k.win.striker = SimpleNamespace(on=False, hits=[])
    assert "白圆点，已经替你停住" in k.watch(40).text
    assert "(325, 251)" in k.describe() and "hit_dots" in k.describe()
    k.win.striker.hits = [{"seen": 5.1, "at": 5.0}, {"seen": 6.8, "at": 6.0}]
    assert "途中冒出 2 个" in k._struck() and "做到 1 个" in k._struck()


def arrow(x, y, turn):
    """As the game draws it: a white arrow (down, then turned to the left by quarters) in a dark diamond."""
    im = Image.fromarray(np.zeros((120, 120, 3), np.uint8) + np.uint8(85))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((55, 22, 64, 66), 4, fill=(255, 255, 255))
    d.polygon([(38, 61), (81, 61), (62, 97), (57, 97)], fill=(255, 255, 255))
    out = scene(ground=180)
    out[y - 60 : y + 60, x - 60 : x + 60] = np.rot90(np.asarray(im), turn)
    return out


def test_an_arrow_is_found_with_its_key():
    for turn, key in enumerate("sdwa"):
        x, y, found = signs.prompt(arrow(945, 825, turn))
        assert found == key and abs(x - 945) <= 3 and abs(y - 825) <= 3
    for other in (scene("要不要我带你去医院", ground=90), scene(ground=240), scene(ground=90, options=[(945, 825, "向下")])):
        assert signs.prompt(other) is None


def test_a_character_with_unlike_halves_is_no_arrow(monkeypatch):
    f = scene(ground=90)  # as large and as white as an arrow, and with strokes where an arrow has them, like the 呢 of a subtitle
    for x, y, w, h in ((-4, -38, 9, 77), (5, -8, 17, 31), (-17, 5, 8, 7)):
        f[965 + y : 965 + y + h, 990 + x : 990 + x + w] = 255
    assert signs.arrow(f) is None
    monkeypatch.setattr(signs, "ALIKE", 0)
    assert signs.arrow(f)
    k = kit.Kit(Window([(0, scene(ground=90)), (2, arrow(945, 825, 3))]))
    k.win.striker = SimpleNamespace(on=False, hits=[])
    assert "箭头，已经替你停住" in k.watch(40).text
    assert "字母键 A" in k.describe() and "hit_dots" in k.describe()


def disc(x, y, left, colour=(0, 255, 235)):
    """As the game draws it: a disc in blue-green, an arc around it that runs out."""
    im = Image.fromarray(scene(ground=200))
    d = ImageDraw.Draw(im)
    d.ellipse((x - 29, y - 29, x + 29, y + 29), fill=colour)
    d.arc((x - 41, y - 41, x + 41, y + 41), 90, 90 + 360 * left, fill=colour, width=5)
    return np.asarray(im)


def test_what_has_to_be_clicked_many_times_is_found_and_clicked_until_it_goes():
    x, y, left = signs.many(disc(960, 538, 0.6))
    assert abs(x - 960) <= 2 and abs(y - 538) <= 2 and abs(left - 0.6) < 0.1
    assert signs.prompt(disc(960, 538, 0.6)[..., ::-1])[2] == signs.MANY  # blue first
    assert signs.many(disc(960, 538, 0.6, (255, 255, 255))) is None and signs.many(scene(ground=240)) is None
    ring = Image.fromarray(scene(ground=60))
    ImageDraw.Draw(ring).ellipse((900, 480, 1010, 590), outline=(0, 255, 235), width=5)  # an arrow that was hit
    assert signs.many(np.asarray(ring)) is None

    done = []
    w = SimpleNamespace(held=False, newest=(0, scene()), log=None, quick=lambda *a: done.append(a[0]))
    s = stage.Striker(w, lambda f: (960, 538, signs.MANY))
    s.on = True
    for t in np.arange(1.0, 2.5, 0.033):
        s.sees(t, None)
    time.sleep(0.2)
    assert 13 <= len(done) <= 20 and set(done) == {""}

    hit = stage.Striker(w, lambda f: f)
    hit.on = True
    for t, sign in ((1.0, (300, 300, "")), (1.05, (300, 300, signs.MANY)), (1.1, (301, 300, signs.MANY)), (3.0, (300, 300, signs.MANY))):
        hit.sees(t, sign)  # white, then for a moment blue-green, because it was hit; much later one that is meant
    assert [(h["key"], h["at"]) for h in hit.hits] == [("", 1.0), (signs.MANY, 3.0)]

    k = kit.Kit(Window([(0, scene(ground=90)), (2, disc(960, 538, 0.9))]))
    k.win.striker = s
    assert "程序替你点了" in k._struck() and "点够了" in k._struck() and "白圆点" not in k._struck()
    for stay, word in ((2.6, "看样子没点够"), (5.0, "要看后面的画面")):  # one of 50 clicks takes 5 s, and was enough
        s.hits[-1]["seen"] = s.hits[-1]["at"] + stay
        assert word in k._struck()
    s.on = False
    assert "连点的青色圆点，已经替你停住" in k.watch(40).text
    assert "(640, 359)" in k.describe() and "hit_dots" in k.describe()


def bar(marker, line=(255, 255, 255), part=(100, 253, 244)):
    """As the game draws it: a white line with a blue-green part, and a white marker that slides along it."""
    im = Image.fromarray(scene(ground=150))
    d = ImageDraw.Draw(im)
    d.rectangle((1070, 902, 1186, 927), fill=(60, 205, 195))
    d.rectangle((590, 913, 1330, 917), fill=line)
    d.rectangle((1070, 913, 1186, 917), fill=part)
    if marker:
        d.rectangle((marker - 6, 890, marker + 6, 938), fill=(255, 255, 255))
    return np.asarray(im)


def test_a_shortcut_stops_where_something_has_to_be_answered_in_time():
    w = Window([(0, scene(ground=90)), (2, scene(line=500, ground=90))])
    k = kit.Kit(w)
    k.watch(40)
    assert w.caught and "限定时间" in k.halt(None, None, {"tool": "watch"}, False, True)
    w.caught = ""
    assert "限定时间" not in k.halt(None, None, {"tool": "watch"}, False, True)


def test_a_sliding_bar_is_found_with_its_marker():
    for x in (600, 900, 1072, 1128, 1186, 1300):
        for f in (bar(x), bar(x)[..., ::-1]):
            b = signs.bar(f)
            assert abs(b.left - 1070) <= 14 and abs(b.right - 1186) <= 14 and 912 <= b.y <= 918 and abs(b.marker - x) <= 1
    assert signs.bar(bar(None)) is None  # over
    assert signs.bar(bar(1250, line=(230, 30, 40), part=(180, 20, 60))) is None  # missed
    for other in (scene(ground=250), scene("要不要我带你去医院", ground=90), disc(960, 538, 0.6), scene(line=500, ground=90)):
        assert signs.bar(other) is None

    k = kit.Kit(Window([(0, scene(ground=90)), (2, bar(700))]))
    k.win.striker = SimpleNamespace(on=False, hits=[])
    assert "横条，已经替你停住" in k.watch(40).text
    assert "467" in k.describe() and "713" in k.describe() and "hit_dots" in k.describe()


def test_the_click_on_a_sliding_bar_is_timed():
    for speed in (500, 950, 1600):
        done = []
        w = SimpleNamespace(held=False, newest=(0, scene()), log=None, lag=0.05, quick=lambda key, x, y, done=done: done.append((key, time.perf_counter())))
        s = stage.Striker(w, lambda f: None, lambda f: f)
        s.on, began = True, time.perf_counter()
        while (x := 568 + speed * (time.perf_counter() - began)) < 1300 and not (done and x > 568 + speed * (done[0][1] - began + 0.05)):
            s.sees(time.perf_counter(), signs.Bar(1070, 1186, 914, x))
            time.sleep(0.012)
        assert len(done) == 1 and done[0][0] == ""
        assert abs(568 + speed * (done[0][1] + 0.05 - began) - 1128) < 0.02 * speed + 10  # the marker, when the click works

    k = kit.Kit(Window([(0, scene())]))
    k.win.striker = s
    assert "1 根滑白条的横条" in k._struck() and "点中 1 根" in k._struck()
    s.hits[0]["end"] = 1290.0
    assert "点中 0 根" in k._struck()


def test_the_players_turn_in_a_fight_is_seen_though_its_words_stand_still():
    im = Image.fromarray(scene(ground=225))  # a bright wall behind them
    d = ImageDraw.Draw(im)
    for points, colour in ((signs.SHADOW, (120, 120, 120)), (signs.STROKES, (255, 255, 255))):
        for x, y in points.tolist():
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colour)
    assert signs.moves(np.asarray(im))
    for ground in (0, 120, 240, 255):
        assert not signs.moves(scene(ground=ground))
    w = Window([(0, scene(ground=90)), (3, np.asarray(im))])
    assert "没有倒计时，在等你选" in kit.Kit(w).watch(40).text and w.t < 6


def test_dots_are_answered_from_the_click_on_that_begins_the_film():
    k, ready = kit.Kit(Window([(0, scene())])), []
    k.win.striker = SimpleNamespace(on=False, hits=[], busy=lambda: False)

    def click(a):
        ready.append(k.win.striker.on)
        k.win.striker.hits.append({"seen": 0.2, "at": 0.1})  # the first arrow comes at once
        return Report("点了。")

    said = k._then(click, {"then_watch": True, "hit_dots": True}).text
    assert ready == [True] and "做到 1 个" in said and not k.win.striker.on
    k._then(click, {"then_watch": True})
    assert ready == [True, False] and not k.win.striker.on


def frog(angle, reach=80):
    im = Image.fromarray(scene(ground=150))
    a, (x, y) = np.radians(angle), signs.FROG
    ImageDraw.Draw(im).line([(x + r * np.sin(a), y - r * np.cos(a)) for r in (30, reach)], fill=(255, 0, 0), width=17)
    ImageDraw.Draw(im).ellipse((1165, 570, 1230, 706), outline=(255, 0, 0), width=4)  # a bottle: a red line around it
    ImageDraw.Draw(im).ellipse((700, 760, 750, 810), outline=(255, 0, 0), width=4)
    return np.asarray(im)


def test_the_tongue_is_measured():
    for angle, reach in ((-60, 80), (0, 80), (35, 80), (84, 80), (20, 180)):
        a, r = signs.tongue(frog(angle, reach))
        assert abs(a - angle) < 1.5 and abs(r - reach) < 12
    assert signs.tongue(scene(ground=150)) is None
    assert abs(signs.towards(signs.FROG[0] + 300, signs.FROG[1] - 300) - 45) < 0.1


class Swinging:
    """A tongue that swings at 64 degrees a second in real time, and goes out 30 ms after a click for 0.3 s."""

    lag, caught, hands = 0.05, "", SimpleNamespace(wake=lambda: None)
    now, sleep = staticmethod(time.perf_counter), staticmethod(time.sleep)

    def __init__(self):
        self.shots, self.back = [], 0.0
        self.pictures = {a: frog(a)[..., ::-1] for a in range(-86, 87)}

    def angle(self, t):
        x = (64 * t) % 344
        return x - 86 if x < 172 else 258 - x

    @property
    def newest(self):
        t = time.perf_counter()
        if t < self.back:
            return t, self.out
        t -= t % 0.02
        return t, self.pictures[round(self.angle(t))]

    def quick(self, key, x, y):
        t = time.perf_counter() + 0.03
        self.shots.append(self.angle(t))
        self.out, self.back = frog(self.shots[-1], 180)[..., ::-1], t + 0.3

    def capture(self):
        return kit.Kit.native(Image.fromarray(self.newest[1][..., ::-1]))


def test_the_tongue_goes_where_it_is_wanted():
    k = kit.Kit(Swinging())
    x, y = signs.FROG
    said = k.grab([{"x": (x + 300) / 1.5, "y": (y - 300) / 1.5}, {"x": x / 1.5, "y": (y - 400) / 1.5}, {"x": 5, "y": y / 1.5}])
    assert abs(k.win.shots[0] - 45) < 4 and abs(k.win.shots[1]) < 4 and len(k.win.shots) == 2
    assert "摆不到" in said.text and len(said.pages) == 2


class Moving(Swinging):
    """The same with things that move: the tongue flies out, takes the first thing it touches and comes back."""

    lag = 0.03

    def __init__(self, things, flies=535, touch=75):  # as measured in the game
        self.things, self.got, self.shots = things, [], 0  # each: name, good, where(t) → x, y
        self.flies, self.touch = flies, touch
        self.base = scene(ground=150)[..., ::-1].copy()
        self.began = self.t = time.perf_counter()
        self.a, self.w, self.reach, self.out, self.click, self.seen = 0.0, 64.0, 80.0, 0, None, None

    def _goes_on(self, until):
        while self.t < until:
            self.t += 0.005
            if self.click and self.t >= self.click:
                self.out, self.click, self.shots = 1, None, self.shots + 1
            if not self.out:
                self.a += self.w * 0.005
                if abs(self.a) > 90:
                    self.w = -self.w
                continue
            self.reach += self.flies * 0.005 * self.out
            x, y = signs.FROG[0] + self.reach * np.sin(np.radians(self.a)), signs.FROG[1] - self.reach * np.cos(np.radians(self.a))
            hit = [q for q in self.things if np.hypot(*np.subtract(q[2](self.t - self.began), (x, y))) < self.touch] if self.out > 0 else []
            if hit:
                self.things.remove(hit[0])
                self.got.append(hit[0][:2])
            if hit or not 0 < x < 1920 or y < 0:
                self.out = -1
            if self.reach <= 80:
                self.reach, self.out = 80.0, 0

    @property
    def newest(self):
        t = time.perf_counter()
        t -= t % 0.02
        if self.seen and t <= self.seen[0]:
            return self.seen
        self._goes_on(t)
        im = Image.fromarray(self.base)
        d, (fx, fy), a = ImageDraw.Draw(im), signs.FROG, np.radians(self.a)
        for _, good, where in self.things:
            x, y = where(t - self.began)
            d.ellipse((x - 42, y - 42, x + 42, y + 42), fill=(180, 120, 245) if good else (185, 180, 175))
            d.rectangle((x - 14, y - 22, x + 14, y + 12) if good else (x - 14, y - 12, x + 14, y + 22), fill=(255, 255, 255))
        d.line([(fx + r * np.sin(a), fy - r * np.cos(a)) for r in (30, self.reach)], fill=(0, 0, 255), width=17)
        self.seen = t, np.asarray(im)
        return self.seen

    def quick(self, key, x, y):
        self.click = time.perf_counter() + 0.03


def test_what_drifts_is_followed_and_caught_and_the_bad_left_alone():
    def drifts(x, y, run):  # to and fro, a different time for each
        return lambda t: (x + 108 * abs((t + 0.4) % (2 * run) - run), y)

    good = [("a", True, drifts(500, 860, 1.1)), ("b", True, drifts(1150, 640, 1.5)), ("c", True, drifts(1500, 760, 0.8))]
    bad = [("d", False, drifts(600, 640, 1.2)), ("e", False, drifts(1500, 300, 1.6))]
    k = kit.Kit(Moving([*good, *bad]))
    k.win.newest  # noqa: B018 — the picture the player has seen
    where = [[{"x": p[2](0)[0] / 1.5, "y": p[2](0)[1] / 1.5} for p in some] for some in (good, bad)]
    said = k.grab(where[0], kit.DRIFT, where[1], 25)
    assert sorted(k.win.got) == [("a", True), ("b", True), ("c", True)], (k.win.got, said.text)
    assert "要抓的都不见了" in said.text and "多半抓到了的：" in said.text and said.pages


def test_what_is_lost_from_sight_is_not_said_to_be_caught():
    hides = ("a", True, lambda t: (1700, 400 if t < 0.6 else -500))  # it goes away by itself
    k = kit.Kit(Moving([hides]))
    k.win.a = -80.0  # the tongue points elsewhere
    k.win.newest  # noqa: B018
    said = k.grab([{"x": 1700 / 1.5, "y": 400 / 1.5}], kit.DRIFT, seconds=8).text
    assert "跟丢了" in said and "多半抓到了" not in said, said


def test_what_falls_is_found_by_its_movement_and_caught():
    def falls(x, since):
        return lambda t: (x, -60 + 220 * (t - since))

    at = np.random.default_rng(3).uniform(300, 1650, 16)
    k = kit.Kit(Moving([(str(i), True, falls(float(x), 0.8 * i - 3)) for i, x in enumerate(at)]))
    said = k.grab([], kit.FALL, seconds=9)
    assert len(k.win.got) >= 3 and len(k.win.got) >= 0.7 * k.win.shots, (k.win.got, k.win.shots, said.text)


def test_a_thief_is_foretold_and_seen_on_the_tongue():
    base, (fx, fy) = scene(ground=150)[..., ::-1], signs.FROG

    def picture(x, y):
        im = Image.fromarray(base.copy())
        ImageDraw.Draw(im).ellipse((x - 42, y - 48, x + 42, y + 48), fill=(150, 70, 110))  # BGR: purple
        ImageDraw.Draw(im).ellipse((x + 160, y - 200, x + 244, y - 116), fill=(180, 120, 245))  # what it is after
        return np.asarray(im)

    thieves = catching.Thieves(bombs=1)
    for i in range(30):  # it walks
        thieves.follow(i * 0.04, picture(1300 - 90 * i * 0.04, 500 - 60 * i * 0.04), 25.0)
        assert not any(q.taken for q in thieves.all)
    (q,) = thieves.known()
    assert q.good and np.hypot(q.vx + 90, q.vy + 60) < 12
    x, y = q.places(np.array([1.5]), 29 * 0.04)
    assert abs(x[0, 0] - (1300 - 90 * 2.66)) < 25 and abs(y[0, 0] - (500 - 60 * 2.66)) < 25

    now, points = 29 * 0.04, 40.0  # the tongue comes back from the right
    goes = catching.best([q], now, points, -64.0)
    assert goes[1] == 1 and goes[3] > 0  # worth a shot
    q.good, q.worth = False, -3.0
    assert catching.best([q], now, points, -64.0)[3] <= 0  # without a bomb better none

    a, far, seen = np.arctan2(q.x - fx, fy - q.y), np.hypot(q.x - fx, fy - q.y), []
    for i in range(1, 12):  # the tongue pulls it in
        r = far - 320 * i * 0.04
        thieves.follow(now + i * 0.04, picture(fx + r * np.sin(a), fy - r * np.cos(a)), np.degrees(a))
        seen.append(any(q.taken for q in thieves.all))
    assert seen[-1] and not seen[1]


def test_nothing_of_the_general_kit_is_replaced_by_mistake():
    meant = {"wrap_up", "waits", "no_news", "words", "sections", "opening", "resume", "settle", "halt", "describe", "sheet", "tools"}
    assert {n for n in vars(kit.Kit) if not n.startswith("__")} & set(dir(general.Kit)) == meant
    k = kit.Kit(Window([(0, scene())]))
    assert [n for n in vars(k) if callable(getattr(general.Kit, n, None))] == []


def installed(folder, name_file):
    for name, what in {f"{start.NAME}.exe": b"exe", f"{start.DATA}/app.info": name_file, f"{start.DATA}/globalgamemanagers": b"x" + start.NAME.encode() + b"y",
                       f"{start.DATA}/films/1.mp4": b"film", f"{start.NAME}_BackUpThisFolder_ButDontShipItWithYourGame/big": b"big"}.items():  # fmt: skip
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(what)
    return folder


def test_the_copy_has_its_own_name_and_the_game_keeps_its_own(tmp_path):
    game, to = installed(tmp_path / "game", start.NAME.encode()), tmp_path / start.FOLDER
    start.make(game, to)
    assert (to / start.DATA / "globalgamemanagers").read_bytes() == b"x" + start.TITLE.encode() + b"y"
    assert (game / start.DATA / "app.info").read_bytes() == start.NAME.encode()
    assert (to / start.DATA / "films/1.mp4").samefile(game / start.DATA / "films/1.mp4")  # no room taken
    assert not list(to.glob("*BackUp*")) and (to / "steam_appid.txt").read_text() == start.ID
    assert start.TITLE == games.load("rebirth2").window


def test_another_version_of_the_game_leaves_no_half_copy(tmp_path):
    game = installed(tmp_path / "game", b"another name")
    with pytest.raises(SystemExit):
        start.make(game, tmp_path / start.FOLDER)
    assert [p.name for p in tmp_path.iterdir()] == ["game"] and (game / start.DATA / "films/1.mp4").read_bytes() == b"film"


def test_without_the_library_it_says_how_to_begin(monkeypatch):
    monkeypatch.setitem(sys.modules, "windows_capture", None)
    with pytest.raises(SystemExit, match="--with windows-capture"):
        stage.Stage._listen(SimpleNamespace(hwnd=0))
