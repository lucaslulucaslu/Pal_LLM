"""Lines on the black screen between two scenes, on pictures from the recordings. Nobody told the player of them, and they counted as
time without a talk: 28 of 928 readings met some, and 15 of those were over before the talk went on."""

import numpy as np
import pytest
from test_talk_in_shortcut import run
from test_wandering_sword import TALKS, TOLD, read, sentences

from games.wandering_sword.kit import MOST, STRIP, Kit, caption, stands

LINES = {"caption_tear": 1, "caption_ten_days": 1, "caption_two_lines": 2, "caption_four_lines": 4}
OTHERS = ["caption_not_notice", "caption_not_loading", "caption_not_campfire", "walk_black", "choice_fight", "scene_room", "scene_battle", "lost_trial", "lost_for_good", "gained_bright", "icons_scene"]


def faded(f, by):
    return (f * by).astype(np.uint8)


def black(f):
    return np.zeros_like(f)


@pytest.mark.parametrize("name", [*LINES, *OTHERS, *TALKS, *TOLD])
def test_such_lines_are_recognised(sample, name):
    assert (caption(sample(name)) is not None) == (name in LINES)


@pytest.mark.parametrize("name", LINES)
def test_all_of_the_writing_is_kept(sample, name):
    f = sample(name)
    lines = caption(f)
    assert lines.shape == (120 * -(-LINES[name] // 2), 1000, 3)
    assert (lines.max(2) > 100).sum() == (f.max(2) > 100).sum() > 100
    shown = np.asarray(Kit(None).sheet([lines]))
    assert (shown[:-6, 30:-4].min(2) > 200).sum() == (f.min(2) > 200).sum(), "also on the sheet"


def test_they_are_shown_in_their_place_between_the_sentences(sample):
    a, b, tear, days, room = (sample(n) for n in ("talk_who", "talk_xiaotong", "caption_tear", "caption_ten_days", "scene_room"))
    dark = (black(a), 2)
    rep, win = read([[(a, 9)], [dark, (faded(tear, 0.6), 0.5), (tear, 3), (faded(tear, 0.6), 0.5), dark, (days, 4), dark, (b, 9)], [(room, 99)]])
    assert rep.ok and "翻了 2 句" in rep.text and "2 段字" in rep.text and len(win.presses) == 2
    strips = sentences(rep)
    assert [bool((s == p).all()) for s, p in zip(strips, (a[STRIP], caption(tear), caption(days), b[STRIP]), strict=True)] == [True] * 4, "each once, at its brightest"


def test_the_time_to_wait_begins_anew_after_them(sample):
    a, four, room = (sample(n) for n in ("talk_who", "caption_four_lines", "scene_room"))
    rep, win = read([[(a, 9)], [(black(a), 3), (four, 5), (black(a), 99)]], wait=4)
    assert "翻了 1 句" in rep.text and "等了 4 秒没有再出现" in rep.text and "1 段字" in rep.text and 12 < win.t < 13.5
    assert len(sentences(rep)) == 3, "four lines take two strips"
    rep, _ = read([[(a, 9)], [(room, 99)]])
    assert "段字" not in rep.text


def test_lines_that_stay_do_not_keep_it_waiting(sample):
    rep, win = read([[(sample("talk_who"), 9)], [(sample("caption_tear"), 999)]], wait=4)
    assert "等了 4 秒没有再出现" in rep.text and win.t < 7 + stands(caption(sample("caption_tear"))) < 26


# 20261229-024608, actions 253 and 260: the fight was over, and these stood there for 32.3 and 36.2 s. The readings gave up after 10 s of
# them and 15 more, and the player pressed space, which changed nothing.
LONG = {"caption_long_three": 32.3, "caption_long_five": 36.2}


@pytest.mark.parametrize("name", LONG)
@pytest.mark.parametrize("wait", [4, 15])
def test_long_lines_are_read_to_their_end(sample, name, wait):
    f, a, room = sample(name), sample("talk_who"), sample("scene_room")
    rep, win = read([[(black(a), 3), (faded(f, 0.6), 0.5), (f, LONG[name] - 1), (faded(f, 0.6), 0.5), (black(a), 1), (a, 99)], [(room, 99)]], wait=wait)
    assert rep.ok and "翻了 1 句" in rep.text and "1 段字" in rep.text and len(win.presses) == 1
    assert (np.vstack(sentences(rep)[:-1]) == caption(f)).all()


def test_the_more_is_written_the_longer_it_is_waited_for(sample):
    short, *long = (stands(caption(sample(n))) for n in ("caption_ten_days", *LONG))
    assert short < 13 and all(s + 5 < most < s + 20 for s, most in zip(LONG.values(), long))


def test_without_any_talk_they_are_shown_too(sample):
    days, room = sample("caption_ten_days"), sample("scene_room")
    rep, win = read([[(days, 4), (room, 99)]])
    assert not rep.ok and "没有看到对话框" in rep.text and "1 段字" in rep.text and not win.presses and (rep.pages[0] == caption(days)).all()


def test_without_any_talk_the_icons_end_it_after_them(sample):
    """20261229-024608, action 262: the lines went, the icons were there 2 s later, and it waited for 9 s more."""
    five, back = sample("caption_long_five"), sample("icons_after_caption")
    rep, win = read([[(five, 11), (black(five), 2), (back, 99)]], wait=12)
    assert not rep.ok and "没有看到对话框，右上角那排图标又出来了" in rep.text and "等了" not in rep.text and "1 段字" in rep.text
    assert 14 <= win.t < 14.5 and not win.presses and (rep.pages[0] == caption(five)).all()


def test_so_does_a_fight(sample):
    days = sample("caption_ten_days")
    rep, win = read([[(days, 4), (black(days), 1), (sample("fight_auto"), 99)]], wait=12)
    assert not rep.ok and "进了战斗" in rep.text and 6 <= win.t < 6.5 and not win.presses


def test_icons_before_them_or_for_a_moment_after_them_do_not(sample):
    days, back, a = sample("caption_ten_days"), sample("icons_after_caption"), sample("talk_who")
    rep, win = read([[(back, 3), (black(days), 1), (days, 4), (black(days), 1), (back, 0.5), (a, 9)], [(back, 99)]], wait=12)
    assert rep.ok and "翻了 1 句" in rep.text and "1 段字" in rep.text and len(win.presses) == 1


def test_many_of_them_do_not_make_the_sheet_too_high(sample):
    a, b, four = (sample(n) for n in ("talk_who", "talk_xiaotong", "caption_four_lines"))
    rep, _ = read([[(a, 9)], *([(four, 3), (p, 9)] for p in [b, a] * 20)])
    assert "放满" in rep.text and np.asarray(Kit(None).sheet(rep.pages)).shape[0] <= MOST + 6


def test_a_shortcut_shows_them(sample):
    a, days, room = (sample(n) for n in ("talk_who", "caption_ten_days", "scene_room"))
    text, whole, _ = run([[(a, 9)], [(days, 4), (room, 99)]])
    assert whole and "1 段字" in text
