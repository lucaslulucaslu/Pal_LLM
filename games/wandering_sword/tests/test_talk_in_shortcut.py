"""Talks read by a shortcut. One that came only after the step had begun, and closed again, left the screen as it was: the shortcut
stopped, as if nothing had been done. And of two talks of the same length only what differed was shown, without the name of
somebody who spoke in both, or they stood side by side, made smaller."""

import numpy as np
import pytest
from test_wandering_sword import TalkWindow

from games.wandering_sword.kit import STRIP, Kit, closer
from pal_llm.shortcuts import Shortcuts


def run(parts):
    win = TalkWindow(parts)
    kit, short = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in kit.tools() if t.move}
    short.make("翻完再等", "", [{"tool": "read_dialogue", "args": {"wait": 2}}, {"tool": "wait", "args": {"seconds": 1}}], moves, {})
    text, _, whole = short.run("翻完再等", {}, 1, moves, kit)
    return text, whole, win


@pytest.mark.parametrize("names", [["talk_who"], ["talk_who", "talk_xiaotong"]])
def test_a_talk_that_came_and_went_is_no_reason_to_stop(sample, names):
    room, (first, *others) = sample("scene_room"), [sample(n) for n in names]
    text, whole, win = run([[(room, 1), (first, 9)], *([(p, 9)] for p in others), [(room, 9)]])
    assert whole and f"翻了 {len(names)} 句" in text and "等了 1 秒" in text and len(win.presses) == len(names)


def test_a_sentence_that_stays_still_stops_it(sample):
    text, whole, win = run([[(sample("talk_choice"), 99)]])
    assert not whole and "没起作用" in text and "等了 1 秒" not in text and len(win.presses) == 2


def test_no_talk_at_all_still_stops_it(sample):
    text, whole, win = run([[(sample("scene_room"), 99)]])
    assert not whole and "没有看到对话框" in text and not win.presses


def test_the_name_stays_when_one_speaker_has_both_talks(sample):
    """Two short sentences of 瑶姬 from a recording: half of her name was left."""
    pages = [sample(n)[STRIP] for n in ("talk_yaoji_truth", "talk_yaoji_go")]
    im = np.asarray(Kit(None).sheet(pages))
    assert im.shape == (160, 1034, 3)
    assert all((im[80 * i :][:74, 30:1030] == closer(p)).all() for i, p in enumerate(pages))


def test_two_talks_of_one_length_are_shown_in_full_size(sample):
    a, b, c = (sample(n)[STRIP] for n in ("talk_who", "talk_xiaotong", "talk_headache"))
    for pages in [[a, b], [a, a], [np.vstack([a, b] * 5), np.vstack([b, c] * 5)]]:
        im, h = np.asarray(Kit(None).sheet(pages)), len(closer(pages[0]))
        assert all((im[(h + 6) * i :][:h, 30:1030] == closer(p)).all() for i, p in enumerate(pages))


def test_long_ones_still_go_on_one_sheet(sample):
    """Side by side where that leaves them larger than one below the other."""
    a, b = (sample(n)[STRIP] for n in ("talk_who", "talk_xiaotong"))
    im = Kit(None).sheet([np.vstack([a, b] * 10), np.vstack([b, a] * 10)])
    assert im.width == 1280 and 880 < im.height <= 1500


def test_whole_pictures_are_still_cut_to_what_changes(sample):
    a, b = sample("amount_one"), sample("amount_two")
    im = Kit(None).sheet([a, b])
    assert im.width < 640 and im.height < 400
