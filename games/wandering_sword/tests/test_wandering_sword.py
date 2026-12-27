"""Reading a talk, on pictures from the recordings."""

import numpy as np
import pytest

from games.wandering_sword.kit import MOST, STRIP, Kit, differ, talking

TALKS = ["talk_who", "talk_xiaotong", "talk_headache", "talk_desert", "talk_dots_jiang", "talk_dots_yuwen", "talk_choice", "talk_thanks", "talk_poison", "talk_crates_clear", "talk_crates_faint"]
TOLD = ["talk_told_lake", "talk_told_temple"]  # by nobody: no face, no name, the "v" 2 px further to the right
SCENES = ["scene_room", "scene_village", "scene_menu", "scene_battle"]
PALE = ["scene_pale_stones", "scene_pale_stairs", "scene_pale_steps", "scene_pale_tiles", "scene_pale_wall"]  # as bright against their surroundings as a "v"


class TalkWindow:
    """Plays `parts`: each a list of (picture, seconds), its last picture stays. Space goes on to the next part, but only when
    the last picture is there and has a box; `deaf` presses are lost."""

    def __init__(self, parts, deaf=0):
        self.parts, self.deaf, self.t, self.since, self.presses = list(parts), deaf, 0.0, 0.0, []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def capture(self):
        return self.shown()[:]  # another object each time, as from the real window

    def shown(self):
        left = self.t - self.since
        for picture, seconds in self.parts[0]:
            if left < seconds:
                break
            left -= seconds
        return picture

    def tap(self, key, ms=60):
        f = self.shown()
        self.presses.append((key, talking(f)))
        if self.deaf:
            self.deaf -= 1
        elif talking(f) and f is self.parts[0][-1][0] and len(self.parts) > 1:
            self.parts.pop(0)
            self.since = self.t
        self.sleep(ms / 1000)


def read(parts, deaf=0, **args):
    win = TalkWindow(parts, deaf)
    tool = next(t for t in Kit(win).tools() if t.name == "read_dialogue")
    rep = tool.do(args)
    assert all(p == ("space", True) for p in win.presses), "space only while the box is open"
    return rep, win


def sentences(rep):
    h = STRIP[0].stop - STRIP[0].start
    return [rep.pages[0][i : i + h] for i in range(0, len(rep.pages[0]), h)]


@pytest.mark.parametrize("name", TALKS + TOLD + SCENES + PALE)
def test_the_box_of_a_talk_is_recognised(sample, name):
    assert Kit.see(sample(name)) == {"对话框": name in TALKS + TOLD}


def test_another_sentence_or_another_speaker(sample):
    assert differ(sample("talk_who"), sample("talk_xiaotong"))
    assert differ(sample("talk_dots_jiang"), sample("talk_dots_yuwen")), "both say only ……"
    assert not differ(sample("talk_who"), sample("talk_who"))


def test_a_talk_is_read_across_a_scene(sample):
    a, b, c, room = (sample(n) for n in ("talk_who", "talk_xiaotong", "talk_headache", "scene_room"))
    rep, win = read([[(a, 9)], [(b, 9)], [(room, 3), (c, 9)], [(room, 9)]])
    assert rep.ok and "翻了 3 句" in rep.text and "对话框关了" in rep.text and len(win.presses) == 3
    assert [bool((s == p[STRIP]).all()) for s, p in zip(sentences(rep), (a, b, c), strict=True)] == [True] * 3


def test_what_is_told_by_nobody_is_read_like_a_sentence(sample):
    a, told, b, room = (sample(n) for n in ("talk_who", "talk_told_lake", "talk_told_after", "scene_room"))
    rep, win = read([[(a, 9)], [(told, 9)], [(b, 9)], [(room, 9)]])
    assert "翻了 3 句" in rep.text and "对话框关了" in rep.text and len(win.presses) == 3
    strip = sentences(rep)[1]
    assert (strip == told[STRIP]).all() and strip[:3].max() < 190 < strip[:12].max(), "no letter is cut off"


def test_how_long_to_wait_can_be_said(sample):
    a, b, room = sample("talk_who"), sample("talk_xiaotong"), sample("scene_room")
    parts = [[(a, 9)], [(room, 7), (b, 9)], [(room, 9)]]
    assert "翻了 1 句" in read(parts)[0].text
    assert "翻了 2 句" in read(parts, wait=10)[0].text


def test_it_stops_where_space_does_nothing(sample):
    a, choice = sample("talk_who"), sample("talk_choice")
    rep, win = read([[(a, 9)], [(choice, 9)]])
    assert "翻了 2 句" in rep.text and "没有变" in rep.text and len(win.presses) == 3


def test_a_choice_before_pale_crates_is_one_sentence(sample):
    """The "v" bobs up and down in 2 s, and is hard to see for half of them."""
    a, clear, faint = (sample(n) for n in ("talk_who", "talk_crates_clear", "talk_crates_faint"))
    rep, win = read([[(a, 9)], [(clear, 1.0), (faint, 1.0)] * 30])
    assert "翻了 2 句" in rep.text and "没有变" in rep.text and len(win.presses) == 3


def test_a_sentence_stays_the_same_while_its_v_cannot_be_seen(sample):
    a, clear = sample("talk_who"), sample("talk_crates_clear")
    hidden = clear.copy()
    hidden[660:720, 1056:1098] = 120
    assert talking(hidden), "the brushwork beside it is enough"
    hidden[584:720, 1010:1180] = 120
    assert not talking(hidden)
    win = TalkWindow([[(a, 9)], [(clear, 1.0), (hidden, 1.0)] * 30])
    rep = Kit(win).read_dialogue()
    assert "翻了 2 句" in rep.text and "没有变" in rep.text and len(win.presses) == 3


def test_the_same_words_after_the_box_was_closed_are_another_sentence(sample):
    a, room = sample("talk_dots_jiang"), sample("scene_room")
    rep, _ = read([[(a, 9)], [(room, 1), (a, 9)], [(room, 9)]])
    assert "翻了 2 句" in rep.text and "对话框关了" in rep.text


def test_a_lost_key_is_pressed_again(sample):
    a, b, room = sample("talk_who"), sample("talk_xiaotong"), sample("scene_room")
    rep, _ = read([[(a, 9)], [(b, 9)], [(room, 9)]], deaf=1)
    assert "翻了 2 句" in rep.text and "对话框关了" in rep.text


def test_a_notice_that_drifts_through_the_box_is_no_sentence(sample):
    a, b, room = sample("talk_thanks"), sample("talk_poison"), sample("scene_room")
    drift = [(sample(f"notice_{i}"), 0.1) for i in (1, 2, 3, 4)]
    rep, _ = read([[(a, 9)], [*drift, (b, 9)], [(room, 9)]])
    assert "翻了 2 句" in rep.text and (sentences(rep)[1] == b[STRIP]).all()


def test_nothing_is_pressed_without_a_box(sample):
    rep, win = read([[(sample("scene_village"), 9)]])
    assert not rep.ok and "没有按键" in rep.text and not win.presses and not rep.pages


def test_a_long_talk_is_read_in_parts_in_full_size(sample):
    a, b = sample("talk_who"), sample("talk_xiaotong")
    rep, win = read([[(p, 9)] for p in [a, b] * 15])
    assert f"翻了 {MOST} 句" in rep.text and len(win.presses) == MOST - 1, "the last one is still open"
    assert len(sentences(rep)) == MOST and np.asarray(Kit(win).sheet(rep.pages)).shape[1] >= rep.pages[0].shape[1]
