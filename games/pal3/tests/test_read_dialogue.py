"""Reading a talk, on pictures from the recordings. Tapping space at a fixed pace lost 5 of some 57 sentences: some were never kept,
others were gone before their box had opened."""

import numpy as np
import pytest

from games.pal3 import atlas as A
from games.pal3.kit import ASIDE, BOX, Kit
from pal_llm.controls import Hands

PAGES = {"page_right": 508, "page_left": 762, "page_bare": 762, "page_bright": 508}  # where the sign stands: left of a portrait on the right
OTHER = ["box_opening", "box_empty", "choice_yes", "choice_six", "scene_between", "scene_moved", "he_can_walk", "like_a_choice", "blue_page", "street", "north", "room", "menu", "bar"]


class Told:
    """A game that shows one part after the other. A part is a list of (picture, seconds); its last picture stays until space is
    pressed there, or goes on to the next part if `by_itself` has it. Space does nothing on any other picture, or for `deaf` presses."""

    gone, title, pid, hands = False, "PAL3--SOFTSTAR.sh", None, Hands(0)

    def __init__(self, *parts, deaf=0):
        self.parts, self.deaf = list(parts), deaf
        self.t, self.since, self.cursor, self.presses = 0.0, 0.0, None, []

    def _now(self) -> tuple[np.ndarray, bool]:
        left = self.t - self.since
        for f, seconds in self.parts[0][:-1]:
            if left < seconds:
                return f, False
            left -= seconds
        return self.parts[0][-1][0], True

    def capture(self) -> np.ndarray:
        return self._now()[0]

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds

    def point(self, x, y, seconds=0.5) -> np.ndarray:
        self.cursor = x, y
        self.sleep(seconds)
        return self.capture()

    def tap(self, key: str, ms: int = 60) -> None:
        f, last = self._now()
        self.presses.append((key, A.sign(f) is not None))
        self.sleep(ms / 1000)
        if self.deaf:
            self.deaf -= 1
        elif last and len(self.parts) > 1:
            self.parts.pop(0)
            self.since = self.t


def read(win: Told, pages=10, **more):
    k = Kit(win)
    rep = next(t for t in k.tools() if t.name == "read_dialogue").do({"pages": pages, **more})
    assert all(key == "space" and complete for key, complete in win.presses), "no key before the page is complete"
    return rep


def words(page: np.ndarray, picture: np.ndarray) -> bool:
    """Is this page the box of that picture?"""
    top = A.sign(picture)[1] - BOX[0]
    return page.shape == (BOX[1], 800, 3) and (page == picture[max(0, top) :][: BOX[1]]).all()


@pytest.mark.parametrize("name", [*PAGES, *OTHER])
def test_the_sign_and_the_box_are_recognised(sample, name):
    f = sample(name)
    at = A.sign(f)
    assert (at and at[0]) == PAGES.get(name) and (not at or at[1] in (552, 557))
    assert A.talks(f) == (name in PAGES or name == "box_empty")
    assert A.asks(f) == name.startswith("choice")


@pytest.mark.parametrize("name", ["stands_night_a", "south_bank", "night_roof", "night_store", "fight_won"])
def test_what_is_as_dark_as_a_box_is_none(sample, name):
    """072548, t = 180.5, 514.3 and 1385.4: water, a roof and a wall at night; 055324, t = 348.9: the floor of a fight."""
    f = sample(name)
    assert not A.talks(f) and not Kit.see(f)["talk"]


@pytest.mark.parametrize("columns", [slice(0, 190), slice(610, 800)])
def test_a_portrait_may_hide_one_side_of_a_box_without_the_sign(sample, columns):
    f = sample("box_empty").copy()
    f[440:, columns] = 120, 90, 70
    assert A.sign(f) is None and A.talks(f)


@pytest.mark.parametrize("name", ["box_sunny", "box_on_sand"])
def test_a_box_is_known_before_the_sign_where_sunny_ground_shines_through(sample, name):
    """183321, t = 2407.28: a path in the sun; 042059, t = 1682.37: a beach, the brightest of all. They are dark, but not blue."""
    f = sample(name)
    assert A.sign(f) is None and A.talks(f) and Kit.see(f)["talk"]


def test_bright_water_with_cyan_on_both_sides_is_no_box(sample):
    """042059, t = 602.2: by ship. 0.82 of the rows are cyan on both sides, equally far from the middle, but it is not dark between."""
    assert not A.talks(sample("sea_by_day"))


def test_sunny_ground_needs_the_line_on_both_sides(sample):
    f = sample("box_sunny").copy()
    f[440:, 610:] = 120, 90, 70
    assert not A.talks(f)


def test_a_dark_roof_does_not_end_the_wait_for_the_small_map(sample):
    k = Kit(Told([(sample("night_roof"), 1.0), (sample("stands_night_a"), 99)]))
    assert k._found() and k.atlas.sure and 1 <= k.win.now() < 2


def test_the_cursor_may_lie_on_one_side_of_the_choices(sample):
    f = sample("choice_yes").copy()
    f[285:310, 350:360] = 255
    assert A.asks(f)


def test_every_page_is_kept_once_it_is_complete(sample):
    """As in actions 36 and 39: the box is still opening, or gone for a while, when the next key would have come."""
    right, left, bright = (sample(n) for n in ("page_right", "page_left", "page_bright"))
    opening, empty, between, walk = (sample(n) for n in ("box_opening", "box_empty", "scene_between", "he_can_walk"))
    win = Told([(opening, 0.2), (right, 9)], [(opening, 0.15), (empty, 0.15), (left, 9)], [(between, 5), (opening, 0.2), (empty, 0.2), (bright, 9)], [(between, 0.3), (walk, 9)])
    rep = read(win)
    assert rep.ok and rep.acted and len(win.presses) == 3 and "翻了 3 页，留下 3 页" in rep.text and "头像" in rep.text, rep.text
    assert all(words(p, f) for p, f in zip(rep.pages, (right, left, bright), strict=True))
    assert win.cursor == ASIDE
    assert Kit(win).sheet(rep.pages).width >= 800, "in full size"


def test_the_same_words_again_are_a_new_page(sample):
    right, opening, walk = (sample(n) for n in ("page_right", "box_opening", "he_can_walk"))
    rep = read(Told([(right, 9)], [(opening, 0.3), (right, 9)], [(walk, 9)]))
    assert len(rep.pages) == 2, rep.text


@pytest.mark.parametrize("name", ["choice_yes", "choice_six"])
def test_it_stops_at_choices(sample, name):
    walk = sample("he_can_walk")  # the portrait comes before the choices
    win = Told([(sample("page_bare"), 9)], [(walk, 0.2), (sample(name), 9)])
    rep = read(win)
    assert rep.ok and len(win.presses) == 1 and len(rep.pages) == 1 and "出现了选项" in rep.text and win.t < 2, rep.text
    rep = read(win)
    assert not rep.ok and "没有按键" in rep.text and "选项" in rep.text and len(win.presses) == 1


def test_a_portrait_that_flashes_up_is_not_the_end(sample):
    right, left, walk = (sample(n) for n in ("page_right", "page_left", "he_can_walk"))
    rep = read(Told([(right, 9)], [(walk, 0.4), (left, 9)], [(walk, 9)]))
    assert len(rep.pages) == 2, rep.text


def test_it_goes_on_through_a_scene_with_the_portrait_out_if_told_to_stay(sample):
    """20261230-060621, t = 56 to 236: the portrait is there all the while, and the player had to wait and read anew for every page."""
    one, two, between = (sample(n) for n in ("talk_in_room", "talk_in_room_next", "room_between"))
    parts = lambda: ([(one, 9)], [(between, 6.1), (two, 9)], [(between, 99)])  # noqa: E731
    win = Told(*parts())
    rep = read(win)
    assert len(rep.pages) == 1 and win.t < 2 and rep.text.endswith("头像出来了。"), "as before without it"
    win = Told(*parts())
    rep = read(win, stay=6)
    assert rep.ok and len(win.presses) == 2 and "又等了 6 秒没有新的对话框" in rep.text and 13 < win.t < 15, (rep.text, win.t)
    assert all(words(p, f) for p, f in zip(rep.pages, (one, two), strict=True))


def test_the_wait_begins_when_the_portrait_has_gone_again(sample):
    """The same, action 96: 4.1 s with it, 3 s without, then the next page."""
    one, two, between, scene = (sample(n) for n in ("talk_in_room", "talk_in_room_next", "room_between", "scene_between"))
    rep = read(Told([(one, 9)], [(between, 4.1), (scene, 3), (two, 9)], [(scene, 99)]), stay=6, wait=4)
    assert len(rep.pages) == 2 and "等了 4 秒没有再出现" in rep.text, rep.text


def test_it_stops_at_choices_while_it_stays(sample):
    win = Told([(sample("talk_in_room"), 9)], [(sample("room_between"), 3), (sample("choice_yes"), 99)])
    rep = read(win, stay=6)
    assert len(win.presses) == 1 and "出现了选项" in rep.text and win.t < 4, rep.text


@pytest.mark.parametrize("name, said", [("scene_between", "画面没有换"), ("scene_moved", "画面换了"), (None, "画面黑了")])
def test_it_says_what_has_come_instead_of_the_talk(sample, name, said):
    page = sample("page_right")
    win = Told([(page, 9)], [(sample(name) if name else np.zeros_like(page), 99)])
    rep = read(win, wait=3)
    assert rep.ok and "对话框没了" in rep.text and said in rep.text and 3 <= win.t < 4, (rep.text, win.t)


def test_a_box_without_the_sign_gets_no_key(sample):
    win = Told([(sample("box_empty"), 99)])
    rep = read(win, wait=2)
    assert not rep.ok and not win.presses and "▼" in rep.text


def test_no_more_pages_than_asked_for_and_the_last_one_stays(sample):
    right, left, opening = (sample(n) for n in ("page_right", "page_left", "box_opening"))
    win = Told(*[[(opening, 0.3), (f, 9)] for f in (right, left, right, left)])
    rep = read(win, pages=2)
    assert len(win.presses) == 2 and len(rep.pages) == 3 and "还开着" in rep.text
    rep = read(win, pages=1)
    assert words(rep.pages[0], right) and words(rep.pages[1], left), "it goes on from the page that was open"


def test_a_lost_key_is_pressed_once_more_and_then_it_gives_up(sample):
    right, walk = sample("page_right"), sample("he_can_walk")
    win = Told([(right, 9)], [(walk, 9)], deaf=1)
    assert read(win).ok and len(win.presses) == 2
    win = Told([(right, 9)], [(walk, 9)], deaf=9)
    rep = read(win)
    assert not rep.ok and len(win.presses) == 2 and len(rep.pages) == 1 and "没有翻过去" in rep.text


def test_nothing_to_read(sample):
    win = Told([(sample("he_can_walk"), 99)])
    rep = read(win, wait=2)
    assert not rep.ok and not win.presses and "没有按键" in rep.text and 2 <= win.t < 3


@pytest.mark.parametrize("name", PAGES)
def test_a_box_at_the_top_is_read_as_well(sample, name):
    """There was none in the recordings: this is the lower one, moved up."""
    f, up = sample(name), sample("scene_between").copy()
    up[5:156] = f[445:596]
    assert A.sign(up)[0] == PAGES[name] and not A.talks(up)
    rep = read(Told([(up, 9)], [(sample("he_can_walk"), 9)]))
    assert len(rep.pages) == 1 and (rep.pages[0][30:120] == up[A.sign(up)[1] - BOX[0] if A.sign(up)[1] > BOX[0] else 0 :][30:120]).all()
