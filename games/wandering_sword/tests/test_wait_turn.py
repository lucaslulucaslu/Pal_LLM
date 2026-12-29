"""Waiting in a fight until the player is asked for something, on pictures from the recordings."""

import weakref

import pytest

from games.wandering_sword.kit import Kit, stage

BLUE = ["fight_blue_cave", "fight_blue_sand", "fight_blue_few", "fight_blue_firelight", "fight_blue_shade", "fight_blue_firelight_few"]
OVER = ["fight_won", "fight_won_covered"]
OTHER = ["fight_glow", "fight_aim_firelight", "fight_others", "fight_others_near", "fight_no_cells", "fight_aim", "fight_auto", "scene_village", "scene_menu", "scene_room", "talk_who", "talk_desert"]


class Film:
    """Shows each (picture, seconds) in turn; the last one stays. Any key or click is an error: there is no method for it."""

    def __init__(self, *parts):
        self.parts, self.t = parts, 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def capture(self):
        left = self.t
        for picture, seconds in self.parts:
            if left < seconds:
                break
            left -= seconds
        return picture


def wait(*parts, **args):
    win = Film(*parts)
    tool = next(t for t in Kit(win).tools() if t.name == "wait_turn")
    return tool.do(args), win


@pytest.mark.parametrize("name", BLUE + OVER + OTHER)
def test_blue_cells_and_the_page_after_a_fight_are_recognised(sample, name):
    seen = stage(sample(name))
    assert (seen == "blue", seen == "over") == (name in BLUE, name in OVER)


@pytest.mark.parametrize("name", BLUE)
def test_it_stops_when_the_cells_turn_blue(sample, name):
    a, b = sample("fight_others"), sample("fight_others_near")
    rep, win = wait((a, 1.7), (b, 1.7), (a, 1.7), (sample(name), 99))
    assert rep.ok and "蓝格亮着" in rep.text and 5.5 < win.t < 6.2
    assert len(rep.pages) == 4 and any(p is a for p in rep.pages) and any(p is b for p in rep.pages)


def test_cells_that_are_blue_for_a_moment_do_not_count(sample):
    rep, win = wait((sample("fight_blue_cave"), 0.3), (sample("fight_others"), 1.5), (sample("fight_blue_few"), 99))
    assert "蓝格亮着" in rep.text and win.t > 2.2


def test_it_stops_at_the_page_after_a_fight_that_goes_by_itself(sample):
    rep, win = wait((sample("fight_auto"), 8), (sample("fight_won"), 99))
    assert rep.ok and "战斗结束" in rep.text and 9 <= win.t < 9.5


def test_it_stops_at_a_talk(sample):
    rep, win = wait((sample("fight_others"), 1), (sample("talk_who"), 99))
    assert rep.ok and "对话框" in rep.text and win.t < 2


@pytest.mark.parametrize("name", ["fight_no_cells", "fight_aim"])
def test_it_stops_when_the_fight_stands_still_without_blue_cells(sample, name):
    rep, win = wait((sample("fight_others"), 1), (sample(name), 99))
    assert rep.ok and "没有蓝格" in rep.text and 4.4 < win.t < 5


def test_beams_of_light_that_wander_are_no_movement(sample):
    """In 8 s they had changed 0.19 of the field, so the clock for standing still began anew every second."""
    beams = [(sample(f"fight_beams_{i:02}"), 0.5) for i in range(9)]
    rep, win = wait(*beams, seconds=4.4)
    assert rep.ok and "没有蓝格" in rep.text and 3.5 <= win.t < 4


@pytest.mark.parametrize("name, why, least", [("light_blue_sand", "蓝格亮着", 2), ("light_blue_stone", "蓝格亮着", 2), ("light_no_cells", "没有蓝格，战场停住", 3.5)])
def test_light_that_never_rests_on_the_ground_is_no_movement(sample, name, why, least):
    """The cells were blue all the time, but one wait went on for 23 s: the light changed more than 0.1 of the field again and again."""
    a, b = sample(f"{name}_a"), sample(f"{name}_b")
    rep, win = wait((sample("fight_others"), 1), *[(a, 0.4), (b, 0.4)] * 30)
    assert rep.ok and why in rep.text and 1 + least <= win.t < 1.5 + least


def test_a_close_up_with_a_blue_sky_is_no_turn(sample):
    """The view stands in it too, 1.0 s at most, and strikes light it up."""
    a, b = sample("light_close_up_a"), sample("light_close_up_b")
    assert stage(a) == stage(b) == "blue"
    rep, win = wait(*[(a, 0.4), (b, 0.4)] * 2, (sample("fight_others"), 1.5), (sample("fight_blue_few"), 99))
    assert "蓝格亮着" in rep.text and win.t > 3.5


def test_a_view_that_moves_is_waited_for_however_long(sample):
    a, b = sample("light_blue_sand_a"), sample("light_blue_stone_a")
    rep, win = wait(*[(a, 0.3), (b, 0.3)] * 9, (a, 99))
    assert "蓝格亮着" in rep.text and 5.6 < win.t < 6.2


def test_others_may_think_for_three_seconds(sample):
    rep, _ = wait((sample("fight_others"), 1), (sample("fight_no_cells"), 2.9), (sample("fight_blue_few"), 99))
    assert "蓝格亮着" in rep.text


@pytest.mark.parametrize("name, why, before", [("fight_won", "战斗结束", 0.9), ("talk_who", "对话框", 0.2), ("fight_blue_cave", "蓝格亮着", 0.3)])
def test_what_has_just_come_when_the_time_is_up_is_not_reported_as_missing(sample, name, why, before):
    """Twice the page after a fight had been there for 0.9 s."""
    rep, win = wait((sample("fight_auto"), 30 - before), (sample(name), 99), seconds=30)
    assert rep.ok and why in rep.text and 30 <= win.t < 30.5


def test_what_goes_again_or_never_rests_does_not_keep_it_waiting(sample):
    auto, a, b = sample("fight_auto"), sample("fight_blue_cave"), sample("fight_blue_sand")
    rep, win = wait((auto, 5.8), (a, 0.4), (auto, 99), seconds=6)
    assert not rep.ok and "没等到" in rep.text and win.t < 6.5
    rep, win = wait((auto, 5.8), *[(a, 0.3), (b, 0.3)] * 20, seconds=6)
    assert not rep.ok and "没等到" in rep.text and 9 <= win.t < 9.3


def test_a_long_fight_is_waited_for_at_one_go(sample):
    """The longest in the recordings took 121 s, in six waits; none could take more than 30."""
    rep, win = wait((sample("fight_auto"), 100), (sample("fight_won"), 99), seconds=120)
    assert rep.ok and "战斗结束" in rep.text and 101 <= win.t < 101.5
    rep, win = wait((sample("fight_auto"), 999), seconds=500)
    assert not rep.ok and "没等到" in rep.text and 120 <= win.t < 120.3


@pytest.mark.parametrize("seconds", [20, 30, 45, 80, 120])
def test_the_pictures_are_from_all_of_the_time(sample, seconds):
    auto = sample("fight_auto")
    film = [(auto.copy(), 1) for _ in range(seconds + 1)]
    rep, _ = wait(*film, seconds=seconds, pictures=4)
    at = [next(i for i, (p, _) in enumerate(film) if p is page) for page in rep.pages]
    assert len(at) == 4 and all(abs(t - seconds * (i + 1) / 5) < 3 for i, t in enumerate(at))


def test_few_pictures_are_kept_meanwhile(sample):
    """Each takes 2.8 MB."""
    given, kept = [], []

    class Copies(Film):
        def capture(self):
            f = super().capture().copy()
            given.append(weakref.ref(f))
            kept.append(sum(r() is not None for r in given))
            return f

    Kit(Copies((sample("fight_auto"), 999))).wait_turn(120)
    assert len(given) > 1000 and max(kept) < 80


def test_it_gives_up_after_the_time_that_was_asked_for(sample):
    rep, win = wait((sample("fight_auto"), 99), seconds=6, pictures=0)
    assert not rep.ok and "没等到" in rep.text and 6 <= win.t < 6.3 and not rep.pages
